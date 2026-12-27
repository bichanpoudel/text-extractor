//! Rebuilds the three EasyOCR networks as ONNX graphs from their PyTorch weights.
//! Batch normalisation is folded into the convolution before it.
use crate::pth::{StateDict, Tensor};
use anyhow::{bail, Context, Result};

// ---- the few protobuf pieces ONNX needs ------------------------------------
#[derive(Default)]
struct Pb(Vec<u8>);
impl Pb {
    fn varint(&mut self, mut v: u64) {
        while v >= 0x80 {
            self.0.push(v as u8 | 0x80);
            v >>= 7;
        }
        self.0.push(v as u8);
    }
    fn int(&mut self, field: u64, v: i64) {
        self.varint(field << 3);
        self.varint(v as u64);
    }
    fn bytes(&mut self, field: u64, v: &[u8]) {
        self.varint(field << 3 | 2);
        self.varint(v.len() as u64);
        self.0.extend_from_slice(v);
    }
}

/// The nearest 16-bit float.
fn half(x: f32) -> u16 {
    let sign = if x.is_sign_negative() { 0x8000 } else { 0 };
    let a = x.abs();
    let tiny = a < 2f32.powi(-14);
    // from 2^-14 up the step is 2^(exponent-10); below it is always 2^-24
    let exp = if tiny { -14 } else { ((a.to_bits() >> 23) as i32 - 127).min(15) };
    let steps = (a as f64 * 2f64.powi(10 - exp)).round_ties_even() as u32;
    let base = if tiny { 0 } else { ((exp + 14) as u32) << 10 };
    sign | base.saturating_add(steps).min(0x7BFF) as u16
}
#[test]
fn half_floats() {
    for (x, want) in [(0.0, 0), (1.0, 0x3C00), (-2.0, 0xC000), (0.5, 0x3800), (65504.0, 0x7BFF), (1e9, 0x7BFF), (6.1035156e-5, 0x0400), (5.9604645e-8, 1), (0.333251953125, 0x3555), (1.9999, 0x4000)] {
        assert_eq!(half(x), want, "{x}");
    }
}

enum A<'a> {
    I(i64),
    S(&'a str),
    Is(&'a [i64]),
}

struct Graph<'w> {
    w: &'w StateDict,
    nodes: Pb,
    inits: Pb,
    n: usize,
    half: bool, // 16-bit weights: half the memory
}

impl<'w> Graph<'w> {
    fn new(w: &'w StateDict) -> Self {
        Graph { w, nodes: Pb::default(), inits: Pb::default(), n: 0, half: false }
    }
    fn name(&mut self) -> String {
        self.n += 1;
        format!("t{}", self.n)
    }
    fn get(&self, k: &str) -> Result<&'w Tensor> {
        self.w.get(k).with_context(|| format!("the model has no {k}"))
    }
    fn tensor(&mut self, shape: &[usize], kind: i64, raw: &[u8]) -> String {
        let name = self.name();
        let mut t = Pb(Vec::with_capacity(raw.len() + 64));
        for d in shape {
            t.int(1, *d as i64);
        }
        t.int(2, kind);
        t.bytes(8, name.as_bytes());
        t.bytes(9, raw);
        self.inits.bytes(5, &t.0);
        name
    }
    fn floats(&mut self, shape: &[usize], v: &[f32]) -> String {
        if self.half {
            let raw: Vec<u8> = v.iter().flat_map(|x| half(*x).to_le_bytes()).collect();
            return self.tensor(shape, 10, &raw);
        }
        let raw: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.tensor(shape, 1, &raw)
    }
    fn ints(&mut self, v: &[i64]) -> String {
        let raw: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.tensor(&[v.len()], 7, &raw)
    }
    fn op(&mut self, kind: &str, inputs: &[&str], attrs: &[(&str, A)]) -> String {
        let out = self.name();
        self.op_to(kind, inputs, attrs, &out);
        out
    }
    fn op_to(&mut self, kind: &str, inputs: &[&str], attrs: &[(&str, A)], out: &str) {
        let mut n = Pb::default();
        for i in inputs {
            n.bytes(1, i.as_bytes());
        }
        n.bytes(2, out.as_bytes());
        n.bytes(3, format!("{kind}_{out}").as_bytes());
        n.bytes(4, kind.as_bytes());
        for (k, v) in attrs {
            let mut a = Pb::default();
            a.bytes(1, k.as_bytes());
            match v {
                A::I(i) => {
                    a.int(3, *i);
                    a.int(20, 2);
                }
                A::S(s) => {
                    a.bytes(4, s.as_bytes());
                    a.int(20, 3);
                }
                A::Is(l) => {
                    for i in *l {
                        a.int(8, *i);
                    }
                    a.int(20, 7);
                }
            }
            n.bytes(5, &a.0);
        }
        self.nodes.bytes(1, &n.0);
    }

    /// Convolution, with the batch norm that follows it (if any) folded in.
    fn conv(&mut self, x: &str, name: &str, bn: Option<&str>, stride: [i64; 2], pad: [i64; 2], dil: i64) -> Result<String> {
        let w = self.get(&format!("{name}.weight"))?;
        let [out_ch, _, kh, kw] = w.shape[..] else { bail!("bad shape for {name}") };
        let mut data = w.data.clone();
        let mut bias = match self.w.get(&format!("{name}.bias")) {
            Some(b) => b.data.clone(),
            None => vec![0.0; out_ch],
        };
        if let Some(bn) = bn {
            let (g, b) = (self.get(&format!("{bn}.weight"))?, self.get(&format!("{bn}.bias"))?);
            let (m, v) = (self.get(&format!("{bn}.running_mean"))?, self.get(&format!("{bn}.running_var"))?);
            let per = data.len() / out_ch;
            for c in 0..out_ch {
                let s = g.data[c] as f64 / (v.data[c] as f64 + 1e-5).sqrt();
                for x in &mut data[c * per..(c + 1) * per] {
                    *x = (*x as f64 * s) as f32;
                }
                bias[c] = ((bias[c] as f64 - m.data[c] as f64) * s + b.data[c] as f64) as f32;
            }
        }
        let shape = w.shape.clone();
        let (wn, bnm) = (self.floats(&shape, &data), self.floats(&[out_ch], &bias));
        Ok(self.op(
            "Conv",
            &[x, &wn, &bnm],
            &[
                ("kernel_shape", A::Is(&[kh as i64, kw as i64])),
                ("strides", A::Is(&stride)),
                ("pads", A::Is(&[pad[0], pad[1], pad[0], pad[1]])),
                ("dilations", A::Is(&[dil, dil])),
            ],
        ))
    }
    fn relu(&mut self, x: &str) -> String {
        self.op("Relu", &[x], &[])
    }
    fn pool(&mut self, x: &str, k: [i64; 2], s: [i64; 2], p: [i64; 2]) -> String {
        self.op("MaxPool", &[x], &[("kernel_shape", A::Is(&k)), ("strides", A::Is(&s)), ("pads", A::Is(&[p[0], p[1], p[0], p[1]]))])
    }
    fn linear(&mut self, x: &str, name: &str) -> Result<String> {
        let (w, b) = (self.get(&format!("{name}.weight"))?, self.get(&format!("{name}.bias"))?);
        let (o, i) = (w.shape[0], w.shape[1]);
        let mut t = vec![0f32; o * i];
        for r in 0..o {
            for c in 0..i {
                t[c * o + r] = w.data[r * i + c];
            }
        }
        let (wn, bn) = (self.floats(&[i, o], &t), self.floats(&[o], &b.data));
        let m = self.op("MatMul", &[x, &wn], &[]);
        Ok(self.op("Add", &[&m, &bn], &[]))
    }
    /// Bidirectional LSTM + linear layer over [time, batch, features]; `lens` holds the true length of each sequence.
    fn lstm(&mut self, x: &str, name: &str) -> Result<String> {
        let mut parts = (vec![], vec![], vec![]);
        let (mut hid, mut inp) = (0, 0);
        for suffix in ["", "_reverse"] {
            let t = |g: &Self, k: &str| g.get(&format!("{name}.rnn.{k}_l0{suffix}"));
            let (wi, wh) = (t(self, "weight_ih")?, t(self, "weight_hh")?);
            let (bi, bh) = (t(self, "bias_ih")?, t(self, "bias_hh")?);
            (hid, inp) = (wi.shape[0] / 4, wi.shape[1]);
            // PyTorch orders the gates input, forget, cell, output; ONNX wants input, output, forget, cell
            let mut order = |src: &[f32], width: usize, dst: usize| {
                for g in [0, 3, 1, 2] {
                    let s = &src[g * hid * width..(g + 1) * hid * width];
                    [&mut parts.0, &mut parts.1, &mut parts.2][dst].extend_from_slice(s);
                }
            };
            order(&wi.data, inp, 0);
            order(&wh.data, hid, 1);
            order(&bi.data, 1, 2);
            order(&bh.data, 1, 2);
        }
        let w = self.floats(&[2, 4 * hid, inp], &parts.0);
        let r = self.floats(&[2, 4 * hid, hid], &parts.1);
        let b = self.floats(&[2, 8 * hid], &parts.2);
        let y = self.op("LSTM", &[x, &w, &r, &b, "lens"], &[("hidden_size", A::I(hid as i64)), ("direction", A::S("bidirectional"))]);
        let y = self.op("Transpose", &[&y], &[("perm", A::Is(&[0, 2, 1, 3]))]);
        let shape = self.ints(&[0, 0, 2 * hid as i64]);
        let y = self.op("Reshape", &[&y, &shape], &[]);
        self.linear(&y, &format!("{name}.linear"))
    }

    fn finish(self, output: &str, input_dims: &[Option<i64>], out_rank: usize, lens: bool) -> Vec<u8> {
        fn info(name: &str, dims: &[Option<i64>], kind: i64) -> Pb {
            let mut shape = Pb::default();
            for (i, d) in dims.iter().enumerate() {
                let mut p = Pb::default();
                match d {
                    Some(v) => p.int(1, *v),
                    None => p.bytes(2, format!("{name}_{i}").as_bytes()),
                }
                shape.bytes(1, &p.0);
            }
            let (mut tensor, mut ty, mut v) = (Pb::default(), Pb::default(), Pb::default());
            tensor.int(1, kind);
            tensor.bytes(2, &shape.0);
            ty.bytes(1, &tensor.0);
            v.bytes(1, name.as_bytes());
            v.bytes(2, &ty.0);
            v
        }
        let mut g = self.nodes;
        g.bytes(2, b"ocr");
        g.0.extend_from_slice(&self.inits.0);
        g.bytes(11, &info("input", input_dims, 1).0);
        if lens {
            g.bytes(11, &info("lens", &[None], 6).0);
        }
        g.bytes(12, &info(output, &vec![None; out_rank], 1).0);
        let (mut m, mut set) = (Pb::default(), Pb::default());
        m.int(1, 8);
        m.bytes(2, b"text-extractor");
        m.bytes(7, &g.0);
        set.bytes(1, b"");
        set.int(2, 17);
        m.bytes(8, &set.0);
        m.0
    }
}

/// CRAFT, the text detector: [1,3,H,W] -> [1,2,H/2,W/2] (text score, link score).
pub fn detector(w: &StateDict) -> Result<Vec<u8>> {
    let mut g = Graph::new(w);
    g.half = true;
    let mut x = g.op("Cast", &["input"], &[("to", A::I(10))]);
    let mut taps = vec![];
    // (slice, conv layer number, pool first?) of the VGG16 backbone; outputs are tapped at slice ends
    for (slice, layer, pool, tap) in [
        (1, 0, false, false), (1, 3, false, false), (1, 7, true, false), (1, 10, false, true),
        (2, 14, true, false), (2, 17, false, true),
        (3, 20, false, false), (3, 24, true, false), (3, 27, false, true),
        (4, 30, false, false), (4, 34, true, false), (4, 37, false, true),
    ] {
        if pool {
            x = g.pool(&x, [2, 2], [2, 2], [0, 0]);
        }
        let n = format!("basenet.slice{slice}.{layer}");
        let bn = format!("basenet.slice{slice}.{}", layer + 1);
        x = g.conv(&x, &n, Some(&bn), [1, 1], [1, 1], 1)?;
        if layer != 37 {
            x = g.relu(&x); // the last tap is taken before its ReLU, as in the original network
        }
        if tap {
            taps.push(x.clone());
        }
    }
    x = g.pool(&x, [3, 3], [1, 1], [1, 1]);
    x = g.conv(&x, "basenet.slice5.1", None, [1, 1], [6, 6], 6)?;
    x = g.conv(&x, "basenet.slice5.2", None, [1, 1], [0, 0], 1)?;
    for i in 1..=4 {
        if i > 1 {
            let scales: Vec<u8> = [1f32, 1.0, 2.0, 2.0].iter().flat_map(|x| x.to_le_bytes()).collect();
            let scales = g.tensor(&[4], 1, &scales);
            x = g.op("Resize", &[&x, "", &scales], &[("mode", A::S("linear")), ("coordinate_transformation_mode", A::S("half_pixel"))]);
        }
        x = g.op("Concat", &[&x, &taps[4 - i]], &[("axis", A::I(1))]);
        x = g.conv(&x, &format!("upconv{i}.conv.0"), Some(&format!("upconv{i}.conv.1")), [1, 1], [0, 0], 1)?;
        x = g.relu(&x);
        x = g.conv(&x, &format!("upconv{i}.conv.3"), Some(&format!("upconv{i}.conv.4")), [1, 1], [1, 1], 1)?;
        x = g.relu(&x);
    }
    for (layer, pad) in [(0, 1), (2, 1), (4, 1), (6, 0), (8, 0)] {
        x = g.conv(&x, &format!("conv_cls.{layer}"), None, [1, 1], [pad, pad], 1)?;
        if layer != 8 {
            x = g.relu(&x);
        }
    }
    let x = g.op("Cast", &[&x], &[("to", A::I(1))]);
    Ok(g.finish(&x, &[Some(1), Some(3), None, None], 4, false))
}

/// First half of a recogniser, the picture part: [N,1,64,W] -> [time, N, features].
/// `generation` is EasyOCR's 1 (ResNet) or 2 (VGG).
fn recognizer_cnn(w: &StateDict, generation: u8) -> Result<Vec<u8>> {
    let mut g = Graph::new(w);
    let p = "FeatureExtraction.ConvNet";
    let mut x = "input".to_string();
    if generation == 1 {
        let cbr = |g: &mut Graph, x: &str, c: &str, b: &str, s, pad| -> Result<String> {
            let y = g.conv(x, &format!("{p}.{c}"), Some(&format!("{p}.{b}")), s, pad, 1)?;
            Ok(g.relu(&y))
        };
        x = cbr(&mut g, &x, "conv0_1", "bn0_1", [1, 1], [1, 1])?;
        x = cbr(&mut g, &x, "conv0_2", "bn0_2", [1, 1], [1, 1])?;
        for (layer, blocks) in [(1, 1), (2, 2), (3, 5), (4, 3)] {
            match layer {
                1 | 2 => x = g.pool(&x, [2, 2], [2, 2], [0, 0]),
                3 => x = g.pool(&x, [2, 2], [2, 1], [0, 1]),
                _ => {}
            }
            for b in 0..blocks {
                let n = format!("{p}.layer{layer}.{b}");
                let y = g.conv(&x, &format!("{n}.conv1"), Some(&format!("{n}.bn1")), [1, 1], [1, 1], 1)?;
                let y = g.relu(&y);
                let y = g.conv(&y, &format!("{n}.conv2"), Some(&format!("{n}.bn2")), [1, 1], [1, 1], 1)?;
                if w.contains_key(&format!("{n}.downsample.0.weight")) {
                    x = g.conv(&x, &format!("{n}.downsample.0"), Some(&format!("{n}.downsample.1")), [1, 1], [0, 0], 1)?;
                }
                let y = g.op("Add", &[&y, &x], &[]);
                x = g.relu(&y);
            }
            if layer < 4 {
                x = cbr(&mut g, &x, &format!("conv{layer}"), &format!("bn{layer}"), [1, 1], [1, 1])?;
            }
        }
        x = cbr(&mut g, &x, "conv4_1", "bn4_1", [2, 1], [0, 1])?;
        x = cbr(&mut g, &x, "conv4_2", "bn4_2", [1, 1], [0, 0])?;
    } else {
        for (layer, bn, pad, pool) in [
            (0, false, 1, Some([2, 2])), (3, false, 1, Some([2, 2])), (6, false, 1, None), (8, false, 1, Some([2, 1])),
            (11, true, 1, None), (14, true, 1, Some([2, 1])), (18, false, 0, None),
        ] {
            let b = format!("{p}.{}", layer + 1);
            x = g.conv(&x, &format!("{p}.{layer}"), bn.then_some(b.as_str()), [1, 1], [pad, pad], 1)?;
            x = g.relu(&x);
            if let Some(k) = pool {
                x = g.pool(&x, k, k, [0, 0]);
            }
        }
    }
    x = g.op("ReduceMean", &[&x], &[("axes", A::Is(&[2])), ("keepdims", A::I(0))]);
    x = g.op("Transpose", &[&x], &[("perm", A::Is(&[2, 0, 1]))]);
    Ok(g.finish(&x, &[None, Some(1), Some(64), None], 3, false))
}

/// Second half, the sequence part: [time, N, features] + [N] lengths -> [time, N, classes].
/// It is separate because DirectML recompiles an LSTM whenever its input size changes.
fn recognizer_rnn(w: &StateDict) -> Result<Vec<u8>> {
    let mut g = Graph::new(w);
    let features = g.get("SequenceModeling.0.rnn.weight_ih_l0")?.shape[1] as i64;
    let mut x = "input".to_string();
    x = g.lstm(&x, "SequenceModeling.0")?;
    x = g.lstm(&x, "SequenceModeling.1")?;
    x = g.linear(&x, "Prediction")?;
    Ok(g.finish(&x, &[None, None, Some(features)], 3, true))
}

/// Converts a downloaded or bundled `.pth` file into (file ending, network) parts.
/// `generation` is None for the detector.
pub fn convert(pth: &[u8], generation: Option<u8>) -> Result<Vec<(&'static str, Vec<u8>)>> {
    let w = crate::pth::load(pth)?;
    Ok(match generation {
        None => vec![("onnx", detector(&w)?)],
        Some(g) => vec![("cnn.onnx", recognizer_cnn(&w, g)?), ("rnn.onnx", recognizer_rnn(&w)?)],
    })
}
