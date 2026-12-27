//! The OCR engine: finds text (CRAFT), reads it (one network per writing system) and puts it in order.
//! Runs on the GPU through DirectML, or on the CPU when there is no usable GPU.
use crate::cv::{self, Gray, Quad, Rgb};
use crate::langs::{self, Script};
use crate::store;
use anyhow::{anyhow, bail, Context, Result};
use ort::session::Session;
use ort::value::Tensor;
use serde::Serialize;
use std::collections::HashSet;
use std::time::{Duration, Instant};

const H: usize = 64; // height of the text strips the recognisers read
const BATCH: usize = 16;
const BATCH_WIDTH: usize = 8192; // total width of the strips read at once: more overflows the GPU's memory, which is very slow
const CANVAS: f64 = 2560.0;
const MAX_LOADED: usize = 8; // language models kept ready
const STRIP: usize = 1 << 21; // most pixels the detector sees at once: one large picture needs several times the GPU memory
const OVERLAP: usize = 256;
const REST: Duration = Duration::from_secs(60); // how long the CPU takes over when the GPU keeps failing

#[derive(Clone, Serialize)]
pub struct OcrBox {
    #[serde(rename = "box")]
    pub quad: Quad,
    pub text: String,
    pub conf: f64,
}

#[derive(Clone, Serialize, Default)]
pub struct OcrResult {
    pub text: String,
    pub boxes: Vec<OcrBox>,
    pub script: String,
    pub confidence: f64,
    pub auto: bool,
    pub seconds: f64,
}

#[derive(Clone, Default)]
pub struct Options {
    /// Script name, or "AUTO".
    pub script: String,
    pub langs: Vec<String>,
    pub paragraph: bool,
    pub best: bool,
    pub rotated: bool,
}

pub fn auto_langs(s: &Script) -> Option<Vec<String>> {
    if s.pack == "latin_g2" && !store::is_installed("latin_g2") {
        return store::is_installed("english_g2").then(|| vec!["en".into()]);
    }
    store::is_installed(&s.pack).then(|| s.auto.clone())
}

pub fn installed_scripts() -> Vec<&'static Script> {
    langs::table().scripts.iter().filter(|s| auto_langs(s).is_some()).collect()
}

struct Recognizer {
    key: String,
    cnn: Session,
    /// The sequence part, compiled for (time steps, batch); most recently used last. (0, 0) takes any size.
    rnn: Vec<((usize, usize), Session)>,
    chars: Vec<char>,
    ignore: Vec<bool>,
    rtl: bool,
}

pub struct Engine {
    env: ort::environment::Environment,
    gpu: Option<i32>, // the graphics card in use
    card: Option<i32>, // the graphics card there is
    rest: Option<Instant>, // no GPU until then
    pub device: String,
    detector: Option<Session>,
    loaded: Vec<Recognizer>, // most recently used last
}

fn e<T: std::fmt::Display>(err: T) -> anyhow::Error {
    anyhow!("{err}")
}

/// The GPU stopped (too hot, driver restarted) or ran out of memory; it usually works again after a restart.
fn gpu_failed(err: &anyhow::Error) -> bool {
    let t = format!("{err:#}").to_uppercase();
    ["887A0005", "887A0006", "887A0007", "887A0020", "8007000E"].iter().any(|c| t.contains(c))
}

/// GPU memory this program uses, and what Windows lets it use, in bytes.
fn gpu_memory(id: i32) -> Option<(u64, u64)> {
    use windows::core::Interface;
    use windows::Win32::Graphics::Dxgi::*;
    unsafe {
        let a: IDXGIAdapter3 = CreateDXGIFactory1::<IDXGIFactory1>().ok()?.EnumAdapters1(id as u32).ok()?.cast().ok()?;
        let mut m = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        a.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut m).ok()?;
        Some((m.CurrentUsage, m.Budget))
    }
}

/// The graphics card with the most memory of its own: (DirectX adapter number, name).
fn best_gpu() -> Option<(i32, String)> {
    use windows::Win32::Graphics::Dxgi::*;
    if std::env::var_os("TEXT_EXTRACTOR_CPU").is_some() {
        return None;
    }
    let mut best: Option<(usize, i32, String)> = None;
    unsafe {
        let f: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
        for i in 0.. {
            let Ok(a) = f.EnumAdapters1(i) else { break };
            let Ok(d) = a.GetDesc1() else { continue };
            if d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 {
                continue;
            }
            let name = String::from_utf16_lossy(&d.Description).trim_end_matches('\0').trim().to_string();
            if best.as_ref().is_none_or(|b| d.DedicatedVideoMemory > b.0) {
                best = Some((d.DedicatedVideoMemory, i as i32, name));
            }
        }
    }
    best.map(|(_, i, n)| (i, n))
}

impl Engine {
    pub fn new() -> Result<Engine> {
        let dml = store::library("DirectML.dll")?;
        let rt = store::library("onnxruntime.dll")?;
        // Windows ships an older DirectML; loading ours first makes ONNX Runtime use it
        std::mem::forget(unsafe { libloading::Library::new(&dml) }.context("could not load DirectML")?);
        let env = ort::init_from(&rt).map_err(e)?.with_telemetry(false).build().map_err(e)?;
        let mut eng = Engine { env, gpu: None, card: None, rest: None, device: "CPU".into(), detector: None, loaded: vec![] };
        if let Some((id, name)) = best_gpu() {
            eng.gpu = Some(id);
            match eng.session("craft", "onnx", None) {
                Ok(s) => {
                    eng.detector = Some(s);
                    eng.device = name;
                    eng.card = Some(id);
                }
                Err(err) => {
                    eprintln!("GPU not usable, using the CPU: {err}");
                    eng.gpu = None;
                }
            }
        }
        if eng.detector.is_none() {
            eng.detector = Some(eng.session("craft", "onnx", None)?);
        }
        Ok(eng)
    }

    fn session(&self, key: &str, part: &str, size: Option<(usize, usize)>) -> Result<Session> {
        let model = store::model(key, part)?;
        let mut b = Session::builder(&self.env).map_err(e)?;
        if let Some((steps, batch)) = size {
            for (dim, n) in [("input_0", steps), ("input_1", batch), ("lens_0", batch)] {
                b = b.with_dimension_override(dim, n as i64).map_err(e)?;
            }
        }
        if let Some(id) = self.gpu {
            b = b.with_memory_pattern(false).map_err(e)?.with_parallel_execution(false).map_err(e)?;
            b = b.with_execution_providers([ort::ep::DirectML::default().with_device_id(id).build().error_on_failure()]).map_err(e)?;
        }
        b.commit_from_memory(&model).map_err(e)
    }

    /// Unloads the language models, giving their GPU memory back.
    pub fn unload(&mut self) {
        self.loaded.clear();
    }

    /// Frees GPU memory when less than a third is left: first compiled sizes, then whole models, least recently used first.
    fn make_room(&mut self) {
        let Some(id) = self.gpu else { return };
        while gpu_memory(id).is_some_and(|(used, budget)| used * 3 > budget * 2) {
            if let Some(r) = self.loaded.iter_mut().find(|r| r.rnn.len() > 1) {
                r.rnn.remove(0);
            } else if self.loaded.len() > 1 {
                self.loaded.remove(0);
            } else {
                break;
            }
        }
    }

    /// Makes the model for these languages the last entry of `loaded`.
    fn load(&mut self, script: &Script, langs: &[String]) -> Result<()> {
        let pack_key = script.pack_for(langs);
        let mut sorted = langs.to_vec();
        sorted.sort();
        let key = format!("{pack_key}:{}", sorted.join(","));
        if let Some(i) = self.loaded.iter().position(|r| r.key == key) {
            let r = self.loaded.remove(i);
            self.loaded.push(r);
            return Ok(());
        }
        let pack = langs::pack(pack_key).context("unknown language model")?;
        let mut wanted: HashSet<char> = pack.symbols.chars().collect();
        for l in langs {
            if let Some(c) = langs::table().chars.get(l) {
                wanted.extend(c.chars());
            }
        }
        let chars: Vec<char> = pack.characters.chars().collect();
        // class 0 is the CTC blank
        let ignore = std::iter::once(false).chain(chars.iter().map(|c| !wanted.contains(c))).collect();
        while self.loaded.len() >= MAX_LOADED {
            self.loaded.remove(0);
        }
        self.make_room();
        // another language choice for the same network can reuse the loaded one
        let same = self.loaded.iter().position(|r| r.key.split(':').next() == Some(pack_key));
        let (cnn, rnn) = match same.map(|i| self.loaded.remove(i)) {
            Some(r) => (r.cnn, r.rnn),
            None => (self.session(pack_key, "cnn.onnx", None)?, vec![]),
        };
        self.loaded.push(Recognizer { key, cnn, rnn, chars, ignore, rtl: script.rtl });
        Ok(())
    }

    // ------------------------------------------------------------------ finding text
    fn detect(&mut self, img: &Rgb, mag: f64) -> Result<(Vec<[i64; 4]>, Vec<Quad>)> {
        let side = img.w.max(img.h) as f64;
        let ratio = (mag * side).min(CANVAS) / side;
        let (tw, th) = (((img.w as f64 * ratio) as usize).max(1), ((img.h as f64 * ratio) as usize).max(1));
        let small = cv::resize_linear(&img.px, img.w, img.h, 3, tw, th);
        let (cw, ch) = (tw.next_multiple_of(32), th.next_multiple_of(32));
        let mut x = vec![0f32; 3 * cw * ch];
        for (c, (mean, sd)) in [(0.485f32, 0.229f32), (0.456, 0.224), (0.406, 0.225)].into_iter().enumerate() {
            let plane = &mut x[c * cw * ch..(c + 1) * cw * ch];
            let (m, s) = (mean * 255.0, sd * 255.0);
            plane.fill(-m / s);
            for y in 0..th {
                for (d, p) in plane[y * cw..y * cw + tw].iter_mut().zip(small[y * tw * 3 + c..].iter().step_by(3)) {
                    *d = (*p as f32 - m) / s;
                }
            }
        }
        let (mw, mh) = (cw / 2, ch / 2);
        let mut maps = vec![0f32; 2 * mw * mh];
        let det = self.detector.as_mut().context("the text detector is not loaded")?;
        // strips lie across the longer side
        let (long, short) = (cw.max(ch), cw.min(ch));
        for (at, size, from, to) in strips(long, STRIP / short) {
            let (x0, y0, w, h) = if ch >= cw { (0, at, cw, size) } else { (at, 0, size, ch) };
            let mut part = Vec::with_capacity(3 * w * h);
            for c in 0..3 {
                for y in y0..y0 + h {
                    part.extend_from_slice(&x[(c * ch + y) * cw + x0..][..w]);
                }
            }
            let input = Tensor::from_array(([1, 3, h, w], part)).map_err(e)?;
            let out = det.run(ort::inputs![input]).map_err(e)?;
            let (_, v) = out[0].try_extract_tensor::<f32>().map_err(e)?;
            // the part of the maps this strip knows best
            let (cols, rows) = if ch >= cw { (0..mw, from / 2..to / 2) } else { (from / 2..to / 2, 0..mh) };
            for c in 0..2 {
                for y in rows.clone() {
                    let src = (c * h / 2 + y - y0 / 2) * (w / 2) + cols.start - x0 / 2;
                    maps[(c * mh + y) * mw..][cols.clone()].copy_from_slice(&v[src..src + cols.len()]);
                }
            }
        }
        let quads = cv::boxes_from_maps(&maps[..mw * mh], &maps[mw * mh..2 * mw * mh], mw, mh);
        // back to image pixels, cut to whole numbers
        let k = 2.0 / ratio;
        let polys: Vec<[i64; 8]> = quads.iter().map(|q| std::array::from_fn(|i| (q[i / 2][i % 2] * k + 1e-6) as i64)).collect();
        let (mut hor, mut free) = group_boxes(&polys);
        hor.retain(|b| (b[1] - b[0]).max(b[3] - b[2]) > 20);
        free.retain(|q| {
            let span = |a: usize| q.iter().map(|p| p[a]).fold(f64::MIN, f64::max) - q.iter().map(|p| p[a]).fold(f64::MAX, f64::min);
            span(0).max(span(1)) > 20.0
        });
        Ok((hor, free))
    }

    // ------------------------------------------------------------------ reading text
    /// The sequence network for this input size, and the size it wants the input padded to.
    fn rnn_for(&mut self, steps: usize, batch: usize) -> Result<(usize, usize)> {
        let size = if self.gpu.is_none() {
            (0, 0)
        } else {
            let s = [132, 196, 260, 388, 516, 772].into_iter().find(|s| *s >= steps).unwrap_or(steps.next_multiple_of(512) + 4);
            (s, BATCH)
        };
        if self.loaded.last().is_some_and(|r| r.rnn.iter().all(|r| r.0 != size)) {
            self.make_room();
        }
        let rec = self.loaded.last().context("no language model is loaded")?;
        let found = rec.rnn.iter().position(|r| r.0 == size);
        let made = match found {
            Some(_) => None,
            None => {
                let pack = rec.key.split(':').next().unwrap_or_default();
                Some(self.session(pack, "rnn.onnx", (size.0 > 0).then_some(size))?)
            }
        };
        let rec = self.loaded.last_mut().unwrap();
        let entry = match (found, made) {
            (Some(i), _) => rec.rnn.remove(i),
            (None, Some(s)) => (size, s),
            _ => unreachable!(),
        };
        rec.rnn.push(entry);
        Ok(if size.0 == 0 { (steps, batch) } else { size })
    }

    /// Compiles the most common sizes ahead of time, so that the first image is quick.
    pub fn warm_up(&mut self) -> Result<()> {
        if self.gpu.is_some() {
            for s in installed_scripts().into_iter().take(3) {
                self.load(s, &auto_langs(s).unwrap_or_default())?;
                let blank = Gray { w: 768, h: H, px: vec![255; 768 * H] };
                self.read_strips(&vec![&blank; BATCH], 768, false)?;
            }
        }
        Ok(())
    }

    fn read_strips(&mut self, strips: &[&Gray], width: usize, contrast: bool) -> Result<Vec<(String, f64)>> {
        let mut out = vec![Default::default(); strips.len()];
        // lines of similar length go together, so that short ones are not padded to the longest of the page
        let wide = |g: &Gray| ((H * g.w).div_ceil(g.h)).next_multiple_of(H).clamp(H, width);
        let mut order: Vec<usize> = (0..strips.len()).collect();
        order.sort_by_key(|i| wide(strips[*i]));
        while let Some(last) = order.last() {
            let width = wide(strips[*last]).next_multiple_of(4 * H).min(width);
            let ids = order.split_off(order.len().saturating_sub((BATCH_WIDTH / width).clamp(1, BATCH)));
            let batch: Vec<&Gray> = ids.iter().map(|i| strips[*i]).collect();
            let mut x = vec![0f32; batch.len() * H * width];
            for (g, dst) in batch.iter().zip(x.chunks_exact_mut(H * width)) {
                let adjusted;
                let g = if contrast {
                    adjusted = raise_contrast(g);
                    &adjusted
                } else {
                    *g
                };
                let w = ((H as f64 * (g.w as f64 / g.h as f64)).ceil() as usize).clamp(1, width);
                let r = cv::resize_bicubic(g, w, H);
                for (line, d) in r.px.chunks_exact(w).zip(dst.chunks_exact_mut(width)) {
                    for (v, p) in d.iter_mut().zip(line) {
                        *v = (*p as f32 / 255.0 - 0.5) / 0.5;
                    }
                    let last = d[w - 1];
                    d[w..].fill(last);
                }
            }
            let n = batch.len();
            let input = Tensor::from_array(([n, 1, H, width], x)).map_err(e)?;
            let rec = self.loaded.last_mut().context("no language model is loaded")?;
            let (steps, features, seen) = {
                let res = rec.cnn.run(ort::inputs![input]).map_err(e)?;
                let (shape, v) = res[0].try_extract_tensor::<f32>().map_err(e)?;
                (shape[0] as usize, shape[2] as usize, v.to_vec())
            };
            let (pad_steps, pad_n) = self.rnn_for(steps, n)?;
            let mut x = vec![0f32; pad_steps * pad_n * features];
            for (src, dst) in seen.chunks_exact(n * features).zip(x.chunks_exact_mut(pad_n * features)) {
                dst[..src.len()].copy_from_slice(src);
            }
            let input = Tensor::from_array(([pad_steps, pad_n, features], x)).map_err(e)?;
            let lens = Tensor::from_array(([pad_n], vec![steps as i32; pad_n])).map_err(e)?;
            let rec = self.loaded.last_mut().unwrap();
            let res = rec.rnn.last_mut().unwrap().1.run(ort::inputs![input, lens]).map_err(e)?;
            let (shape, v) = res[0].try_extract_tensor::<f32>().map_err(e)?;
            let classes = shape[2] as usize;
            if classes != rec.ignore.len() {
                bail!("the language model does not match its alphabet");
            }
            let (chars, ignore) = (&rec.chars, &rec.ignore);
            let decode = |i: usize| {
                let (mut text, mut prev) = (String::new(), 0usize);
                let (mut logp, mut count) = (0f64, 0usize);
                for t in 0..steps {
                    let row = &v[(t * pad_n + i) * classes..][..classes];
                    let top = row.iter().cloned().fold(f32::MIN, f32::max);
                    let (mut sum, mut best, mut best_p) = (0f64, 0usize, -1f64);
                    for (c, l) in row.iter().enumerate() {
                        if !ignore[c] {
                            let p = ((l - top) as f64).exp();
                            sum += p;
                            if p > best_p {
                                (best, best_p) = (c, p);
                            }
                        }
                    }
                    if best != 0 {
                        logp += (best_p / sum).ln();
                        count += 1;
                        if best != prev {
                            text.push(chars[best - 1]);
                        }
                    }
                    prev = best;
                }
                let conf = if count == 0 { 0.0 } else { (logp * 2.0 / (count as f64).sqrt()).exp() };
                (text, conf)
            };
            std::thread::scope(|t| {
                let decode = &decode;
                let work: Vec<_> = (0..n).map(|i| t.spawn(move || decode(i))).collect();
                for (i, w) in ids.iter().zip(work) {
                    out[*i] = w.join().expect("decoding does not fail");
                }
            });
        }
        Ok(out)
    }

    fn recognize(&mut self, gray: &Gray, hor: &[[i64; 4]], free: &[Quad], rotated: bool) -> Result<Vec<OcrBox>> {
        let mut items: Vec<(Quad, Gray)> = vec![];
        let mut widest = 1f64;
        let mut add = |quad: Quad, g: Gray| {
            let r = g.w as f64 / g.h as f64;
            let ratio = if r < 1.0 { 1.0 / r } else { r };
            let long = (H as f64 * ratio) as usize;
            let (w, h) = if r < 1.0 { (H, long) } else { (long, H) };
            widest = widest.max(ratio);
            let px = cv::resize_linear(&g.px, g.w, g.h, 1, w, h);
            items.push((quad, Gray { w, h, px }));
        };
        for q in free {
            if let Some(g) = cv::four_point(gray, *q) {
                add(*q, g);
            }
        }
        for b in hor {
            let (x0, x1) = (b[0].max(0) as usize, b[1].clamp(0, gray.w as i64) as usize);
            let (y0, y1) = (b[2].max(0) as usize, b[3].clamp(0, gray.h as i64) as usize);
            if x1 > x0 && y1 > y0 {
                let (l, t, r, bt) = (x0 as f64, y0 as f64, x1 as f64, y1 as f64);
                add([[l, t], [r, t], [r, bt], [l, bt]], gray.crop(x0, y0, x1, y1));
            }
        }
        if items.is_empty() {
            return Ok(vec![]);
        }
        items.sort_by(|a, b| a.0[0][1].total_cmp(&b.0[0][1]));
        let width = widest.ceil() as usize * H;
        let n = items.len();
        let turns = if rotated { 4 } else { 1 };
        let mut strips: Vec<Gray> = Vec::with_capacity(n * turns);
        for t in 0..turns {
            strips.extend(items.iter().map(|(_, g)| g.rotate(t)));
        }
        let refs: Vec<&Gray> = strips.iter().collect();
        let mut res = self.read_strips(&refs, width, false)?;
        let weak: Vec<usize> = (0..res.len()).filter(|i| res[*i].1 < 0.1).collect();
        if !weak.is_empty() {
            let refs: Vec<&Gray> = weak.iter().map(|i| &strips[*i]).collect();
            for (i, r) in weak.iter().zip(self.read_strips(&refs, width, true)?) {
                if r.1 >= res[*i].1 {
                    res[*i] = r;
                }
            }
        }
        let rtl = self.loaded.last().is_some_and(|r| r.rtl);
        Ok(items
            .into_iter()
            .enumerate()
            .map(|(i, (quad, _))| {
                let mut best = i;
                for t in 1..turns {
                    if res[t * n + i].1 > res[best].1 {
                        best = t * n + i;
                    }
                }
                let (text, conf) = std::mem::take(&mut res[best]);
                OcrBox { quad, text: if rtl { to_logical(&text) } else { text }, conf }
            })
            .collect())
    }

    // ------------------------------------------------------------------ whole image
    pub fn run(&mut self, img: &Rgb, o: &Options, status: &dyn Fn(String)) -> Result<OcrResult> {
        if self.gpu.is_none() && self.card.is_some() && self.rest.is_none_or(|t| Instant::now() > t) {
            let _ = self.restart(self.card);
        }
        let first = self.read(img, o, status);
        if self.gpu.is_none() || !first.as_ref().is_err_and(gpu_failed) {
            return first;
        }
        status("The GPU stopped, starting it again…".into());
        let again = self.restart(self.card).and_then(|_| self.read(img, o, status));
        if !again.as_ref().is_err_and(gpu_failed) {
            return again;
        }
        status("The GPU is not answering, using the CPU…".into());
        self.rest = Some(Instant::now() + REST);
        self.restart(None)?;
        self.read(img, o, status)
    }

    /// The name of what does the reading right now: the graphics card or "CPU".
    pub fn using(&self) -> &str {
        if self.gpu.is_some() { &self.device } else { "CPU" }
    }

    /// Starts over on this graphics card, or on the CPU.
    fn restart(&mut self, gpu: Option<i32>) -> Result<()> {
        // a stopped GPU only comes back when nothing uses it any more
        self.loaded.clear();
        self.detector = None;
        self.gpu = gpu;
        if gpu.is_some() {
            std::thread::sleep(Duration::from_secs(1));
        }
        let s = self.session("craft", "onnx", None);
        self.detector = Some(match s {
            Err(_) if gpu.is_some() => {
                self.gpu = None;
                self.rest = Some(Instant::now() + REST);
                self.session("craft", "onnx", None)?
            }
            s => s?,
        });
        Ok(())
    }

    fn read(&mut self, img: &Rgb, o: &Options, status: &dyn Fn(String)) -> Result<OcrResult> {
        let t0 = Instant::now();
        let side = img.w.max(img.h);
        if side == 0 {
            bail!("the image is empty");
        }
        let base = if side < 500 { 2.0 } else { 1.0 };
        let mut res = self.pass(img, o, base, status)?;
        if o.best {
            let r = self.pass(img, o, if side < 1600 { 1.5 } else { 0.75 }, status)?;
            if r.confidence > res.confidence + 0.05 {
                res = r;
            }
        }
        res.seconds = t0.elapsed().as_secs_f64();
        Ok(res)
    }

    fn pass(&mut self, img: &Rgb, o: &Options, mag: f64, status: &dyn Fn(String)) -> Result<OcrResult> {
        let auto = o.script == "AUTO";
        let choices: Vec<(&Script, Vec<String>)> = if auto {
            installed_scripts().into_iter().filter_map(|s| Some((s, auto_langs(s)?))).collect()
        } else {
            let s = langs::table().scripts.iter().find(|s| s.name == o.script).context("unknown language")?;
            vec![(s, o.langs.clone())]
        };
        if choices.is_empty() {
            bail!("No language models installed. Open “Languages”.");
        }
        status("Finding text…".into());
        let (hor, free) = self.detect(img, mag)?;
        let nothing = OcrResult { script: "No text found".into(), ..Default::default() };
        if hor.is_empty() && free.is_empty() {
            return Ok(nothing);
        }
        let gray = img.gray();
        let mut best: Option<(f64, &Script, Vec<OcrBox>)> = None;
        for (i, (s, langs)) in choices.iter().enumerate() {
            status(if auto { format!("Reading as {} ({}/{})…", s.short(), i + 1, choices.len()) } else { "Reading text…".into() });
            self.load(s, langs)?;
            let boxes = self.recognize(&gray, &hor, &free, o.rotated)?;
            let score = confidence(&boxes);
            if !boxes.is_empty() && best.as_ref().is_none_or(|b| score > b.0) {
                best = Some((score, s, boxes));
            }
        }
        let Some((score, s, boxes)) = best else { return Ok(nothing) };
        let (text, boxes) = if o.paragraph {
            let p = paragraphs(&boxes, s.rtl);
            (p.iter().map(|b| b.text.as_str()).collect::<Vec<_>>().join("\n\n"), p)
        } else {
            (group_lines(&boxes, s.rtl, s.no_space), boxes)
        };
        Ok(OcrResult { text, boxes, script: s.short().into(), confidence: score, auto, seconds: 0.0 })
    }
}

/// Cuts a length into overlapping strips of at most `most`: (start, size, and the range to use from it). All are multiples of 32.
fn strips(len: usize, most: usize) -> Vec<(usize, usize, usize, usize)> {
    if len <= most {
        return vec![(0, len, 0, len)];
    }
    let most = (most / 32 * 32).max(OVERLAP + 32);
    let n = (len - OVERLAP).div_ceil(most - OVERLAP);
    let size = ((len + (n - 1) * OVERLAP).div_ceil(n)).next_multiple_of(32).min(most);
    let start = |i: usize| if i + 1 == n { len - size } else { i * (size - OVERLAP) };
    let edge = |i: usize| if i == 0 { 0 } else if i == n { len } else { (start(i) + start(i - 1) + size) / 2 / 2 * 2 };
    (0..n).map(|i| (start(i), size, edge(i), edge(i + 1))).collect()
}
#[test]
fn strips_cover_everything() {
    for len in (32..=2560).step_by(32) {
        for short in (32..=len).step_by(32) {
            let s = strips(len, STRIP / short);
            assert_eq!((s[0].2, s.last().unwrap().3), (0, len));
            assert!(s.windows(2).all(|w| w[0].3 == w[1].2));
            for (at, size, from, to) in s {
                assert!(size * short <= STRIP && size % 32 == 0 && at % 2 == 0 && from % 2 == 0);
                assert!(at + size <= len && from < to && from >= at && to <= at + size);
                assert!((from == 0 || from >= at + 96) && (to == len || to + 96 <= at + size), "{len} {short}");
            }
        }
    }
}

/// Mean confidence, weighted by text length.
fn confidence(boxes: &[OcrBox]) -> f64 {
    let (mut num, mut den) = (0.0, 0.0);
    for b in boxes {
        let n = b.text.trim().chars().count().max(1) as f64;
        num += b.conf * n;
        den += n;
    }
    if den > 0.0 { num / den } else { 0.0 }
}

fn raise_contrast(g: &Gray) -> Gray {
    let mut s = g.px.clone();
    s.sort_unstable();
    let pct = |q: f64| {
        let p = q * (s.len() - 1) as f64;
        let (i, f) = (p as usize, p.fract());
        s[i] as f64 + (s[(i + 1).min(s.len() - 1)] as f64 - s[i] as f64) * f
    };
    let (hi, lo) = (pct(0.9), pct(0.1));
    if (hi - lo) / (hi + lo).max(10.0) >= 0.5 {
        return g.clone();
    }
    let k = 200.0 / (hi - lo).max(10.0);
    Gray { w: g.w, h: g.h, px: g.px.iter().map(|p| ((*p as f64 - lo + 25.0) * k).clamp(0.0, 255.0) as u8).collect() }
}

/// The Arabic model reads left to right as drawn; put the letters into reading order.
fn to_logical(s: &str) -> String {
    let info = unicode_bidi::BidiInfo::new(s, None);
    info.paragraphs.iter().map(|p| {
        let mirrored: String = s[p.range.clone()].char_indices().map(|(i, c)| {
            if info.levels[p.range.start + i].is_rtl() {
                match c { '(' => ')', ')' => '(', '[' => ']', ']' => '[', '{' => '}', '}' => '{', '<' => '>', '>' => '<', '«' => '»', '»' => '«', c => c }
            } else { c }
        }).collect();
        if mirrored.len() == p.range.len() {
            let i2 = unicode_bidi::BidiInfo::new(&mirrored, Some(p.level));
            i2.paragraphs.first().map(|q| i2.reorder_line(q, q.range.clone()).into_owned()).unwrap_or_default()
        } else {
            info.reorder_line(p, p.range.clone()).into_owned()
        }
    }).collect()
}

/// Joins the detector's word boxes into lines. Returns level boxes [x0,x1,y0,y1] and tilted ones.
fn group_boxes(polys: &[[i64; 8]]) -> (Vec<[i64; 4]>, Vec<Quad>) {
    const MARGIN: f64 = 0.1;
    struct B {
        x0: i64,
        x1: i64,
        y0: i64,
        y1: i64,
    }
    impl B {
        fn mid(&self) -> f64 {
            0.5 * (self.y0 + self.y1) as f64
        }
        fn high(&self) -> f64 {
            (self.y1 - self.y0) as f64
        }
    }
    let (mut level, mut free) = (vec![], vec![]);
    for p in polys {
        let f = |i: usize| p[i] as f64;
        let up = (f(3) - f(1)) / (f(2) - f(0)).max(10.0);
        let down = (f(5) - f(7)) / (f(4) - f(6)).max(10.0);
        if up.abs().max(down.abs()) < 0.1 {
            let xs = [p[0], p[2], p[4], p[6]];
            let ys = [p[1], p[3], p[5], p[7]];
            level.push(B { x0: *xs.iter().min().unwrap(), x1: *xs.iter().max().unwrap(), y0: *ys.iter().min().unwrap(), y1: *ys.iter().max().unwrap() });
        } else {
            let h = (f(6) - f(0)).hypot(f(7) - f(1));
            let w = (f(2) - f(0)).hypot(f(3) - f(1));
            let m = (1.44 * MARGIN * w.min(h)).trunc();
            let a = ((f(1) - f(5)) / (f(0) - f(4)).max(10.0)).atan().abs();
            let b = ((f(3) - f(7)) / (f(2) - f(6)).max(10.0)).atan().abs();
            free.push([
                [f(0) - a.cos() * m, f(1) - a.sin() * m],
                [f(2) + b.cos() * m, f(3) - b.sin() * m],
                [f(4) + a.cos() * m, f(5) + a.sin() * m],
                [f(6) - b.cos() * m, f(7) + b.sin() * m],
            ]);
        }
    }
    level.sort_by(|a, b| a.mid().total_cmp(&b.mid()));
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let mut rows: Vec<Vec<B>> = vec![];
    let (mut hs, mut cs): (Vec<f64>, Vec<f64>) = (vec![], vec![]);
    for b in level {
        if !rows.is_empty() && (mean(&cs) - b.mid()).abs() < 0.5 * mean(&hs) {
            hs.push(b.high());
            cs.push(b.mid());
            rows.last_mut().unwrap().push(b);
        } else {
            (hs, cs) = (vec![b.high()], vec![b.mid()]);
            rows.push(vec![b]);
        }
    }
    let mut out = vec![];
    for mut row in rows {
        row.sort_by_key(|b| b.x0);
        let mut runs: Vec<Vec<B>> = vec![];
        let (mut hs, mut right): (Vec<f64>, i64) = (vec![], 0);
        for b in row {
            let joins = !runs.is_empty() && (mean(&hs) - b.high()).abs() < 0.5 * mean(&hs) && ((b.x0 - right) as f64) < 0.5 * b.high();
            right = b.x1;
            if joins {
                hs.push(b.high());
                runs.last_mut().unwrap().push(b);
            } else {
                hs = vec![b.high()];
                runs.push(vec![b]);
            }
        }
        for r in runs {
            let (x0, x1) = (r.iter().map(|b| b.x0).min().unwrap(), r.iter().map(|b| b.x1).max().unwrap());
            let (y0, y1) = (r.iter().map(|b| b.y0).min().unwrap(), r.iter().map(|b| b.y1).max().unwrap());
            let m = (MARGIN * (x1 - x0).min(y1 - y0) as f64) as i64;
            out.push([x0 - m, x1 + m, y0 - m, y1 + m]);
        }
    }
    (out, free)
}

/// Arranges pieces of text into reading-order lines.
pub fn group_lines(boxes: &[OcrBox], rtl: bool, no_space: bool) -> String {
    struct I<'a>(f64, f64, f64, &'a str);
    let mut items: Vec<I> = boxes
        .iter()
        .map(|b| {
            let ys = b.quad.iter().map(|p| p[1]);
            I(ys.clone().fold(f64::MAX, f64::min), ys.fold(f64::MIN, f64::max), b.quad.iter().map(|p| p[0]).fold(f64::MAX, f64::min), &b.text)
        })
        .collect();
    items.sort_by(|a, b| (a.0 + a.1).total_cmp(&(b.0 + b.1)));
    let mut lines: Vec<Vec<I>> = vec![];
    for it in items {
        if let Some(l) = lines.last_mut() {
            let top = l.iter().map(|i| i.0).fold(f64::MAX, f64::min);
            let bot = l.iter().map(|i| i.1).fold(f64::MIN, f64::max);
            if it.1.min(bot) - it.0.max(top) > 0.5 * (it.1 - it.0).max(1.0).min((bot - top).max(1.0)) {
                l.push(it);
                continue;
            }
        }
        lines.push(vec![it]);
    }
    let sep = if no_space { "" } else { " " };
    let out: Vec<String> = lines
        .into_iter()
        .map(|mut l| {
            l.sort_by(|a, b| if rtl { b.2.total_cmp(&a.2) } else { a.2.total_cmp(&b.2) });
            l.iter().map(|i| i.3).collect::<Vec<_>>().join(sep).trim().to_string()
        })
        .collect();
    out.join("\n")
}

/// Merges nearby pieces into paragraphs.
fn paragraphs(boxes: &[OcrBox], rtl: bool) -> Vec<OcrBox> {
    struct P<'a> {
        text: &'a str,
        x0: f64,
        x1: f64,
        y0: f64,
        y1: f64,
    }
    let bounds = |g: &[P]| {
        let f = |v: fn(&P) -> f64, m: fn(f64, f64) -> f64| g.iter().map(v).reduce(m).unwrap();
        let h = g.iter().map(|p| p.y1 - p.y0).sum::<f64>() / g.len() as f64;
        (f(|p| p.x0, f64::min), f(|p| p.x1, f64::max), f(|p| p.y0, f64::min), f(|p| p.y1, f64::max), h)
    };
    let mut left: Vec<P> = boxes
        .iter()
        .filter(|b| !b.text.trim().is_empty())
        .map(|b| {
            let v = |a: usize| b.quad.iter().map(move |p| p[a].trunc());
            P { text: &b.text, x0: v(0).fold(f64::MAX, f64::min), x1: v(0).fold(f64::MIN, f64::max), y0: v(1).fold(f64::MAX, f64::min), y1: v(1).fold(f64::MIN, f64::max) }
        })
        .collect();
    let mut out = vec![];
    while !left.is_empty() {
        let mut g = vec![left.remove(0)];
        loop {
            let (x0, x1, y0, y1, h) = bounds(&g);
            let (x0, x1, y0, y1) = (x0 - h, x1 + h, y0 - 0.5 * h, y1 + 0.5 * h);
            let near = |p: &P| {
                ((x0..=x1).contains(&p.x0) || (x0..=x1).contains(&p.x1)) && ((y0..=y1).contains(&p.y0) || (y0..=y1).contains(&p.y1))
            };
            match left.iter().position(near) {
                Some(i) => g.push(left.remove(i)),
                None => break,
            }
        }
        let (x0, x1, y0, y1, h) = bounds(&g);
        let mut words = vec![];
        while !g.is_empty() {
            let mid = |p: &P| 0.5 * (p.y0 + p.y1);
            let top = g.iter().map(mid).fold(f64::MAX, f64::min);
            let next = (0..g.len())
                .filter(|i| mid(&g[*i]) < top + 0.4 * h || mid(&g[*i]) == top)
                .min_by(|a, b| if rtl { g[*b].x1.total_cmp(&g[*a].x1) } else { g[*a].x0.total_cmp(&g[*b].x0) })
                .unwrap();
            words.push(g.remove(next).text);
        }
        out.push(OcrBox { quad: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], text: words.join(" "), conf: 1.0 });
    }
    out
}
