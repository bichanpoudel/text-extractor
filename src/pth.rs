//! Reads PyTorch `.pth` weight files (both the old pickle layout and the newer zip layout)
//! without Python, so that downloaded language models can be converted inside the app.
use anyhow::{anyhow, bail, Context, Result};
use std::collections::HashMap;
use std::io::Read;

pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}
pub type StateDict = HashMap<String, Tensor>;

#[derive(Clone, Debug)]
enum V {
    None,
    Mark,
    Int(i64),
    Str(String),
    Global(String),
    List(Vec<V>),
    Dict(Vec<(V, V)>),
    Storage { kind: String, key: String },
    Tensor { kind: String, key: String, offset: usize, shape: Vec<usize>, stride: Vec<usize> },
}

struct Unpickler<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Unpickler<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.p.checked_add(n).filter(|e| *e <= self.b.len()).ok_or_else(|| anyhow!("model file is cut off"))?;
        let s = &self.b[self.p..end];
        self.p = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<usize> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?) as usize)
    }
    fn line(&mut self) -> Result<String> {
        let n = self.b[self.p..].iter().position(|c| *c == b'\n').ok_or_else(|| anyhow!("bad pickle"))?;
        let s = String::from_utf8_lossy(self.take(n)?).into_owned();
        self.p += 1;
        Ok(s)
    }
    fn string(&mut self, n: usize) -> Result<V> {
        Ok(V::Str(String::from_utf8_lossy(self.take(n)?).into_owned()))
    }

    /// Reads one pickled object. Only the plain data that weight files contain is understood; nothing is executed.
    fn load(&mut self) -> Result<V> {
        let mut st: Vec<V> = vec![];
        let mut memo: HashMap<usize, V> = HashMap::new();
        fn pop(st: &mut Vec<V>) -> Result<V> {
            st.pop().ok_or_else(|| anyhow!("bad pickle"))
        }
        fn to_mark(st: &mut Vec<V>) -> Result<Vec<V>> {
            let i = st.iter().rposition(|v| matches!(v, V::Mark)).ok_or_else(|| anyhow!("bad pickle"))?;
            let out = st.split_off(i + 1);
            st.pop();
            Ok(out)
        }
        fn set(st: &mut [V], items: Vec<V>) -> Result<()> {
            if let Some(V::Dict(d)) = st.last_mut() {
                let mut it = items.into_iter();
                while let (Some(k), Some(v)) = (it.next(), it.next()) {
                    d.push((k, v));
                }
                return Ok(());
            }
            bail!("bad pickle")
        }
        loop {
            let op = self.u8()?;
            match op {
                0x80 => {
                    self.u8()?;
                }
                b'.' => return pop(&mut st),
                b'(' => st.push(V::Mark),
                b'0' => {
                    pop(&mut st)?;
                }
                b'N' => st.push(V::None),
                b'}' => st.push(V::Dict(vec![])),
                b']' | b')' => st.push(V::List(vec![])),
                0x88 => st.push(V::Int(1)),
                0x89 => st.push(V::Int(0)),
                b'K' => {
                    let v = self.u8()? as i64;
                    st.push(V::Int(v))
                }
                b'M' => {
                    let v = u16::from_le_bytes(self.take(2)?.try_into()?) as i64;
                    st.push(V::Int(v))
                }
                b'J' => {
                    let v = i32::from_le_bytes(self.take(4)?.try_into()?) as i64;
                    st.push(V::Int(v))
                }
                0x8a => {
                    let n = self.u8()? as usize;
                    let raw = self.take(n)?;
                    let mut buf = [if raw.last().is_some_and(|b| b & 0x80 != 0) { 0xff } else { 0 }; 8];
                    for (d, s) in buf.iter_mut().zip(raw) {
                        *d = *s;
                    }
                    st.push(V::Int(i64::from_le_bytes(buf)))
                }
                b'G' => {
                    self.take(8)?;
                    st.push(V::None)
                }
                b'X' | b'T' => {
                    let n = self.u32()?;
                    let v = self.string(n)?;
                    st.push(v)
                }
                b'U' | 0x8c => {
                    let n = self.u8()? as usize;
                    let v = self.string(n)?;
                    st.push(v)
                }
                b'c' => {
                    let v = format!("{}.{}", self.line()?, self.line()?);
                    st.push(V::Global(v))
                }
                b'q' => {
                    let i = self.u8()? as usize;
                    memo.insert(i, st.last().cloned().unwrap_or(V::None));
                }
                b'r' => {
                    let i = self.u32()?;
                    memo.insert(i, st.last().cloned().unwrap_or(V::None));
                }
                b'h' => {
                    let i = self.u8()? as usize;
                    st.push(memo.get(&i).cloned().ok_or_else(|| anyhow!("bad pickle"))?)
                }
                b'j' => {
                    let i = self.u32()?;
                    st.push(memo.get(&i).cloned().ok_or_else(|| anyhow!("bad pickle"))?)
                }
                b't' => {
                    let v = to_mark(&mut st)?;
                    st.push(V::List(v))
                }
                0x85..=0x87 => {
                    let n = (op - 0x84) as usize;
                    if st.len() < n {
                        bail!("bad pickle")
                    }
                    let v = st.split_off(st.len() - n);
                    st.push(V::List(v))
                }
                b'a' => {
                    let v = pop(&mut st)?;
                    if let Some(V::List(l)) = st.last_mut() {
                        l.push(v)
                    }
                }
                b'e' => {
                    let v = to_mark(&mut st)?;
                    if let Some(V::List(l)) = st.last_mut() {
                        l.extend(v)
                    }
                }
                b's' => {
                    let v = pop(&mut st)?;
                    let k = pop(&mut st)?;
                    set(&mut st, vec![k, v])?;
                }
                b'u' => {
                    let v = to_mark(&mut st)?;
                    set(&mut st, v)?;
                }
                b'b' => {
                    pop(&mut st)?; // object attributes (the state dict's _metadata): not needed
                }
                b'Q' => {
                    let V::List(l) = pop(&mut st)? else { bail!("bad storage reference") };
                    let (Some(V::Global(kind)), Some(V::Str(key))) = (l.get(1), l.get(2)) else { bail!("bad storage reference") };
                    st.push(V::Storage { kind: kind.clone(), key: key.clone() })
                }
                b'R' => {
                    let args = pop(&mut st)?;
                    let f = pop(&mut st)?;
                    st.push(Self::reduce(f, args)?)
                }
                _ => bail!("unexpected data in the model file (0x{op:02x})"),
            }
        }
    }

    fn reduce(f: V, args: V) -> Result<V> {
        let (V::Global(name), V::List(a)) = (f, args) else { bail!("bad pickle") };
        let ints = |v: Option<&V>| -> Result<Vec<usize>> {
            let Some(V::List(l)) = v else { bail!("bad tensor") };
            l.iter().map(|x| if let V::Int(i) = x { usize::try_from(*i).context("bad tensor") } else { bail!("bad tensor") }).collect()
        };
        Ok(match name.as_str() {
            "collections.OrderedDict" => V::Dict(vec![]),
            "torch._utils._rebuild_tensor_v2" | "torch._utils._rebuild_tensor" => {
                let (Some(V::Storage { kind, key }), Some(V::Int(off))) = (a.first(), a.get(1)) else { bail!("bad tensor") };
                let (offset, shape, stride) = (usize::try_from(*off).context("bad tensor")?, ints(a.get(2))?, ints(a.get(3))?);
                if shape.len() != stride.len() {
                    bail!("bad tensor")
                }
                V::Tensor { kind: kind.clone(), key: key.clone(), offset, shape, stride }
            }
            "torch._utils._rebuild_parameter" => a.into_iter().next().unwrap_or(V::None),
            _ => bail!("unexpected object in the model file: {name}"),
        })
    }
}

fn to_f32(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn item_size(kind: &str) -> Result<usize> {
    Ok(match kind.rsplit('.').next().unwrap_or("") {
        "FloatStorage" | "IntStorage" => 4,
        "LongStorage" | "DoubleStorage" => 8,
        "HalfStorage" | "ShortStorage" => 2,
        "ByteStorage" | "CharStorage" | "BoolStorage" => 1,
        k => bail!("unknown storage type {k}"),
    })
}

/// Loads every float tensor. A leading `module.` (from multi-GPU training) is removed from the names.
pub fn load(file: &[u8]) -> Result<StateDict> {
    let mut storages: HashMap<String, Vec<f32>> = HashMap::new();
    let root;
    if file.starts_with(b"PK") {
        let mut z = zip::ZipArchive::new(std::io::Cursor::new(file))?;
        let names: Vec<String> = z.file_names().map(String::from).collect();
        let pkl = names.iter().find(|n| n.ends_with("data.pkl")).context("not a PyTorch model")?;
        let base = pkl.trim_end_matches("data.pkl").to_string();
        let mut buf = vec![];
        z.by_name(pkl)?.read_to_end(&mut buf)?;
        root = Unpickler { b: &buf, p: 0 }.load()?;
        if let V::Dict(d) = &root {
            for (_, v) in d {
                if let V::Tensor { kind, key, .. } = v {
                    if kind.ends_with("FloatStorage") && !storages.contains_key(key) {
                        let mut raw = vec![];
                        z.by_name(&format!("{base}data/{key}"))?.read_to_end(&mut raw)?;
                        storages.insert(key.clone(), to_f32(&raw));
                    }
                }
            }
        }
    } else {
        let mut u = Unpickler { b: file, p: 0 };
        u.load()?; // magic number
        u.load()?; // protocol version
        u.load()?; // system info
        root = u.load()?;
        let V::List(keys) = u.load()? else { bail!("bad model file") };
        let mut kinds: HashMap<&str, &str> = HashMap::new();
        if let V::Dict(d) = &root {
            for (_, v) in d {
                if let V::Tensor { kind, key, .. } = v {
                    kinds.insert(key, kind);
                }
            }
        }
        for k in &keys {
            let V::Str(k) = k else { bail!("bad model file") };
            let n = i64::from_le_bytes(u.take(8)?.try_into()?) as usize;
            let kind = kinds.get(k.as_str()).copied().unwrap_or("FloatStorage");
            let raw = u.take(n.checked_mul(item_size(kind)?).context("bad model file")?)?;
            if kind.ends_with("FloatStorage") {
                storages.insert(k.clone(), to_f32(raw));
            }
        }
    }
    let V::Dict(d) = root else { bail!("the file holds no weights") };
    let mut out = StateDict::new();
    for (k, v) in d {
        let (V::Str(name), V::Tensor { kind, key, offset, shape, stride }) = (k, v) else { continue };
        if !kind.ends_with("FloatStorage") {
            continue; // batch counters
        }
        let src = storages.get(&key).context("weights are missing from the file")?;
        let data = values(src, offset, &shape, &stride)?;
        out.insert(name.strip_prefix("module.").unwrap_or(&name).to_string(), Tensor { shape, data });
    }
    Ok(out)
}

/// The numbers of one tensor in reading order. The shape comes from the file, so nothing about it is trusted.
fn values(src: &[f32], offset: usize, shape: &[usize], stride: &[usize]) -> Result<Vec<f32>> {
    const CUT: &str = "weights are cut off";
    let n = shape.iter().try_fold(1usize, |a, s| a.checked_mul(*s)).filter(|n| *n <= src.len()).context(CUT)?;
    if n == 0 {
        return Ok(vec![]);
    }
    // the last value used; when it lies inside the data, so do all the others
    let last = shape.iter().zip(stride).try_fold(offset, |at, (s, st)| at.checked_add((s - 1).checked_mul(*st)?));
    if last.is_none_or(|l| l >= src.len()) {
        bail!(CUT);
    }
    let mut expect = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        expect[i] = expect[i + 1] * shape[i + 1];
    }
    if shape.iter().zip(stride).zip(&expect).all(|((s, a), b)| *s == 1 || a == b) {
        return Ok(src[offset..offset + n].to_vec());
    }
    Ok((0..n).map(|i| src[offset + shape.iter().zip(stride).zip(&expect).map(|((s, st), e)| (i / e % s) * st).sum::<usize>()]).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_tensors_and_refuses_impossible_ones() {
        let src: Vec<f32> = (0..6).map(|v| v as f32).collect();
        assert_eq!(values(&src, 0, &[2, 3], &[3, 1]).unwrap(), src);
        assert_eq!(values(&src, 0, &[3, 2], &[1, 3]).unwrap(), [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]); // stored transposed
        assert_eq!(values(&src, 4, &[2], &[1]).unwrap(), [4.0, 5.0]);
        assert!(values(&src, 5, &[2], &[1]).is_err());
        assert!(values(&src, usize::MAX, &[2], &[1]).is_err());
        assert!(values(&src, 0, &[usize::MAX, 2], &[1, 1]).is_err());
        assert!(values(&src, 0, &[2, 2], &[usize::MAX, 1]).is_err());
    }

    #[test]
    fn damaged_files_are_errors_not_crashes() {
        for f in [&b""[..], b"PK", b"PK\x03\x04garbage", b"\x80\x02.", b"\x80\x02cos\nsystem\n(X\x03\0\0\0dirtR."] {
            assert!(load(f).is_err());
        }
    }
}
