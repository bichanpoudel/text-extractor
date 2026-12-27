//! Where the program's big parts live. The finished exe carries its libraries and models at its own end
//! (written there by `pack`); downloaded languages are kept in the user's AppData folder.
use crate::langs;
use anyhow::{Context, Result};
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

pub const MAGIC: &[u8; 8] = b"TXTEXTR2";

struct Bundle {
    map: Mmap,
    items: HashMap<String, (usize, usize)>,
}

fn open_bundle(path: &Path) -> Option<Bundle> {
    let map = unsafe { Mmap::map(&File::open(path).ok()?).ok()? };
    let n = map.len();
    if n < 16 || &map[n - 8..] != MAGIC {
        return None;
    }
    let len = u64::from_le_bytes(map[n - 16..n - 8].try_into().ok()?) as usize;
    let index = map.get(n.checked_sub(16 + len)?..n - 16)?;
    let items = serde_json::from_slice(index).ok()?;
    Some(Bundle { map, items })
}

fn bundle() -> Option<&'static Bundle> {
    static B: OnceLock<Option<Bundle>> = OnceLock::new();
    B.get_or_init(|| {
        if let Some(p) = std::env::var_os("TEXT_EXTRACTOR_BUNDLE") {
            return open_bundle(Path::new(&p)); // development builds without attached models
        }
        open_bundle(&std::env::current_exe().ok()?)
    })
    .as_ref()
}

fn bundled(name: &str) -> Option<&'static [u8]> {
    let b = bundle()?;
    let (at, len) = *b.items.get(name)?;
    b.map.get(at..at + len)
}

fn local() -> PathBuf {
    std::env::var_os("LOCALAPPDATA").map(PathBuf::from).unwrap_or_else(std::env::temp_dir).join("TextExtractor")
}

pub fn data_dir() -> PathBuf {
    let d = local();
    let _ = std::fs::create_dir_all(&d);
    d
}

pub fn models_dir() -> PathBuf {
    let d = local().join("models");
    let _ = std::fs::create_dir_all(&d);
    d
}

/// The files a model consists of, in the order they are saved (the last one marks it complete).
pub fn parts(key: &str) -> &'static [&'static str] {
    if key == "craft" { &["onnx"] } else { &["cnn.onnx", "rnn.onnx"] }
}

pub fn model_file(key: &str, part: &str) -> PathBuf {
    models_dir().join(format!("{key}.{part}"))
}

pub fn is_builtin(key: &str) -> bool {
    bundle().is_some_and(|b| b.items.contains_key(&format!("{key}.{}", parts(key)[0])))
}

pub fn is_installed(key: &str) -> bool {
    is_builtin(key) || parts(key).iter().all(|p| model_file(key, p).is_file())
}

pub enum Model {
    Builtin(&'static [u8]),
    File(Mmap),
}
impl std::ops::Deref for Model {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Model::Builtin(b) => b,
            Model::File(m) => m,
        }
    }
}

pub fn model(key: &str, part: &str) -> Result<Model> {
    if let Some(b) = bundled(&format!("{key}.{part}")) {
        return Ok(Model::Builtin(b));
    }
    let title = langs::pack(key).map_or(key, |p| &p.title);
    let f = File::open(model_file(key, part)).with_context(|| format!("the “{title}” language is not downloaded"))?;
    Ok(Model::File(unsafe { Mmap::map(&f)? }))
}

/// Path of a bundled DLL, written to disk the first time (Windows can only load libraries from files).
pub fn library(name: &str) -> Result<PathBuf> {
    let bytes = bundled(name).with_context(|| format!("{name} is missing from the program"))?;
    let dir = data_dir().join("runtime").join(env!("CARGO_PKG_VERSION"));
    std::fs::create_dir_all(&dir)?;
    let path = dir.join(name);
    if std::fs::read(&path).is_ok_and(|b| b == bytes) {
        return Ok(path);
    }
    let tmp = dir.join(format!("{name}.{}.tmp", std::process::id()));
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, &path).with_context(|| format!("could not set up {name}"))?;
    Ok(path)
}
