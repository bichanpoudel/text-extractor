//! Build step: converts the bundled models and attaches them, with the DLLs, to the end of the exe.
//!   pack <TextExtractor.exe> <output.exe> <models folder> <libs folder>
#[path = "../onnx.rs"]
mod onnx;
#[path = "../pth.rs"]
mod pth;

use anyhow::{Context, Result};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let [exe, out, models, libs] = &a[..] else { anyhow::bail!("pack <exe> <output> <models> <libs>") };
    let mut index: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut data = std::fs::read(exe)?;
    let mut add = |name: &str, bytes: &[u8]| {
        while data.len() % 64 != 0 {
            data.push(0);
        }
        index.insert(name.into(), (data.len(), bytes.len()));
        data.extend_from_slice(bytes);
        println!("{name}: {:.1} MB", bytes.len() as f64 / 1e6);
    };
    for lib in ["DirectML.dll", "onnxruntime.dll", "pdfium.dll"] {
        add(lib, &std::fs::read(Path::new(libs).join(lib)).with_context(|| lib.to_string())?);
    }
    for (file, key, generation) in [("craft_mlt_25k.pth", "craft", None), ("english_g2.pth", "english_g2", Some(2)), ("devanagari.pth", "devanagari_g1", Some(1))] {
        let pth = std::fs::read(Path::new(models).join(file)).with_context(|| file.to_string())?;
        for (ending, bytes) in onnx::convert(&pth, generation)? {
            add(&format!("{key}.{ending}"), &bytes);
        }
    }
    let json = serde_json::to_vec(&index)?;
    data.extend_from_slice(&json);
    data.extend_from_slice(&(json.len() as u64).to_le_bytes());
    data.extend_from_slice(b"TXTEXTR2");
    std::fs::File::create(out)?.write_all(&data)?;
    println!("{out}: {:.0} MB", data.len() as f64 / 1e6);
    Ok(())
}
