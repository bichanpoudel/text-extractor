# Third-party notices

Text Extractor's own code is under the MIT license (see `LICENSE`). It builds on the work below.

## Code and data in this repository

- **EasyOCR** (Apache-2.0, JaidedAI): the steps that prepare images, group boxes and decode text in `src/ocr.rs`, `src/cv.rs` and `src/onnx.rs` are rewritten in Rust to match EasyOCR's behaviour, with changes. The alphabets, model addresses and checksums in `assets/langs.json` match EasyOCR's models. Text: `docs/licenses/EasyOCR-Apache-2.0.txt`.
- **CRAFT** (MIT, Copyright (c) 2019-present NAVER Corp.): the detector network and its box finding. Text: `docs/licenses/CRAFT-MIT.txt`.
- Some image operations reproduce the results of OpenCV and Pillow. None of their code is included.

## Downloaded by `setup.ps1` and packed into the exe

| File | From | License |
| --- | --- | --- |
| `craft_mlt_25k.pth` | EasyOCR releases, originally CRAFT | MIT (CRAFT) |
| `english_g2.pth`, `devanagari.pth` | EasyOCR releases | EasyOCR is Apache-2.0; its releases state no separate license for the models |
| `onnxruntime.dll` 1.24.4 | NuGet, Microsoft.ML.OnnxRuntime.DirectML | MIT |
| `DirectML.dll` 1.15.4 | NuGet, Microsoft.AI.DirectML | Microsoft Software License Terms (not open source) |
| `pdfium.dll` build 8149 | PyPI, pypdfium2 5.15.2 | BSD-3-Clause and Apache-2.0, plus the licenses of the libraries inside it |

Languages downloaded in the app also come from the EasyOCR releases.

## If you give someone a built exe

The exe contains all of the above and the Rust crates in `Cargo.lock`. Ship their license texts with it: the ones in the NuGet packages and in the pypdfium2 wheel (`licenses/` folder), and those of the crates. DirectML may be distributed as part of an application for Windows, not on its own.
