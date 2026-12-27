<p align="center"><img src="icon.png" width="96" alt=""></p>
<h1 align="center">Text Extractor</h1>
<p align="center">Reads the text in images and PDFs on your own Windows PC, using the graphics card.</p>
<p align="center"><a href="#build">Build</a> · <a href="#use">Use</a> · <a href="#privacy">Privacy</a></p>

<img src="docs/screenshot.png" alt="Text Extractor with a picture in the middle and the text it read on the right" width="100%">

- **English and Nepali / Hindi** are built in. Other languages are downloaded from the **Languages** button.
- **Images, PDFs and folders**: add them with a button, drag and drop, Ctrl+V, a Google Drive link (Ctrl+L) or a screen capture (Ctrl+Shift+S).
- **Any DirectX 12 graphics card** through DirectML. Without a usable one it runs on the processor, more slowly.
- **One exe**, with the models and libraries inside.
- **Command line**: `TextExtractor.exe --json picture.png "file.pdf#2" > out.json` (`#2` is the second page).

Recognition makes mistakes, mostly in punctuation and with languages that are not installed. Check important text.

## Build

You need Windows 10 or 11 (64-bit), [Rust](https://rustup.rs) and the Visual Studio C++ build tools. The window uses Microsoft Edge WebView2, which Windows 11 includes.

```
powershell -ExecutionPolicy Bypass -File setup.ps1
powershell -ExecutionPolicy Bypass -File build.ps1
```

`setup.ps1` downloads the models and libraries from EasyOCR's GitHub releases, NuGet and PyPI (about 340 MB) and checks the SHA-256 of each. `build.ps1` makes `TextExtractor.exe` (about 320 MB). Tests: `cargo test --release`.

## Use

Run `TextExtractor.exe` and add a file. Settings, downloaded languages and the unpacked libraries are kept in `%LOCALAPPDATA%\TextExtractor`.

By default the app watches the clipboard for new pictures while it is open. You can turn that off in its options.

## Privacy

Pictures, PDFs and text are read on your PC and are not uploaded. The app goes online only when you ask it to:

- to download a language, from GitHub;
- to open a Google Drive link, from Google. Those files are saved in `Downloads\Text Extractor`.

ONNX Runtime's telemetry is switched off.

## License

MIT, see [LICENSE](LICENSE). The models and libraries have their own licenses, listed in [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md). DirectML is not open source.
