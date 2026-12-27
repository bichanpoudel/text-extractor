# Builds TextExtractor.exe (one file: app, models and GPU libraries). Needs Rust: https://rustup.rs
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
cargo build --release
if ($LASTEXITCODE) { throw 'The build failed.' }
.\target\release\pack.exe target\release\TextExtractor.exe TextExtractor.exe models libs
if ($LASTEXITCODE) { throw 'Packing failed.' }
Write-Host 'Done: TextExtractor.exe. The target folder can be deleted.'
