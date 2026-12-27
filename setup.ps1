# Downloads the models and DLLs that build.ps1 packs into the exe (about 290 MB) and checks each one.
# Files that are already there and correct are kept, so it can be run again after a failure.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # the progress bar makes Windows PowerShell download very slowly
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
Add-Type -AssemblyName System.IO.Compression.FileSystem

$easyocr = 'https://github.com/JaidedAI/EasyOCR/releases/download'
$nuget = 'https://api.nuget.org/v3-flatcontainer'
$pypi = 'https://files.pythonhosted.org/packages/fe/7f/8aa446529fa14523e5c18f89e823afc95526689f76a75efe68a82a10d850'
$packages = @(
    @{ Url = "$easyocr/pre-v1.1.6/craft_mlt_25k.zip"; Entry = 'craft_mlt_25k.pth'; To = 'models\craft_mlt_25k.pth'
       Sha = '4a5efbfb48b4081100544e75e1e2b57f8de3d84f213004b14b85fd4b3748db17' }
    @{ Url = "$easyocr/v1.3/english_g2.zip"; Entry = 'english_g2.pth'; To = 'models\english_g2.pth'
       Sha = 'e2272681d9d67a04e2dff396b6e95077bc19001f8f6d3593c307b9852e1c29e8' }
    @{ Url = "$easyocr/pre-v1.1.6/devanagari.zip"; Entry = 'devanagari.pth'; To = 'models\devanagari.pth'
       Sha = '1a8d0abb2032c0ec9d06639bc078b7686c10cf3b8193fe42a6382bc6846ae4a3' }
    @{ Url = "$nuget/microsoft.ml.onnxruntime.directml/1.24.4/microsoft.ml.onnxruntime.directml.1.24.4.nupkg"
       Entry = 'runtimes/win-x64/native/onnxruntime.dll'; To = 'libs\onnxruntime.dll'
       Sha = 'e7eedec6a6f26dc39dc948276a75ef6d2bee3fff944d874ceed0bbd3b97bff40' }
    @{ Url = "$nuget/microsoft.ai.directml/1.15.4/microsoft.ai.directml.1.15.4.nupkg"
       Entry = 'bin/x64-win/DirectML.dll'; To = 'libs\DirectML.dll'
       Sha = '9c9e6d822561c6c41b90e6994b3e8857cf1d66dbfb1e0c4c799c7c89b4e92da1' }
    @{ Url = "$pypi/pypdfium2-5.15.2-py3-none-win_amd64.whl"; Entry = 'pypdfium2_raw/pdfium.dll'; To = 'libs\pdfium.dll'
       Sha = '42d87f68957d745ce9377dfb1d8d63691e19082a7ec29ff421d22779d3142b29' }
)

foreach ($p in $packages) {
    $to = Join-Path $PSScriptRoot $p.To
    $name = Split-Path $to -Leaf
    if ((Test-Path $to) -and (Get-FileHash $to -Algorithm SHA256).Hash -eq $p.Sha) { Write-Host "$name is already there"; continue }
    New-Item -ItemType Directory -Force (Split-Path $to) | Out-Null
    $part = "$to.part"
    $zip = "$to.zip"
    try {
        Write-Host "Downloading $name..."
        Invoke-WebRequest $p.Url -OutFile $zip -UseBasicParsing
        $z = [IO.Compression.ZipFile]::OpenRead($zip)
        try {
            $entry = $z.GetEntry($p.Entry)
            if (-not $entry) { throw "$($p.Entry) is not in $($p.Url)" }
            [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $part, $true)
        } finally { $z.Dispose() }
        $sha = (Get-FileHash $part -Algorithm SHA256).Hash
        if ($sha -ne $p.Sha) { throw "$name is not the expected file (SHA-256 $sha)." }
        Move-Item $part $to -Force
    } finally {
        Remove-Item $zip, $part -Force -ErrorAction SilentlyContinue
    }
}
Write-Host 'Ready. Now run build.ps1.'
