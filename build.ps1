# Compila NeuroScale Studio con PyInstaller (Windows, PowerShell).
# Ejecutar desde la carpeta del repositorio, con el entorno de Python activado:
#   .\.venv\Scripts\Activate.ps1
#   .\tools\install_deps.ps1 -Build
#   .\tools\get_models.ps1        (pesos oficiales -> models\*.onnx)
#   .\tools\get_ffmpeg.ps1        (FFmpeg -> ffmpeg\)
#   .\build.ps1                   (-> dist\NeuroScale Studio\)
#   iscc installer.iss            (opcional: instalador en Output\)
# GitHub Actions hace lo mismo (.github/workflows/build.yml).
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

$version = (python -c "import sys; sys.path.insert(0, '.'); from neuroscale.paths import APP_VERSION; print(APP_VERSION)").Trim()
$models = 'RealESRGAN_x4plus', 'RealESRGAN_x2plus', 'RealESRGAN_x4plus_anime_6B', 'realesr-general-x4v3', 'realesr-animevideov3'
$need = @('ffmpeg\ffmpeg.exe', 'ffmpeg\ffprobe.exe', 'assets\neuroscale.ico')
foreach ($m in $models) { $need += "models\$($m)_fp16.onnx"; $need += "models\$($m)_fp32.onnx" }
foreach ($p in $need) { if (-not (Test-Path $p)) { throw "Falta: $p (ver los pasos al principio de build.ps1)" } }

if (-not (Test-Path build)) { New-Item -ItemType Directory build | Out-Null }

# Información de versión del .exe (Propiedades > Detalles)
$v = ($version.Split('.') + @('0', '0', '0'))[0..3] -join ', '
$info = @"
VSVersionInfo(
  ffi=FixedFileInfo(filevers=($v), prodvers=($v), mask=0x3f, flags=0x0, OS=0x40004, fileType=0x1, subtype=0x0, date=(0, 0)),
  kids=[
    StringFileInfo([StringTable('0C0A04B0', [
      StringStruct('CompanyName', 'Kimera Studio'),
      StringStruct('FileDescription', 'NeuroScale Studio'),
      StringStruct('FileVersion', '$version'),
      StringStruct('InternalName', 'NeuroScale Studio'),
      StringStruct('LegalCopyright', 'Copyright (C) 2026 Cesar Neftali Urena - GPL-3.0'),
      StringStruct('OriginalFilename', 'NeuroScale Studio.exe'),
      StringStruct('ProductName', 'NeuroScale Studio'),
      StringStruct('ProductVersion', '$version')])]),
    VarFileInfo([VarStruct('Translation', [0x0C0A, 1200])])
  ]
)
"@
[IO.File]::WriteAllText((Join-Path $PSScriptRoot 'build\version_info.txt'), $info)

# Solo los modelos que usa el programa
$stage = 'build\models'
if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
New-Item -ItemType Directory $stage | Out-Null
foreach ($m in $models) { Copy-Item "models\$($m)_fp16.onnx", "models\$($m)_fp32.onnx" $stage }

# PyInstaller escribe su progreso en stderr: en PowerShell 5.1 eso no debe contar como error
$ErrorActionPreference = 'Continue'
pyinstaller --clean --noconfirm --onedir --windowed `
    --name "NeuroScale Studio" `
    --icon assets\neuroscale.ico `
    --version-file build\version_info.txt `
    --collect-all customtkinter `
    --collect-binaries onnxruntime `
    --exclude-module torch --exclude-module torchvision --exclude-module onnx `
    --exclude-module matplotlib --exclude-module scipy --exclude-module pandas `
    --add-data "assets;assets" `
    --add-data "build\models;models" `
    --add-data "LICENSE;." `
    neuroscale_studio.py
$code = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
if ($code -ne 0) { throw "PyInstaller fallo (codigo $code)" }

$dist = 'dist\NeuroScale Studio'
# FFmpeg va junto al .exe y se copia aparte: si pasa por PyInstaller, sus DLL se duplican en _internal
Copy-Item ffmpeg (Join-Path $dist 'ffmpeg') -Recurse -Force
$files = Get-ChildItem $dist -Recurse -File | Measure-Object Length -Sum
Write-Host ("`nListo: $dist\NeuroScale Studio.exe  ({0} archivos, {1:N0} MB). Distribuye la carpeta completa." -f $files.Count, ($files.Sum / 1MB))
