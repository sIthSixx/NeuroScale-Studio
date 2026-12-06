# Compila NeuroScale Studio con PyInstaller (Windows, PowerShell).
# Ejecutar desde la carpeta del repositorio, con el entorno de Python activado:
#   .\.venv\Scripts\Activate.ps1
#   .\build.ps1
# GitHub Actions usa este mismo script (.github/workflows/build.yml).
#
# Antes de compilar deben existir:
#   weights\RealESRGAN_x4plus.pth          (67,040,989 bytes)
#   weights\RealESRGAN_x4plus_anime_6B.pth (17,938,799 bytes)
#   ffmpeg.exe                              (build de FFmpeg para Windows)
# Ver README.md > "Compilar el ejecutable".

$ErrorActionPreference = 'Stop'

# Carpeta site-packages del Python activo (venv local o el de GitHub Actions)
$sp = (python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])").Trim()

foreach ($p in 'weights\RealESRGAN_x4plus.pth', 'weights\RealESRGAN_x4plus_anime_6B.pth', 'ffmpeg.exe',
               "$sp\basicsr\archs", "$sp\realesrgan\archs") {
    if (-not (Test-Path $p)) { throw "Falta: $p" }
}

pyinstaller --clean --noconfirm --onedir --windowed `
    --name "NeuroScale_Studio" `
    --collect-all customtkinter `
    --collect-submodules basicsr `
    --collect-submodules realesrgan `
    --add-data "$sp\basicsr;basicsr" `
    --add-data "$sp\realesrgan;realesrgan" `
    --add-data "weights;weights" `
    --add-binary "ffmpeg.exe;." `
    neuroscale_studio.py
if ($LASTEXITCODE -ne 0) { throw "PyInstaller fallo (codigo $LASTEXITCODE)" }

Write-Host "`nListo: dist\NeuroScale_Studio\NeuroScale_Studio.exe (distribuye la carpeta completa)."
