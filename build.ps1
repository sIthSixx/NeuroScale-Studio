# Compila NeuroScale Studio con PyInstaller (Windows, PowerShell).
# Ejecutar desde la carpeta del repositorio, con el entorno virtual activado:
#   .\.venv\Scripts\Activate.ps1
#   .\build.ps1
#
# Antes de compilar deben existir:
#   weights\RealESRGAN_x4plus.pth          (67,040,989 bytes)
#   weights\RealESRGAN_x4plus_anime_6B.pth (17,938,799 bytes)
#   ffmpeg.exe                              (build de FFmpeg para Windows)
# Ver README.md > "Compilar el ejecutable".

$ErrorActionPreference = 'Stop'

foreach ($p in 'weights\RealESRGAN_x4plus.pth', 'ffmpeg.exe',
               '.venv\Lib\site-packages\basicsr\archs', '.venv\Lib\site-packages\realesrgan\archs') {
    if (-not (Test-Path $p)) { throw "Falta: $p" }
}

pyinstaller --clean --noconfirm --onedir --windowed `
    --name "NeuroScale_Studio" `
    --collect-all customtkinter `
    --collect-submodules basicsr `
    --collect-submodules realesrgan `
    --add-data ".venv\Lib\site-packages\basicsr;basicsr" `
    --add-data ".venv\Lib\site-packages\realesrgan;realesrgan" `
    --add-data "weights;weights" `
    --add-binary "ffmpeg.exe;." `
    neuroscale_studio.py

Write-Host "`nListo: dist\NeuroScale_Studio\NeuroScale_Studio.exe (distribuye la carpeta completa)."
