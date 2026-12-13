# Instala las dependencias de NeuroScale Studio en el Python activo.
#   .\tools\install_deps.ps1          (para ejecutar el programa)
#   .\tools\install_deps.ps1 -Build   (además PyTorch CPU, ONNX y PyInstaller, para compilar)
param([switch]$Build)
# Los programas externos (curl, pip, python) escriben avisos en stderr: en PowerShell 5.1 eso
# no debe contar como error; cada paso comprueba $LASTEXITCODE y los comandos usan -ErrorAction Stop.
$ErrorActionPreference = 'Continue'
$root = Split-Path $PSScriptRoot -Parent
$req = if ($Build) { 'requirements-build.txt' } else { 'requirements.txt' }
python -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw 'pip fallo' }
python -m pip install --retries 10 -r (Join-Path $root $req)
if ($LASTEXITCODE -ne 0) { throw "Fallo al instalar $req" }
python -c "import onnxruntime as o, cv2, customtkinter; print('OK onnxruntime', o.__version__, o.get_available_providers())"
