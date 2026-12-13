# Descarga los pesos oficiales de Real-ESRGAN y los convierte a ONNX en la carpeta models.
# Necesita las dependencias de compilación (.\tools\install_deps.ps1 -Build).
# Los programas externos (curl, pip, python) escriben avisos en stderr: en PowerShell 5.1 eso
# no debe contar como error; cada paso comprueba $LASTEXITCODE y los comandos usan -ErrorAction Stop.
$ErrorActionPreference = 'Continue'
$root = Split-Path $PSScriptRoot -Parent
$w = Join-Path $root 'weights'
New-Item -ItemType Directory -Force $w | Out-Null
$gh = 'https://github.com/xinntao/Real-ESRGAN/releases/download'
$models = [ordered]@{
    'RealESRGAN_x4plus.pth'          = @("$gh/v0.1.0/RealESRGAN_x4plus.pth", 67040989)
    'RealESRGAN_x2plus.pth'          = @("$gh/v0.2.1/RealESRGAN_x2plus.pth", 67061725)
    'RealESRGAN_x4plus_anime_6B.pth' = @("$gh/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth", 17938799)
    'realesr-general-x4v3.pth'       = @("$gh/v0.2.5.0/realesr-general-x4v3.pth", 4885111)
    'realesr-animevideov3.pth'       = @("$gh/v0.2.5.0/realesr-animevideov3.pth", 2504012)
}
foreach ($name in $models.Keys) {
    $dest = Join-Path $w $name
    $url, $size = $models[$name]
    if (-not (Test-Path $dest) -or (Get-Item $dest).Length -ne $size) {
        curl.exe -sS -L --fail --retry 5 --ssl-no-revoke -o $dest $url
        if ($LASTEXITCODE -ne 0) { throw "No se pudo descargar $name" }
    }
    $len = (Get-Item $dest).Length
    if ($len -ne $size) { throw "$name mide $len bytes, se esperaban $size" }
}
python (Join-Path $PSScriptRoot 'export_onnx.py') $w (Join-Path $root 'models')
if ($LASTEXITCODE -ne 0) { throw 'Fallo la conversion a ONNX' }
