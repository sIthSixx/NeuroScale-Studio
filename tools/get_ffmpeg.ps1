# Descarga FFmpeg (compilación GPL compartida de BtbN, rama estable 9.1) a la carpeta ffmpeg.
# Los programas externos (curl, pip, python) escriben avisos en stderr: en PowerShell 5.1 eso
# no debe contar como error; cada paso comprueba $LASTEXITCODE y los comandos usan -ErrorAction Stop.
$ErrorActionPreference = 'Continue'
$root = Split-Path $PSScriptRoot -Parent
$dest = Join-Path $root 'ffmpeg'
$zip = Join-Path ([IO.Path]::GetTempPath()) 'neuroscale_ffmpeg.zip'
$tmp = Join-Path ([IO.Path]::GetTempPath()) 'neuroscale_ffmpeg'
curl.exe -sS -L --fail --retry 5 --ssl-no-revoke -o $zip 'https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-n9.1-latest-win64-gpl-shared-9.1.zip'
if ($LASTEXITCODE -ne 0) { throw 'No se pudo descargar FFmpeg' }
if (Test-Path $tmp) { Remove-Item $tmp -Recurse -Force -ErrorAction Stop }
Expand-Archive $zip -DestinationPath $tmp -ErrorAction Stop
$src = (Get-ChildItem $tmp -Directory | Select-Object -First 1).FullName
if (Test-Path $dest) { Remove-Item $dest -Recurse -Force -ErrorAction Stop }
New-Item -ItemType Directory $dest | Out-Null
Copy-Item "$src\bin\ffmpeg.exe", "$src\bin\ffprobe.exe" $dest -ErrorAction Stop
Copy-Item "$src\bin\*.dll" $dest -ErrorAction Stop
Copy-Item "$src\LICENSE.txt" $dest -ErrorAction SilentlyContinue
Remove-Item $zip, $tmp -Recurse -Force
& "$dest\ffmpeg.exe" -hide_banner -version | Select-Object -First 1
