# Instala las dependencias de NeuroScale Studio en el Python activo.
#   .\tools\install_deps.ps1            (dependencias de la app)
#   .\tools\install_deps.ps1 -Build     (ademas PyInstaller, para compilar)
#
# basicsr 1.4.2 solo existe como codigo fuente y su setup.py no funciona en
# Python 3.13 (lee __version__ con locals()), asi que se descarga, se corrige
# y se instala aparte. Despues se corrige su import de torchvision.
param([switch]$Build)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent

function Invoke-Py { python @args; if ($LASTEXITCODE -ne 0) { throw "Fallo: python $args" } }

Invoke-Py -m pip install --upgrade pip
Invoke-Py -m pip install 'torch==2.7.1+cu118' 'torchvision==0.22.1+cu118' --extra-index-url https://download.pytorch.org/whl/cu118

$tmp = Join-Path ([IO.Path]::GetTempPath()) 'neuroscale_basicsr'
if (Test-Path $tmp) { Remove-Item $tmp -Recurse -Force }
New-Item -ItemType Directory $tmp | Out-Null
# Se baja el .tar.gz directamente de PyPI: "pip download" fallaria al leer su setup.py roto
Invoke-Py (Join-Path $PSScriptRoot 'fetch_sdist.py') basicsr 1.4.2 $tmp
$src = (Get-ChildItem $tmp -Directory -Filter 'basicsr-*').FullName
Invoke-Py (Join-Path $PSScriptRoot 'fix_setup_version.py') (Join-Path $src 'setup.py')
Invoke-Py -m pip install $src
Remove-Item $tmp -Recurse -Force

Invoke-Py -m pip install -r (Join-Path $root 'requirements.txt')
if ($Build) { Invoke-Py -m pip install pyinstaller }
Invoke-Py (Join-Path $PSScriptRoot 'patch_basicsr.py')
Invoke-Py -c "import torch, cv2, customtkinter, realesrgan; from basicsr.archs.rrdbnet_arch import RRDBNet; print('OK torch', torch.__version__)"
