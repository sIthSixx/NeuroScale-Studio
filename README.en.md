<div align="center">

# NeuroScale Studio

**AI video upscaling for editors: take your clips to 1080p, 2K or 4K on any graphics card.**

![License: GPL v3](https://img.shields.io/badge/license-GPLv3-blue.svg)
![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)
![Windows](https://img.shields.io/badge/platform-Windows%2010%20%2F%2011-0078D6?logo=windows&logoColor=white)
![GPU](https://img.shields.io/badge/GPU-NVIDIA%20%C2%B7%20AMD%20%C2%B7%20Intel-14b8a6)
![Real-ESRGAN](https://img.shields.io/badge/models-Real--ESRGAN-14b8a6)

[Español](README.md) · **English**

</div>

---

NeuroScale Studio is a desktop application for **video editors** who need to rescue low-resolution footage. It rebuilds detail frame by frame with the **Real-ESRGAN** models and saves the result with **FFmpeg**, keeping the audio and correct color.

Since version 5.0 the AI runs on **ONNX Runtime + DirectML**: it uses whatever graphics card you have (NVIDIA, AMD or Intel) and falls back to the CPU when there is no compatible one.

Created by **César Neftalí Ureña** — © 2026, free software under GPL v3. Label: Kimera Studio.

## Features

**AI upscaling**
- Target-based output: **1080p, 2K or 4K**, keeping the original aspect ratio.
- Four models:
  | Model | Best for |
  |---|---|
  | General | Real footage, games and screen recordings. Highest quality. |
  | General fast | Much faster, good quality with less load. |
  | Anime | Clean lines and flat colors. Highest quality. |
  | Anime video | Anime in motion, very fast and stable between frames. |
- When doubling the size is enough, the ×2 model is used (more faithful and faster).
- **Faithful / Balance / Detail** presets.

**Image quality**
- Block and noise cleanup before the AI, AI strength, sharpening, flicker stabilizer and grain.
- AI preview on the current frame, with **Original / Split / AI** views and 100 % zoom.

**Export**
- **MP4 H.264**, **MP4 HEVC** or **MOV ProRes 422 HQ** (to keep editing).
- Your card's hardware encoder (NVIDIA NVENC, AMD AMF, Intel Quick Sync) or software encoding when there is none.
- Correct **BT.709** color and audio in a single pass.

**Comfortable workflow**
- Clip list: add several videos and upscale them all in a row.
- Timeline with thumbnails and waveform, **IN / OUT** marks to process only a section.
- **Test 5 s** to check your settings before the full render.
- Update button in the top bar: downloads and installs the new version without leaving the program.

**Takes care of your machine**
- Automatic tile size based on the card's memory, with recovery if it runs out.
- **Eco / Balanced / Maximum** power modes, temperature limit (NVIDIA) and live monitor.
- Option to keep Windows from sleeping during long renders.

## Measured speed

Laptop with an RTX 3060 (6 GB), 856×480 clip to 1080p:

| Model | v4.5 | v5.0 |
|---|---|---|
| General | 0.44 fps · 4.2 GB · 77 °C | **0.80 fps · 2.2 GB · 64 °C** |
| General fast | 4.5 fps | **11 fps** |

The image is practically identical to the original models (49 dB PSNR against PyTorch: the difference is not visible). It was also tested on an Intel UHD integrated GPU.

## Requirements

| | Minimum |
|---|---|
| System | Windows 10 / 11, 64-bit |
| Graphics card | Any DirectX 12 card (NVIDIA, AMD or Intel). Without one it runs on the CPU, much slower. Recommended: 4 GB of video memory or more. |
| Disk | ~700 MB for the program, plus space for the output videos |

## Download

[**Releases**](../../releases) has two options:

- **`NeuroScale_Studio_vX.Y_installer.exe`** (recommended): installs the program, creates the shortcuts and lets you update from the program's button.
- **`NeuroScale_Studio_vX.Y_Portable.zip`**: unzip and run `NeuroScale Studio.exe`. Always move the whole folder.

Everything is included: AI models and FFmpeg. Nothing else to install.

## Run from source

```powershell
git clone https://github.com/sIthSixx/NeuroScale-Studio.git
cd NeuroScale-Studio
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
.\tools\install_deps.ps1 -Build
.\tools\get_models.ps1
.\tools\get_ffmpeg.ps1
python neuroscale_studio.py
```

- `get_models.ps1` downloads the official Real-ESRGAN weights and converts them to ONNX in `models\` (it needs PyTorch, used only for this conversion).
- `get_ffmpeg.ps1` puts FFmpeg in `ffmpeg\`. FFmpeg on your `PATH` works too.

### Layout

| File | What it does |
|---|---|
| `neuroscale_studio.py` | Entry point. |
| `neuroscale/engine.py` | AI engine (ONNX Runtime: DirectML or CPU). |
| `neuroscale/render.py` | Threaded render: FFmpeg → AI → finishing → FFmpeg. |
| `neuroscale/media.py` | Video info, encoders and audio. |
| `neuroscale/gpu.py` | Graphics cards and temperature monitor. |
| `neuroscale/updater.py` | Updates from GitHub Releases. |
| `neuroscale/selftest.py` | Automatic test of the executable. |
| `neuroscale/ui/` | Interface (CustomTkinter). |
| `tools/export_onnx.py` | Model conversion to ONNX. |

## Build

With the environment above ready:

```powershell
.\build.ps1
iscc installer.iss
```

`build.ps1` puts the program in `dist\NeuroScale Studio\`; Inno Setup creates the installer in `Output\`. To check an executable without opening the window: `"NeuroScale Studio.exe" --selftest` (writes `selftest.log` to `%APPDATA%\NeuroScale Studio`).

### Automatic build on GitHub

When a version tag is pushed, GitHub Actions builds, tests the executable and publishes the installer and the portable zip to Releases:

```powershell
git tag v5.0
git push origin v5.0
```

The tag must match `APP_VERSION` in `neuroscale/paths.py`. **Actions → Compilar y publicar → Run workflow** makes a test build without publishing anything.

## Troubleshooting

| Symptom | What to check |
|---|---|
| Error during a render | Details are saved to `%APPDATA%\NeuroScale Studio\errores.log` (☰ menu → open the logs folder). |
| Very slow | Check which device the top bar shows. If it says CPU, update your graphics drivers or pick the card in Settings. |
| The image looks wrong on a specific card | The program switches to full precision by itself when it detects broken results; if it persists, choose the CPU in Settings and open an issue. |
| No temperature shown | Only NVIDIA cards report it; AMD and Intel show usage and memory. |

## Version history

| Version | Milestones |
|---|---|
| 0.1 Alpha | First prototype: Real-ESRGAN + CustomTkinter interface. |
| 3.5 Stable | Stable build: bundled models, before/after comparison, IN/OUT trimming. |
| 4.0 Studio Suite | Target-based output (1080p/2K/4K), FFmpeg NVENC, quality chain, waveform timeline. |
| 4.5 | Final build with PyTorch + CUDA. |
| 5.0 | New engine for any card (ONNX Runtime + DirectML), new interface, clip list, ProRes, installer and in-app updates. |

Each code version has its tag: on GitHub, open the branch selector, **Tags** tab.

## Contributing

Issues and pull requests are welcome, in Spanish or English. When reporting a bug, include your graphics card, driver version and steps to reproduce, and attach `errores.log` if it exists. The ☰ menu → copy system report also helps.

## Credits

- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) and [BasicSR](https://github.com/XPixelGroup/BasicSR) by Xintao Wang et al. (BSD-3-Clause): upscaling models and architecture.
- [ONNX Runtime](https://onnxruntime.ai/) with DirectML, by Microsoft (MIT): runs the AI.
- [FFmpeg](https://ffmpeg.org/) (GPL), build by [BtbN](https://github.com/BtbN/FFmpeg-Builds): video decoding and encoding ([source code](https://ffmpeg.org/download.html#get-sources)).
- [CustomTkinter](https://github.com/TomSchimansky/CustomTkinter) (MIT): graphical interface.
- [OpenCV](https://opencv.org/) (Apache 2.0), [NumPy](https://numpy.org/) (BSD) and [Pillow](https://python-pillow.org/) (MIT-CMU).

## License

Distributed under the **GNU General Public License v3.0**. You may use, study, modify and redistribute it, as long as derived versions keep the same license and their source open. See [`LICENSE`](LICENSE).

## Author

**César Neftalí Ureña**, video editor and VFX artist · Kimera Studio · [@sIthSixx](https://github.com/sIthSixx)

Copyright © 2026 César Neftalí Ureña.
