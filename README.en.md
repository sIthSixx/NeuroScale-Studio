<div align="center">

# NeuroScale Studio

**AI video upscaling on your NVIDIA GPU: take your clips to 1080p, 2K or 4K from a desktop app.**

![License: GPL v3](https://img.shields.io/badge/license-GPLv3-blue.svg)
![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)
![Windows](https://img.shields.io/badge/platform-Windows-0078D6?logo=windows&logoColor=white)
![NVIDIA CUDA](https://img.shields.io/badge/GPU-NVIDIA%20CUDA-76B900?logo=nvidia&logoColor=white)
![Real-ESRGAN](https://img.shields.io/badge/engine-Real--ESRGAN-14b8a6)

[Español](README.md) · **English**

</div>

---

NeuroScale Studio is a desktop app for **video editors** who need to rescue low-resolution footage. It runs the **Real-ESRGAN** models on the GPU (PyTorch + CUDA) to rebuild detail frame by frame, and encodes the result with **FFmpeg NVENC**, keeping the audio and correct colour.
Created by **César Neftalí Ureña** — © 2026, free software under GPL v3. Label: Kimera Studio.

> It started as *RTX AI Video Enhancer Pro*; some windows in the app still show that name. The interface is in Spanish.

## Features

**AI upscaling**
- Target output: **1080p, 2K or 4K**, keeping the original aspect ratio.
- Four model profiles:
  | Profile (in the app) | Best for |
  |---|---|
  | General / Real | Real footage, games and screen recordings. Highest quality. |
  | General rápido (fast) | Much faster, good quality with less GPU load. |
  | Anime / 2D Graphics | Clean lines and flat colours. Highest quality. |
  | Anime video (rápido) | Moving anime, better frame-to-frame consistency. |
- Presets **Fiel / Balance / Detalle** (Faithful / Balanced / Detail).

**Image quality chain**
- Pre-denoise, AI strength, sharpening, flicker stabiliser and grain/texture.

**Professional encoding**
- Decodes and encodes with FFmpeg: **NVENC H.264 / HEVC** (with software fallback).
- Correct **BT.709** colour and audio muxed in a single pass.

**GPU safety**
- Automatic tile size based on free VRAM.
- Automatic recovery when video memory runs out.
- Temperature limit and live GPU monitor (via `nvidia-smi`).
- Power modes and an option to keep Windows awake during long renders.

**Editing timeline**
- Audio waveform, thumbnail strip, zoom.
- **IN / OUT** markers to process only part of a clip.
- 5-second **test mode** to check settings before the full render.

## Requirements

| | Minimum |
|---|---|
| OS | Windows 10 / 11, 64-bit |
| GPU | NVIDIA with CUDA (GTX 10 series or newer; RTX with 6 GB+ VRAM recommended) |
| Drivers | Recent NVIDIA drivers (CUDA 11.8 compatible) |
| Disk | ~6 GB for the app, plus room for output videos |

## Download and use (compiled build)

1. Go to [**Releases**](../../releases) and download `NeuroScale_Studio_v4.5.7z` (~1.7 GB; ~5 GB unpacked because of the CUDA libraries).
2. Extract it with [7-Zip](https://www.7-zip.org/).
3. Open the extracted folder and run the `.exe` (`NeuroScale_Studio.exe`; in v4.5 it is called `RTX_AI_Video_Enhancer.exe`).

> Always move or share the **whole folder**: the `.exe` needs the `_internal` subfolder (libraries, models and FFmpeg).

## Run from source

```powershell
git clone https://github.com/sIthSixx/NeuroScale-Studio.git
cd NeuroScale-Studio
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
.\tools\install_deps.ps1
python neuroscale_studio.py
```

`install_deps.ps1` installs PyTorch with CUDA and patches `basicsr` (its installer does not work as-is on Python 3.13).

- **FFmpeg:** put `ffmpeg.exe` next to `neuroscale_studio.py` or have it on your `PATH`.
- **Models:** in development mode they download automatically the first time from the official Real-ESRGAN releases.

## Build the executable

1. Create the `weights` folder and download the models:
   ```powershell
   mkdir weights
   curl.exe -L --ssl-no-revoke -o "weights\RealESRGAN_x4plus.pth" "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
   curl.exe -L --ssl-no-revoke -o "weights\RealESRGAN_x4plus_anime_6B.pth" "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth"
   ```
   Expected sizes: 67,040,989 and 17,938,799 bytes. A file of only a few bytes means the download failed.
2. Copy `ffmpeg.exe` into the repository folder.
3. With the virtual environment active: `.\tools\install_deps.ps1 -Build` (adds PyInstaller), then `.\build.ps1`.

The result is in `dist\NeuroScale_Studio\`.

### Automatic build on GitHub

Pushing a version tag makes GitHub Actions build the app on Windows and publish `NeuroScale_Studio_vX.Y.7z` to Releases (it downloads PyTorch, the models and FFmpeg itself):

```powershell
git tag v4.6
git push origin v4.6
```

**Actions → Compilar y publicar → Run workflow** runs a test build without publishing anything. The technical build notes (problems found and how they were fixed, in Spanish) are in [`docs/`](docs/).

## Troubleshooting

| Symptom | What to check |
|---|---|
| Error during render | The full details are saved to `%USERPROFILE%\rtx_enhancer_error.log`. |
| "Falta el modelo … en la carpeta weights" (missing model) | Copy the `.pth` to `weights\` next to the `.exe` or inside `_internal\weights`. |
| Output has no audio | Make sure `ffmpeg.exe` is available and the source has an audio track. |
| The `.exe` closes on launch | Build once without `--windowed` to see the error in a console. |
| GPU monitor unavailable | `nvidia-smi` was not found; reinstall the NVIDIA drivers. |

## Version history

| Version | Highlights |
|---|---|
| 0.1 Alpha | First prototype: Real-ESRGAN + CustomTkinter interface. |
| 3.5 Stable | Stable compiled build: PyInstaller fixes, bundled models, before/after comparison, IN/OUT trimming. |
| 4.0 Studio Suite | Full redesign: target output (1080p/2K/4K), FFmpeg NVENC, quality chain, GPU safety, waveform timeline. |
| 4.5 | Final build published in Releases. |

Each source version has its own tag (`v0.1-alfa`, `v3.5`, `v4.0-demo`, `v4.0`): on GitHub, open the branch selector, pick the **Tags** tab and you will see the code exactly as it was in that version. The ready-to-use build is in [Releases](../../releases).

## Contributing

Issues and pull requests are welcome, in English or Spanish. Please describe your GPU, driver version and the steps to reproduce any bug, and attach `rtx_enhancer_error.log` if there is one.

## Credits

- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) and [BasicSR](https://github.com/XPixelGroup/BasicSR) by Xintao Wang et al. (BSD-3-Clause): upscaling engine and models.
- [PyTorch](https://pytorch.org/): GPU inference.
- [FFmpeg](https://ffmpeg.org/): video decoding and encoding ([source code](https://ffmpeg.org/download.html#get-sources)).
- [CustomTkinter](https://github.com/TomSchimansky/CustomTkinter): user interface.
- [OpenCV](https://opencv.org/) and [NumPy](https://numpy.org/).

NVIDIA, RTX and CUDA are trademarks of NVIDIA Corporation. This project is not affiliated with NVIDIA.

## License

Released under the **GNU General Public License v3.0**. You may use, study, modify and redistribute it, as long as derivative works keep the same license and their source code open. See [`LICENSE`](LICENSE).

## Author

**César Neftalí Ureña**, video editor and VFX artist · Kimera Studio · [@sIthSixx](https://github.com/sIthSixx)

Copyright © 2026 César Neftalí Ureña.
