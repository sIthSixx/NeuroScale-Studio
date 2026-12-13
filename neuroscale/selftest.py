# -*- coding: utf-8 -*-
"""Prueba automática del programa compilado (sin ventana).

NeuroScale Studio.exe --selftest [carpeta]
  1. Comprueba que FFmpeg, ffprobe y los 5 modelos de IA van dentro.
  2. Pasa un fotograma pequeño por cada modelo en el procesador (así funciona en
     cualquier PC, también en GitHub, que no tiene tarjeta gráfica).
  3. Crea un video de prueba de 2 s con sonido y lo reescala de principio a fin.
Escribe el resultado en selftest.log (en la carpeta dada o en la de datos) y
sale con código 0 si todo fue bien.
"""
import os
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np

from . import engine, media, paths
from .render import RenderJob

NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def run(folder=None):
    folder = folder or paths.data_dir()
    os.makedirs(folder, exist_ok=True)
    log_file = os.path.join(folder, "selftest.log")
    lines = []

    def log(msg):
        lines.append(msg)
        with open(log_file, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    ok = False
    try:
        log(f"{paths.APP_NAME} {paths.APP_VERSION} - prueba automática")
        ff, fp = paths.find_ffmpeg("ffmpeg"), paths.find_ffmpeg("ffprobe")
        if not ff or not fp:
            raise RuntimeError("Falta FFmpeg o ffprobe")
        log(f"FFmpeg: {ff}")

        import onnxruntime as ort
        log(f"ONNX Runtime {ort.__version__}: {', '.join(ort.get_available_providers())}")

        rng = np.random.default_rng(1)
        frame = rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)
        for profile, scales in engine.PROFILES.items():
            for scale in scales:
                up = engine.Upscaler(device="cpu")
                up.set_model(profile, scale, side=64)
                t = time.time()
                out = up.enhance(frame, 64 * scale, 48 * scale)
                if out.shape != (48 * scale, 64 * scale, 3) or not out.any():
                    raise RuntimeError(f"{up.name}: resultado incorrecto {out.shape}")
                log(f"Modelo {up.name} x{scale}: OK ({time.time() - t:.1f} s)")
                up.release()

        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "prueba.mp4")
            subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y",
                            "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=2",
                            "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", src],
                           check=True, capture_output=True, creationflags=NO_WINDOW, timeout=60)
            info = media.probe(src)
            log(f"Video de prueba: {info.width}x{info.height}, {info.frames} fotogramas, audio={info.has_audio}")
            up = engine.Upscaler(device="cpu")
            up.set_model("anime_video", 4, side=192)
            dst = os.path.join(tmp, "salida.mp4")
            job = RenderJob(ff, info, dst, 0, info.frames, 1280, 720, up,
                            audio=True, clean="suave", sharp=15, stabilize="suave",
                            fmt="mp4_h264", quality="alta", power="maximo")
            res = job.run()
            up.release()
            out = media.probe(dst)
            log(f"Render: {res['frames']} fotogramas en {res['elapsed']:.1f} s con {res['encoder']}; "
                f"salida {out.width}x{out.height}, {out.frames} fotogramas, audio={out.has_audio}")
            if (out.width, out.height) != (1280, 720) or not out.has_audio or out.frames < info.frames - 1:
                raise RuntimeError("El video reescalado no es correcto")
        ok = True
        log("SELFTEST OK")
    except Exception:
        log("SELFTEST FALLO\n" + traceback.format_exc())
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(run(sys.argv[1] if len(sys.argv) > 1 else None))
