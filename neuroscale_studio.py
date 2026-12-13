# -*- coding: utf-8 -*-
"""NeuroScale Studio: reescalado de video con IA para editores.

Punto de arranque. El código está en el paquete «neuroscale»:
  engine.py   motor de IA (ONNX Runtime: DirectML en cualquier tarjeta, o procesador)
  render.py   render en hilos (FFmpeg -> IA -> retoques -> FFmpeg)
  media.py    FFmpeg: información, codificadores y audio
  gpu.py      tarjetas gráficas y monitor de temperatura
  ui/         interfaz
"""
import os
import sys

# PyInstaller --windowed: stdout/stderr son None
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")


def main():
    import multiprocessing
    multiprocessing.freeze_support()
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("KimeraStudio.NeuroScaleStudio")
    except Exception:
        pass
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        from neuroscale import selftest
        sys.exit(selftest.run(sys.argv[2] if len(sys.argv) > 2 else None))
    from neuroscale.ui.app import App
    files = [a for a in sys.argv[1:] if os.path.isfile(a)]
    App(files).mainloop()


if __name__ == "__main__":
    main()
