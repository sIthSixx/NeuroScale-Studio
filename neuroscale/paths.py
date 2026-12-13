# -*- coding: utf-8 -*-
"""Rutas del programa: recursos empaquetados, modelos, FFmpeg, ajustes y registro."""
import os
import shutil
import sys

APP_NAME = "NeuroScale Studio"
APP_VERSION = "5.0"
PUBLISHER = "Kimera Studio"
REPO = "sIthSixx/NeuroScale-Studio"


def app_dir():
    """Carpeta del .exe (compilado) o del código (desarrollo)."""
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def bundle_dir():
    return getattr(sys, "_MEIPASS", app_dir())


def data_dir():
    """Ajustes y registro en %APPDATA%\\NeuroScale Studio (no en la carpeta de usuario suelta)."""
    base = os.environ.get("APPDATA") or os.path.expanduser("~")
    d = os.path.join(base, APP_NAME)
    os.makedirs(d, exist_ok=True)
    return d


def settings_path():
    return os.path.join(data_dir(), "ajustes.json")


def log_path():
    return os.path.join(data_dir(), "errores.log")


def model_path(file_name):
    for base in (app_dir(), bundle_dir()):
        p = os.path.join(base, "models", file_name)
        if os.path.isfile(p):
            return p
    return None


def find_ffmpeg(name="ffmpeg"):
    """FFmpeg incluido con el programa (carpeta «ffmpeg»); en desarrollo, el del sistema."""
    exe = name + ".exe" if os.name == "nt" else name
    for base in (app_dir(), bundle_dir()):
        for p in (os.path.join(base, "ffmpeg", exe), os.path.join(base, exe)):
            if os.path.isfile(p):
                return p
    return shutil.which(name)
