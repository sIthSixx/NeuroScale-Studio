# -*- coding: utf-8 -*-
"""Ajustes del usuario (se guardan en %APPDATA%\\NeuroScale Studio\\ajustes.json)."""
import json
import os

from .paths import settings_path

PRESETS = {
    "fiel":    {"clean": "suave", "intensity": 85, "sharp": 0, "stabilize": "suave", "grain": 0},
    "balance": {"clean": "suave", "intensity": 100, "sharp": 15, "stabilize": "suave", "grain": 0},
    "detalle": {"clean": "off", "intensity": 100, "sharp": 30, "stabilize": "off", "grain": 8},
}

DEFAULTS = {
    "target": "4K", "profile": "general", "audio": True,
    "preset": "balance", "clean": "suave", "intensity": 100, "sharp": 15, "stabilize": "suave", "grain": 0,
    "power": "equilibrado", "temp_limit": 83,
    "format": "mp4_h264", "quality": "alta", "output_dir": "",
    "device": "auto",            # "auto", "cpu" o el nombre de la tarjeta
    "keep_awake": True, "sound": True, "check_updates": True,
    "skipped_version": "",
}


def load():
    cfg = dict(DEFAULTS)
    try:
        with open(settings_path(), "r", encoding="utf-8") as f:
            data = json.load(f)
        for k, v in DEFAULTS.items():
            if k in data and type(data[k]) is type(v):
                cfg[k] = data[k]
    except Exception:
        _import_old(cfg)
    return cfg


def save(cfg):
    try:
        tmp = settings_path() + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
        os.replace(tmp, settings_path())
    except Exception:
        pass


def _import_old(cfg):
    """Trae los ajustes de la v4.x (rtx_enhancer_settings.json) la primera vez."""
    old = os.path.join(os.path.expanduser("~"), "rtx_enhancer_settings.json")
    try:
        with open(old, "r", encoding="utf-8") as f:
            d = json.load(f)
    except Exception:
        return
    prof = {"General / Real": "general", "General rápido": "general_fast", "Anime / 2D Graphics": "anime",
            "Anime video (rápido)": "anime_video"}
    low = {"Off": "off", "Suave": "suave", "Medio": "media"}
    if d.get("target") in ("1080p", "2K", "4K"):
        cfg["target"] = d["target"]
    cfg["profile"] = prof.get(d.get("profile"), cfg["profile"])
    cfg["clean"] = low.get(d.get("denoise"), cfg["clean"])
    cfg["stabilize"] = low.get(d.get("stabilize"), cfg["stabilize"])
    for k in ("intensity", "sharp", "grain", "temp_limit"):
        if isinstance(d.get(k), int):
            cfg[k] = d[k]
    cfg["power"] = {"Eco": "eco", "Equilibrado": "equilibrado", "Máximo": "maximo"}.get(d.get("power"), cfg["power"])
    cfg["quality"] = {"Equilibrada": "normal", "Alta": "alta", "Máxima": "maxima"}.get(d.get("quality"), cfg["quality"])
    if str(d.get("encoder", "")).startswith("NVENC HEVC"):
        cfg["format"] = "mp4_hevc"
    if isinstance(d.get("audio"), bool):
        cfg["audio"] = d["audio"]
    cfg["preset"] = {"Fiel": "fiel", "Balance": "balance", "Detalle": "detalle"}.get(d.get("preset"), "manual")
