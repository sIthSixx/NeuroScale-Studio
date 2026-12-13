# -*- coding: utf-8 -*-
"""Colores y tipografía de NeuroScale Studio (oscuro, sobrio, como un programa de edición)."""
import customtkinter as ctk

BG = "#111316"          # fondo de la ventana
PANEL = "#181b20"       # paneles laterales
PANEL2 = "#1f2329"      # cabeceras y tarjetas
LINE = "#2a2f37"        # bordes finos
FIELD = "#262b33"       # controles
FIELD_H = "#303640"
TEXT = "#e8ecf1"
DIM = "#8d97a5"
FAINT = "#5d6673"
ACCENT = "#14b8a6"      # verde azulado de la marca
ACCENT_H = "#0f9d8f"
ACCENT_DARK = "#0d3d39"
OK = "#22c55e"
WARN = "#f59e0b"
BAD = "#ef4444"
RED = "#b4382c"
RED_H = "#8f2c23"
VIEWER = "#0a0b0d"
TL_BG = "#121418"
TL_TRACK = "#191d23"
WAVE = "#2dd4bf"
WAVE_DIM = "#1f4a4c"
IN = "#22c55e"
OUT = "#f97316"
PLAY = "#facc15"
RANGE_OUT = "#22272f"
RANGE_IN = "#0f766e"
FONT = "Segoe UI"


def F(size=12, bold=False):
    return ctk.CTkFont(family=FONT, size=size, weight="bold" if bold else "normal")


def setup():
    ctk.set_appearance_mode("Dark")
    ctk.set_default_color_theme("blue")
