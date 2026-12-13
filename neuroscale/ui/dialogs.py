# -*- coding: utf-8 -*-
"""Ventanas de Ajustes y Acerca de."""
import os

import customtkinter as ctk

from .. import paths, settings
from . import theme as T
from .widgets import button

CREDITS = [
    ("Real-ESRGAN y BasicSR", "Xintao Wang et al. · BSD-3-Clause", "Modelos y arquitectura de reescalado"),
    ("ONNX Runtime + DirectML", "Microsoft · MIT", "Ejecución de la IA en cualquier tarjeta"),
    ("FFmpeg", "GPL v3 (compilación BtbN)", "Lectura y codificación de video y audio"),
    ("CustomTkinter", "Tom Schimansky · MIT", "Interfaz"),
    ("OpenCV", "Apache 2.0", "Tratamiento de imagen"),
    ("NumPy", "BSD-3-Clause", "Cálculo"),
    ("Pillow", "MIT-CMU (HPND)", "Imágenes en la interfaz"),
]


class _Dialog(ctk.CTkToplevel):
    def __init__(self, parent, title, size):
        super().__init__(parent, fg_color=T.PANEL)
        self.title(title)
        self.geometry(size)
        self.resizable(False, False)
        self.transient(parent)
        self.after(120, self._focus)
        ico = getattr(parent, "icon_path", None)
        if ico:
            self.after(260, lambda: self.iconbitmap(ico))  # CustomTkinter pone el suyo a los 200 ms

    def _focus(self):
        try:
            self.lift()
            self.focus_force()
            self.grab_set()
        except Exception:
            pass


class SettingsDialog(_Dialog):
    def __init__(self, app):
        super().__init__(app, "Ajustes", "500x430")
        self.app = app
        cfg = app.cfg
        pad = {"padx": 20}
        ctk.CTkLabel(self, text="Ajustes", font=T.F(16, True), text_color=T.TEXT).pack(anchor="w", pady=(16, 10), **pad)

        ctk.CTkLabel(self, text="TARJETA PARA LA IA", font=T.F(10, True), text_color=T.DIM).pack(anchor="w", **pad)
        self.devices = {"Automática (la de más memoria)": "auto"}
        for a in app.adapters:
            self.devices[f"{a.name} · {a.vram_gb:.0f} GB"] = a.name
        self.devices["Procesador (muy lento)"] = "cpu"
        cur = next((k for k, v in self.devices.items() if v == cfg.get("device", "auto")), list(self.devices)[0])
        self.om_dev = ctk.CTkOptionMenu(self, values=list(self.devices), font=T.F(12), dropdown_font=T.F(12),
                                        fg_color=T.FIELD, button_color=T.FIELD_H, button_hover_color=T.LINE,
                                        corner_radius=6, width=440)
        self.om_dev.set(cur)
        self.om_dev.pack(anchor="w", pady=(4, 2), **pad)
        ctk.CTkLabel(self, text="Funciona con NVIDIA, AMD e Intel (DirectX 12). Si tienes dos tarjetas, elige la "
                                "dedicada.", font=T.F(11), text_color=T.FAINT, wraplength=440, justify="left"
                     ).pack(anchor="w", pady=(0, 12), **pad)

        ctk.CTkLabel(self, text="COMPORTAMIENTO", font=T.F(10, True), text_color=T.DIM).pack(anchor="w", **pad)
        self.vars = {}
        for key, text in (("keep_awake", "Evitar que Windows suspenda el equipo mientras renderiza"),
                          ("sound", "Avisar con un sonido al terminar"),
                          ("check_updates", "Buscar actualizaciones al abrir el programa")):
            v = ctk.BooleanVar(value=bool(cfg.get(key, True)))
            self.vars[key] = v
            ctk.CTkCheckBox(self, text=text, variable=v, font=T.F(12), fg_color=T.ACCENT, hover_color=T.ACCENT_H,
                            checkbox_width=18, checkbox_height=18).pack(anchor="w", pady=4, **pad)

        ctk.CTkLabel(self, text="DATOS", font=T.F(10, True), text_color=T.DIM).pack(anchor="w", pady=(12, 0), **pad)
        row = ctk.CTkFrame(self, fg_color="transparent")
        row.pack(anchor="w", pady=6, **pad)
        button(row, "Abrir carpeta de ajustes y registros", lambda: os.startfile(paths.data_dir()), "secondary",
               height=28, size=11).pack(side="left")
        button(row, "Restablecer ajustes", self.reset, "secondary", height=28, size=11).pack(side="left", padx=8)

        foot = ctk.CTkFrame(self, fg_color="transparent")
        foot.pack(side="bottom", fill="x", pady=16, **pad)
        button(foot, "Guardar", self.save, "primary", width=110, height=32).pack(side="right")
        button(foot, "Cancelar", self.destroy, "secondary", width=100, height=32).pack(side="right", padx=8)

    def reset(self):
        keep = {"output_dir": "", "device": "auto"}
        self.app.cfg = dict(settings.DEFAULTS, **keep)
        self.app._apply_cfg()
        settings.save(self.app.cfg)
        self.destroy()
        self.app.apply_device()

    def save(self):
        cfg = self.app.cfg
        for k, v in self.vars.items():
            cfg[k] = bool(v.get())
        new_dev = self.devices.get(self.om_dev.get(), "auto")
        changed = new_dev != cfg.get("device", "auto")
        cfg["device"] = new_dev
        settings.save(cfg)
        self.destroy()
        if changed:
            self.app.apply_device()


class AboutDialog(_Dialog):
    def __init__(self, app):
        super().__init__(app, "Acerca de NeuroScale Studio", "520x520")
        ctk.CTkLabel(self, text="NeuroScale Studio", font=T.F(20, True), text_color=T.TEXT).pack(pady=(22, 0))
        ctk.CTkLabel(self, text=f"Versión {paths.APP_VERSION}  ·  {paths.PUBLISHER}", font=T.F(12),
                     text_color=T.ACCENT).pack()
        ctk.CTkLabel(self, text="Reescalado de video con IA para editores.\nCreado por César Neftalí Ureña.\n"
                                "Software libre bajo la licencia GPL v3.", font=T.F(12), text_color=T.DIM,
                     justify="center").pack(pady=(10, 14))
        box = ctk.CTkScrollableFrame(self, fg_color=T.PANEL2, corner_radius=8, height=250)
        box.pack(fill="x", padx=20)
        ctk.CTkLabel(box, text="CRÉDITOS Y LICENCIAS", font=T.F(10, True), text_color=T.DIM).pack(anchor="w", pady=(4, 6))
        for name, lic, what in CREDITS:
            ctk.CTkLabel(box, text=name, font=T.F(12, True), text_color=T.TEXT, anchor="w").pack(fill="x")
            ctk.CTkLabel(box, text=f"{what}  ·  {lic}", font=T.F(11), text_color=T.FAINT, anchor="w").pack(
                fill="x", pady=(0, 6))
        ctk.CTkLabel(box, text="NVIDIA, AMD e Intel son marcas de sus dueños. Este proyecto no está afiliado a "
                               "ninguno de ellos.", font=T.F(10), text_color=T.FAINT, wraplength=440,
                     justify="left").pack(anchor="w", pady=(6, 4))
        row = ctk.CTkFrame(self, fg_color="transparent")
        row.pack(pady=14)
        import webbrowser
        button(row, "Página del proyecto", lambda: webbrowser.open(f"https://github.com/{paths.REPO}"),
               "secondary", height=30).pack(side="left", padx=4)
        button(row, "Cerrar", self.destroy, "primary", width=100, height=30).pack(side="left", padx=4)
