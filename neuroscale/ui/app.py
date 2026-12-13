# -*- coding: utf-8 -*-
"""Ventana principal de NeuroScale Studio."""
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
import traceback
import webbrowser
from tkinter import filedialog, messagebox
import tkinter as tk

import customtkinter as ctk
import cv2
from PIL import Image

from .. import engine, gpu, media, paths, postfx, settings, updater
from ..render import JobCancelled, RenderJob
from . import theme as T
from .timeline import TimelineCanvas, fmt_time
from .viewer import Viewer
from .widgets import ChoiceCards, Section, Steps, ToolTip, button

TARGETS = {"1080p": (1920, 1080), "2K": (2560, 1440), "4K": (3840, 2160)}
MODEL_CARDS = [
    ("general", "General", "Máxima calidad para video real, juegos y grabaciones de pantalla. Es el más lento.",
     "Máxima calidad"),
    ("general_fast", "General rápido", "Mucho más rápido que el General, con buena calidad y menos calor.",
     "Rápido"),
    ("anime", "Anime", "Líneas limpias y colores planos: anime, dibujos y gráficos 2D.", "Máxima calidad"),
    ("anime_video", "Anime video", "Anime en movimiento, con más estabilidad entre fotogramas. Muy rápido.",
     "Muy rápido"),
]
VIDEO_TYPES = ("*.mp4", "*.mkv", "*.mov", "*.avi", "*.webm", "*.m4v", "*.mts", "*.m2ts", "*.mxf", "*.wmv",
               "*.flv", "*.mpg", "*.mpeg", "*.ts")
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def write_error_log():
    try:
        with open(paths.log_path(), "a", encoding="utf-8") as f:
            f.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} (v{paths.APP_VERSION}) ===\n")
            f.write(traceback.format_exc())
        return paths.log_path()
    except Exception:
        return None


def output_size(in_w, in_h, target):
    tw, th = TARGETS[target]
    scale = min(tw / in_w, th / in_h)
    # +1e-6: 856 * (1920 / 856) da 1919,9999 y no debe quedar en 1918
    return int(in_w * scale + 1e-6) // 2 * 2, int(in_h * scale + 1e-6) // 2 * 2, scale


def unique_path(path):
    if not os.path.exists(path):
        return path
    root, ext = os.path.splitext(path)
    n = 2
    while os.path.exists(f"{root}_{n}{ext}"):
        n += 1
    return f"{root}_{n}{ext}"


def keep_awake(on):
    try:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | (0x00000001 if on else 0))
    except Exception:
        pass


def reveal(path):
    try:
        subprocess.Popen(["explorer", "/select,", os.path.normpath(path)])
    except Exception:
        pass


def beep():
    try:
        import winsound
        winsound.MessageBeep()
    except Exception:
        pass


class Clip:
    def __init__(self, info, thumb):
        self.info = info
        self.path = info.path
        self.name = os.path.basename(info.path)
        self.mark_in = 0
        self.mark_out = info.frames
        self.status = "pendiente"     # pendiente | procesando | listo | error | cancelado
        self.output = ""
        self.thumb = thumb
        self.row = None


# ============================================================================= ventana
class App(ctk.CTk):
    def __init__(self, files=()):
        T.setup()
        super().__init__(fg_color=T.BG)
        self.title(paths.APP_NAME)
        self._set_icon()
        self._fit_window()
        self.cfg = settings.load()

        self.ffmpeg = paths.find_ffmpeg()
        self.adapters = gpu.list_adapters()
        self.adapter = None
        self.monitor = gpu.GpuMonitor(None)
        self.upscaler = None
        self._select_device()

        self.clips = []
        self.clip = None
        self.job = None
        self.rendering = False
        self.busy_preview = False
        self.queue_stop = False
        self.update_info = None
        self._cap = None
        self._prev_job = None
        self._wave_token = 0
        self._locked = []
        self._playing = False
        self._play_cap = None
        self._play_job = None
        self._play_pos = self._play_f0 = 0
        self._play_t0 = 0.0
        self._last_output = None

        self._build()
        self._apply_cfg()
        self._update_count()
        self._bind_keys()
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.monitor.subscribe(lambda st: self.after(0, lambda: self._show_stats(st)))
        self.monitor.start()
        if not self.ffmpeg:
            self.after(400, lambda: messagebox.showerror(
                "Falta FFmpeg", "No se encontró ffmpeg.exe junto al programa. Vuelve a instalar NeuroScale Studio."))
        if self.cfg["check_updates"]:
            self.after(2500, self.check_updates)
        for f in files:
            self.after(300, lambda p=f: self.add_files([p]))

    # ------------------------------------------------------------------ base
    def _set_icon(self):
        ico = os.path.join(paths.bundle_dir(), "assets", "neuroscale.ico")
        if not os.path.isfile(ico):
            ico = os.path.join(paths.app_dir(), "assets", "neuroscale.ico")
        self.icon_path = ico if os.path.isfile(ico) else None
        try:
            if os.path.isfile(ico):
                self.iconbitmap(ico)
                self.after(250, lambda: self.iconbitmap(ico))  # CustomTkinter pone el suyo al arrancar
        except Exception:
            pass

    def _fit_window(self):
        try:
            scale = max(1.0, self.winfo_fpixels("1i") / 96.0)
            sw, sh = self.winfo_screenwidth() / scale, self.winfo_screenheight() / scale
        except Exception:
            sw, sh = 1366, 768
        w, h = int(min(1440, sw - 40)), int(min(900, sh - 90))
        self.geometry(f"{w}x{h}+{int(max(0, (sw - w) / 2))}+{int(max(0, (sh - h) / 2 - 20))}")
        self.minsize(int(min(1100, w)), int(min(680, h)))

    def _select_device(self):
        want = self.cfg.get("device", "auto")
        if want == "cpu" or not self.adapters:
            self.adapter = None
        else:
            match = [a for a in self.adapters if a.name == want]
            self.adapter = match[0] if match else gpu.best_adapter(self.adapters)
        self.monitor.stop()
        self.monitor = gpu.GpuMonitor(self.adapter)
        if self.adapter:
            self.upscaler = engine.Upscaler("dml", self.adapter.index, self.adapter.vram, self.set_status)
        else:
            self.upscaler = engine.Upscaler("cpu", 0, 0, self.set_status)

    def lock(self, widget):
        self._locked.append(widget)
        return widget

    # ------------------------------------------------------------- construcción
    def _build(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)
        self._build_top()
        self._build_clips()
        self._build_center()
        self._build_inspector()
        self._build_status()

    def _build_top(self):
        top = ctk.CTkFrame(self, fg_color=T.PANEL, corner_radius=0, height=42)
        top.grid(row=0, column=0, columnspan=3, sticky="ew")
        top.pack_propagate(False)
        mark = tk.Canvas(top, width=22, height=22, bg=T.PANEL, highlightthickness=0)
        mark.create_polygon(11, 1, 20, 6, 20, 16, 11, 21, 2, 16, 2, 6, fill=T.ACCENT, outline="")
        mark.create_text(11, 11, text="N", fill="#06201d", font=(T.FONT, 9, "bold"))
        mark.pack(side="left", padx=(14, 8))
        ctk.CTkLabel(top, text="NeuroScale Studio", font=T.F(14, True), text_color=T.TEXT).pack(side="left")
        ctk.CTkLabel(top, text=f"v{paths.APP_VERSION}", font=T.F(10, True), text_color=T.DIM).pack(side="left", padx=8)

        self.btn_menu = button(top, "☰", self.open_menu, "ghost", width=34, height=28, size=14)
        self.btn_menu.pack(side="right", padx=(4, 10))
        self.lbl_device = ctk.CTkLabel(top, text="", font=T.F(11), text_color=T.DIM)
        self.lbl_device.pack(side="right", padx=10)
        ToolTip(self.lbl_device, "Tarjeta que usa la IA. Puedes cambiarla en el menú ☰ > Ajustes.")
        self.btn_update = button(top, "", self.on_update_click, "primary", height=26, size=11)
        self._refresh_device_label()

    def _build_clips(self):
        left = ctk.CTkFrame(self, fg_color=T.PANEL, corner_radius=0, width=236)
        left.grid(row=1, column=0, sticky="ns", padx=(0, 1))
        left.grid_propagate(False)
        left.grid_rowconfigure(1, weight=1)
        left.grid_columnconfigure(0, weight=1)
        head = ctk.CTkFrame(left, fg_color="transparent")
        head.grid(row=0, column=0, sticky="ew", padx=12, pady=(10, 4))
        ctk.CTkLabel(head, text="CLIPS", font=T.F(10, True), text_color=T.DIM).pack(side="left")
        self.lbl_clip_count = ctk.CTkLabel(head, text="", font=T.F(10), text_color=T.FAINT)
        self.lbl_clip_count.pack(side="left", padx=6)
        self.btn_remove = self.lock(button(head, "Quitar", self.remove_clip, "subtle", width=50, height=22, size=11))
        self.btn_remove.pack(side="right")
        self.clip_list = ctk.CTkScrollableFrame(left, fg_color="transparent", corner_radius=0)
        self.clip_list.grid(row=1, column=0, sticky="nsew", padx=4)
        self.lbl_empty = ctk.CTkLabel(self.clip_list, text="Todavía no hay videos.\nAñade uno o varios para\n"
                                                           "reescalarlos en cola.", font=T.F(11),
                                      text_color=T.FAINT, justify="center")
        self.lbl_empty.pack(pady=30)
        self.btn_add = self.lock(button(left, "+  Añadir videos", self.pick_files, "secondary", height=32))
        self.btn_add.grid(row=2, column=0, sticky="ew", padx=10, pady=10)

    def _build_center(self):
        c = ctk.CTkFrame(self, fg_color=T.BG, corner_radius=0)
        c.grid(row=1, column=1, sticky="nsew")
        c.grid_columnconfigure(0, weight=1)
        c.grid_rowconfigure(1, weight=1)

        bar = ctk.CTkFrame(c, fg_color="transparent")
        bar.grid(row=0, column=0, sticky="ew", padx=10, pady=(8, 6))
        self.st_view = Steps(bar, [("Original", "original"), ("Dividido", "split"), ("IA", "ai")],
                             self.on_view_mode, size=11, height=26)
        self.st_view.pack(side="left")
        ToolTip(self.st_view, "Dividido: arrastra la línea para comparar el original estirado con la IA.")
        self.st_zoom = Steps(bar, [("Ajustar", False), ("100 %", True)], self.viewer_zoom, size=11, height=26)
        self.st_zoom.pack(side="left", padx=8)
        ToolTip(self.st_zoom, "100 %: el resultado a su resolución real. Arrastra para moverte.")
        self.btn_preview = self.lock(button(bar, "Previsualizar IA   P", self.preview_frame, "secondary",
                                            height=26, size=11))
        self.btn_preview.pack(side="right")
        ToolTip(self.btn_preview, "Procesa con IA el fotograma actual para comparar antes de renderizar.")
        self.lbl_route = ctk.CTkLabel(bar, text="", font=T.F(11, True), text_color=T.DIM)
        self.lbl_route.pack(side="right", padx=12)

        self.viewer = Viewer(c)
        self.viewer.grid(row=1, column=0, sticky="nsew", padx=10)
        self.viewer.hint = "Pulsa «Previsualizar IA» (P) para ver este fotograma con IA"

        tr = ctk.CTkFrame(c, fg_color="transparent")
        tr.grid(row=2, column=0, sticky="ew", padx=10, pady=(6, 4))
        self.lbl_time = ctk.CTkLabel(tr, text="00:00.00", font=ctk.CTkFont(family="Consolas", size=13, weight="bold"),
                                     text_color=T.PLAY, width=86, anchor="w")
        self.lbl_time.pack(side="left")
        tbtn = []
        for txt, cmd, tip in (("⏮", self.goto_in, "Ir a IN"), ("◂", lambda: self.step(-1), "Fotograma anterior (←)"),
                              ("▶", self.toggle_play, "Reproducir / pausar (Espacio)"),
                              ("▸", lambda: self.step(1), "Fotograma siguiente (→)"), ("⏭", self.goto_out, "Ir a OUT")):
            b = self.lock(button(tr, txt, cmd, "ghost", width=30, height=24, size=12))
            b.pack(side="left", padx=1)
            ToolTip(b, tip)
            tbtn.append(b)
        self.btn_play = tbtn[2]
        self.lbl_trim = ctk.CTkLabel(tr, text="", font=T.F(11), text_color=T.DIM)
        self.lbl_trim.pack(side="right")
        for txt, cmd, color, tip in (("Quitar recorte", self.reset_trim, None, "Usar el clip completo"),
                                     ("OUT", self.set_out, T.OUT, "Marcar el final (O)"),
                                     ("IN", self.set_in, T.IN, "Marcar el inicio (I)")):
            b = self.lock(button(tr, txt, cmd, "ghost", height=24, size=11, width=40 if color else None))
            if color:
                b.configure(text_color=color)
            b.pack(side="right", padx=2)
            ToolTip(b, tip)

        self.timeline = TimelineCanvas(c, on_seek=self.on_seek, on_marks=self.on_marks)
        self.timeline.grid(row=3, column=0, sticky="ew", padx=10, pady=(0, 8))

    def _build_inspector(self):
        right = ctk.CTkFrame(self, fg_color=T.PANEL, corner_radius=0, width=340)
        right.grid(row=1, column=2, sticky="ns", padx=(1, 0))
        right.grid_propagate(False)
        right.grid_rowconfigure(0, weight=1)
        right.grid_columnconfigure(0, weight=1)
        sc = ctk.CTkScrollableFrame(right, fg_color="transparent", corner_radius=0)
        sc.grid(row=0, column=0, sticky="nsew")

        s = Section(sc, "Salida")
        s.pack(fill="x")
        self.st_target = self.lock(s.row("Resolución", Steps(s.body, [(k, k) for k in TARGETS], self.on_target),
                                         "Tamaño máximo de salida. Se conserva la proporción: nada se deforma "
                                         "ni se recorta."))
        self.lbl_out = s.note("Añade un video para ver la resolución exacta.")

        s = Section(sc, "Modelo de IA")
        s.pack(fill="x")
        self.cards = self.lock(s.row(None, ChoiceCards(s.body, MODEL_CARDS, self.on_profile)))
        self.lbl_model = s.note("")

        s = Section(sc, "Calidad de imagen")
        s.pack(fill="x")
        self.st_preset = self.lock(s.row("Preajuste", Steps(s.body, [("Fiel", "fiel"), ("Balance", "balance"),
                                                                       ("Detalle", "detalle"), ("Manual", "manual")],
                                                             self.on_preset),
                                         "Fiel respeta el original. Balance es el recomendado. Detalle da más nitidez "
                                         "y textura. Manual: tú eliges cada ajuste."))
        q = lambda v: self.mark_manual()  # noqa: E731
        self.st_clean = self.lock(s.row("Limpieza", Steps(s.body, [("No", "off"), ("Suave", "suave"),
                                                                   ("Media", "media"), ("Fuerte", "fuerte")], q),
                                        "Quita bloques y ruido de compresión ANTES de la IA, para que no los agrande."))
        self.st_intensity = self.lock(s.row("Intensidad", Steps(s.body, [("70 %", 70), ("85 %", 85), ("100 %", 100)], q),
                                            "100 % es la IA pura. Menos mezcla con el original: más natural, útil con "
                                            "texto e interfaces."))
        self.st_sharp = self.lock(s.row("Nitidez", Steps(s.body, [("No", 0), ("Baja", 15), ("Media", 30), ("Alta", 50)], q),
                                        "Realce de detalle fino después de la IA. Mucho puede crear halos."))
        self.st_stab = self.lock(s.row("Antiparpadeo", Steps(s.body, [("No", "off"), ("Suave", "suave"),
                                                                       ("Medio", "media")], q),
                                       "Reduce el parpadeo entre fotogramas en las zonas quietas. No toca las que se "
                                       "mueven."))
        self.st_grain = self.lock(s.row("Grano", Steps(s.body, [("No", 0), ("Fino", 8), ("Medio", 20)], q),
                                        "Grano muy suave que disimula el aspecto liso de la IA."))

        s = Section(sc, "Exportar")
        s.pack(fill="x")
        self.fmt_labels = {v["label"]: k for k, v in media.FORMATS.items()}
        self.om_format = self.lock(s.row("Formato", ctk.CTkOptionMenu(
            s.body, values=list(self.fmt_labels), font=T.F(12), dropdown_font=T.F(12), height=28,
            fg_color=T.FIELD, button_color=T.FIELD_H, button_hover_color=T.LINE, corner_radius=6,
            command=lambda v: self.refresh_info()),
            "H.264 se abre en cualquier sitio. H.265 ocupa menos. ProRes es el mejor para seguir editando."))
        self.st_quality = self.lock(s.row("Calidad", Steps(s.body, [("Normal", "normal"), ("Alta", "alta"),
                                                                    ("Máxima", "maxima")]),
                                          "Máxima da archivos más grandes. No afecta a ProRes."))
        self.var_audio = ctk.BooleanVar(value=True)
        self.cb_audio = self.lock(s.row(None, ctk.CTkCheckBox(s.body, text="Incluir el audio original",
                                                               variable=self.var_audio, font=T.F(12),
                                                               fg_color=T.ACCENT, hover_color=T.ACCENT_H,
                                                               checkbox_width=18, checkbox_height=18)))
        dest = ctk.CTkFrame(s.body, fg_color="transparent")
        dest.grid_columnconfigure(0, weight=1)
        self.lbl_dest = ctk.CTkLabel(dest, text="", font=T.F(11), text_color=T.DIM, anchor="w")
        self.lbl_dest.grid(row=0, column=0, sticky="ew")
        self.btn_dest = self.lock(button(dest, "Cambiar", self.pick_dest, "secondary", width=70, height=24, size=11))
        self.btn_dest.grid(row=0, column=1, padx=(6, 0))
        s.row("Destino", dest)

        s = Section(sc, "Tarjeta y temperatura")
        s.pack(fill="x")
        self.st_power = self.lock(s.row("Modo", Steps(s.body, [("Eco", "eco"), ("Equilibrado", "equilibrado"),
                                                              ("Máximo", "maximo")], self.on_power),
                                        "Eco hace pausas cortas: menos calor y ruido. Máximo usa la tarjeta sin "
                                        "descanso."))
        self.st_temp = self.lock(s.row("Pausa a", Steps(s.body, [("75 °C", 75), ("80 °C", 80), ("83 °C", 83),
                                                                ("87 °C", 87)]),
                                       "Si la tarjeta llega a esta temperatura, el render se pausa y sigue solo al "
                                       "bajar 7 °C."))
        self.lbl_power = s.note("")

        foot = ctk.CTkFrame(right, fg_color=T.PANEL2, corner_radius=0)
        foot.grid(row=1, column=0, sticky="ew")
        foot.grid_columnconfigure((0, 1), weight=1)
        self.btn_test = self.lock(button(foot, "Probar 5 s", lambda: self.start_render(test=True), "secondary",
                                         height=34))
        self.btn_test.grid(row=0, column=0, sticky="ew", padx=(12, 4), pady=12)
        ToolTip(self.btn_test, "Renderiza 5 segundos desde IN para revisar el resultado antes del render completo.")
        self.btn_render = button(foot, "Reescalar", lambda: self.start_render(), "primary", height=34, size=13)
        self.btn_render.grid(row=0, column=1, sticky="ew", padx=(4, 12), pady=12)
        self.btn_all = self.lock(button(foot, "", lambda: self.start_render(all_clips=True), "secondary", height=28,
                                        size=11))

    def _build_status(self):
        st = ctk.CTkFrame(self, fg_color=T.PANEL, corner_radius=0, height=30)
        st.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(1, 0))
        st.pack_propagate(False)
        self.lbl_status = ctk.CTkLabel(st, text="Listo", font=T.F(11), text_color=T.DIM, anchor="w")
        self.lbl_status.pack(side="left", padx=12)
        self.btn_open_out = button(st, "Mostrar archivo", self.open_last_output, "ghost", height=22, size=11)
        self.lbl_gpu = ctk.CTkLabel(st, text="", font=ctk.CTkFont(family="Consolas", size=11), text_color=T.DIM)
        self.lbl_gpu.pack(side="right", padx=12)
        self.lbl_prog = ctk.CTkLabel(st, text="", font=ctk.CTkFont(family="Consolas", size=11), text_color=T.TEXT)
        self.lbl_prog.pack(side="right", padx=8)
        self.progress = ctk.CTkProgressBar(st, width=200, height=6, progress_color=T.ACCENT, fg_color=T.FIELD)
        self.progress.set(0)

    # ---------------------------------------------------------------- ajustes
    def _apply_cfg(self):
        c = self.cfg
        self.st_target.set_value(c["target"] if c["target"] in TARGETS else "4K")
        self.cards.set(c["profile"] if c["profile"] in engine.PROFILES else "general")
        self.st_preset.set_value(c["preset"])
        self.st_clean.set_value(c["clean"])
        self.st_intensity.set_value(c["intensity"])
        self.st_sharp.set_value(c["sharp"])
        self.st_stab.set_value(c["stabilize"])
        self.st_grain.set_value(c["grain"])
        fmt = c["format"] if c["format"] in media.FORMATS else "mp4_h264"
        self.om_format.set(media.FORMATS[fmt]["label"])
        self.st_quality.set_value(c["quality"])
        self.var_audio.set(c["audio"])
        self.st_power.set_value(c["power"])
        self.st_temp.set_value(c["temp_limit"])
        self.st_view.set_value("original")
        self.st_zoom.set_value(False)
        self.on_power(c["power"])
        self.on_profile(self.cards.value)

    def gather(self):
        c = dict(self.cfg)
        c.update({"target": self.st_target.value, "profile": self.cards.value, "preset": self.st_preset.value,
                  "clean": self.st_clean.value, "intensity": self.st_intensity.value, "sharp": self.st_sharp.value,
                  "stabilize": self.st_stab.value, "grain": self.st_grain.value,
                  "format": self.fmt_labels.get(self.om_format.get(), "mp4_h264"), "quality": self.st_quality.value,
                  "audio": bool(self.var_audio.get()), "power": self.st_power.value,
                  "temp_limit": self.st_temp.value})
        return c

    def on_preset(self, value):
        p = settings.PRESETS.get(value)
        if p:
            self.st_clean.set_value(p["clean"])
            self.st_intensity.set_value(p["intensity"])
            self.st_sharp.set_value(p["sharp"])
            self.st_stab.set_value(p["stabilize"])
            self.st_grain.set_value(p["grain"])

    def mark_manual(self):
        self.st_preset.set_value("manual")

    def on_power(self, value):
        info = {"eco": "Menos calor y ruido (render más lento).",
                "equilibrado": "Recomendado en portátiles: pausas muy cortas.",
                "maximo": "Sin pausas: la tarjeta trabaja al 100 %."}.get(value, "")
        if self.adapter is None:
            info += " Sin tarjeta compatible: la IA usa el procesador."
        elif not self.monitor.has_temperature:
            info += " Esta tarjeta no informa su temperatura a Windows: en sesiones largas usa Eco."
        self.lbl_power.configure(text=info)

    def on_target(self, value):
        self.refresh_info()

    def on_profile(self, value):
        self.refresh_info()

    def _refresh_device_label(self):
        if self.adapter:
            self.lbl_device.configure(text=f"●  {self.adapter.name} · {self.adapter.vram_gb:.0f} GB", text_color=T.DIM)
        else:
            self.lbl_device.configure(text="●  Procesador (sin tarjeta compatible)", text_color=T.WARN)

    def refresh_info(self):
        clip = self.clip
        self._update_all_button()
        if not clip:
            self.lbl_out.configure(text="Añade un video para ver la resolución exacta.", text_color=T.FAINT)
            self.lbl_route.configure(text="")
            self.lbl_model.configure(text="")
            return
        i = clip.info
        ow, oh, scale = output_size(i.width, i.height, self.st_target.value)
        self.viewer.set_out_size((ow, oh))
        if scale < 1.0:
            self.lbl_out.configure(text=f"Tu video ({i.width}×{i.height}) ya es más grande que {self.st_target.value}. "
                                        "Elige una resolución mayor.", text_color=T.WARN)
            self.lbl_route.configure(text=f"{i.width}×{i.height}", text_color=T.WARN)
            return
        name, net = engine.choose_model(self.cards.value, scale)
        self.lbl_out.configure(text=f"{ow}×{oh}  ·  ×{scale:.2f}  ·  {i.fps:.3g} fps", text_color=T.FAINT)
        self.lbl_route.configure(text=f"{i.width}×{i.height}  →  {ow}×{oh}", text_color=T.ACCENT)
        miss = engine.missing_model(self.cards.value, scale)
        if miss:
            self.lbl_model.configure(text=f"Falta el modelo «{miss}». Vuelve a instalar el programa.", text_color=T.WARN)
        else:
            self.lbl_model.configure(text=f"Red ×{net}" + ("  ·  ×2 nativo: 4 veces más rápido" if net == 2 else ""),
                                     text_color=T.FAINT)

    # --------------------------------------------------------------- clips
    def pick_files(self):
        files = filedialog.askopenfilenames(title="Añadir videos", filetypes=[("Video", " ".join(VIDEO_TYPES)),
                                                                             ("Todos", "*.*")])
        if files:
            self.add_files(files)

    def add_files(self, files):
        bad = []
        added = None
        for f in files:
            if any(c.path == f for c in self.clips):
                continue
            info = media.probe(f) if self.ffmpeg else None
            if info is None or info.width <= 0:
                bad.append(os.path.basename(f))
                continue
            thumb = self._read_frame_at(f, min(info.frames - 1, int(info.fps)))
            clip = Clip(info, thumb)
            self.clips.append(clip)
            self._add_row(clip)
            added = clip
        if bad:
            messagebox.showwarning("No se pudo abrir", "Estos archivos no se pudieron abrir como video:\n" +
                                   "\n".join(bad))
        if added:
            self.select_clip(added)
        self._update_count()

    def _add_row(self, clip):
        self.lbl_empty.pack_forget()
        row = ctk.CTkFrame(self.clip_list, fg_color="transparent", corner_radius=6, height=52)
        row.pack(fill="x", pady=1)
        img = None
        if clip.thumb is not None:
            h, w = clip.thumb.shape[:2]
            th = cv2.cvtColor(cv2.resize(clip.thumb, (64, max(1, int(64 * h / w))), interpolation=cv2.INTER_AREA),
                              cv2.COLOR_BGR2RGB)
            img = ctk.CTkImage(Image.fromarray(th), size=(64, th.shape[0]))
        pic = ctk.CTkLabel(row, text="", image=img, width=64, height=36, fg_color=T.VIEWER)
        pic.grid(row=0, column=0, rowspan=2, padx=(6, 8), pady=6)
        name = clip.name if len(clip.name) <= 24 else clip.name[:21] + "…"
        n = ctk.CTkLabel(row, text=name, font=T.F(11, True), text_color=T.TEXT, anchor="w")
        n.grid(row=0, column=1, sticky="sw")
        i = clip.info
        meta = ctk.CTkLabel(row, text=f"{i.width}×{i.height} · {fmt_time(i.duration, 0)}", font=T.F(10),
                            text_color=T.FAINT, anchor="w")
        meta.grid(row=1, column=1, sticky="nw")
        dot = ctk.CTkLabel(row, text="", font=T.F(10), text_color=T.FAINT, width=14)
        dot.grid(row=0, column=2, rowspan=2, padx=6)
        ToolTip(n, clip.path)
        for w in (row, pic, n, meta, dot):
            w.bind("<Button-1>", lambda e, c=clip: self.select_clip(c))
        clip.row = (row, dot)
        self._paint_row(clip)

    def _paint_row(self, clip):
        if not clip.row:
            return
        row, dot = clip.row
        row.configure(fg_color=T.FIELD if clip is self.clip else "transparent")
        sym, color = {"pendiente": ("", T.FAINT), "procesando": ("●", T.ACCENT), "listo": ("✓", T.OK),
                      "error": ("!", T.BAD), "cancelado": ("–", T.WARN)}.get(clip.status, ("", T.FAINT))
        dot.configure(text=sym, text_color=color)

    def _update_count(self):
        n = len(self.clips)
        self.lbl_clip_count.configure(text=str(n) if n else "")
        self.btn_remove.configure(state="normal" if n and not self.rendering else "disabled")
        if not n:
            self.lbl_empty.pack(pady=30)
        self._update_all_button()

    def _update_all_button(self):
        pend = [c for c in self.clips if c.status != "listo"]
        if len(self.clips) > 1 and not self.rendering:
            self.btn_all.configure(text=f"Reescalar toda la lista ({len(pend)})")
            self.btn_all.grid(row=1, column=0, columnspan=2, sticky="ew", padx=12, pady=(0, 12))
        else:
            self.btn_all.grid_forget()

    def select_clip(self, clip):
        if self.rendering and clip is not self.clip:
            return
        self.stop_play()
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        old = self.clip
        self.clip = clip
        for c in (old, clip):
            if c:
                self._paint_row(c)
        i = clip.info
        self.timeline.set_video(i.frames, i.fps, clip.path, aspect=i.aspect)
        self.timeline.set_marks(clip.mark_in, clip.mark_out)
        self._start_waveform(clip.path)
        frame = self.read_frame(clip.mark_in)
        self.timeline.set_playhead(clip.mark_in)
        self.viewer.set_frame(frame if frame is not None else clip.thumb)
        self.refresh_info()
        self.update_labels()
        self._refresh_dest()

    def remove_clip(self):
        if self.rendering or not self.clip:
            return
        clip = self.clip
        idx = self.clips.index(clip)
        self.clips.remove(clip)
        if clip.row:
            clip.row[0].destroy()
        self.clip = None
        if self.clips:
            self.select_clip(self.clips[min(idx, len(self.clips) - 1)])
        else:
            self.stop_play()
            self.viewer.clear()
            self.timeline.set_video(1, 30, "", 16 / 9)
            self.timeline.total = 0
            self.timeline.redraw()
            self.lbl_trim.configure(text="")
            self.lbl_time.configure(text="00:00.00")
            self.refresh_info()
        self._update_count()

    def pick_dest(self):
        folder = filedialog.askdirectory(title="Carpeta de destino")
        if folder:
            self.cfg["output_dir"] = folder
            self._refresh_dest()

    def _refresh_dest(self):
        d = self.cfg.get("output_dir") or ""
        if d and os.path.isdir(d):
            txt = d
        else:
            txt = "Junto al video original"
        if len(txt) > 30:
            txt = "…" + txt[-29:]
        self.lbl_dest.configure(text=txt)

    def _out_dir(self, clip):
        d = self.cfg.get("output_dir") or ""
        return d if d and os.path.isdir(d) else os.path.dirname(clip.path)

    # ------------------------------------------------------- lectura de fotogramas
    def _read_frame_at(self, path, index):
        cap = cv2.VideoCapture(path)
        try:
            if index:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = cap.read()
            return frame if ok else None
        finally:
            cap.release()

    def read_frame(self, index):
        if not self.clip:
            return None
        try:
            if self._cap is None or not self._cap.isOpened():
                self._cap = cv2.VideoCapture(self.clip.path)
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = self._cap.read()
            return frame if ok else None
        except Exception:
            return None

    def _start_waveform(self, path):
        self._wave_token += 1
        token = self._wave_token
        if not self.ffmpeg:
            self.timeline.set_audio(None)
            return

        def work():
            try:
                audio = media.extract_audio_peaks(self.ffmpeg, path, lambda: token != self._wave_token)
            except Exception:
                audio = None
            if token == self._wave_token:
                self.after(0, lambda: self.timeline.set_audio(audio))

        threading.Thread(target=work, daemon=True).start()

    # ---------------------------------------------------------------- timeline
    def update_labels(self):
        if not self.clip:
            return
        fps = self.clip.info.fps
        self.lbl_time.configure(text=fmt_time(self.timeline.playhead / fps, 2))
        a, b = self.clip.mark_in / fps, self.clip.mark_out / fps
        full = self.clip.mark_in == 0 and self.clip.mark_out >= self.clip.info.frames
        self.lbl_trim.configure(text="Clip completo · " + fmt_time(b - a, 1) if full else
                                f"IN {fmt_time(a, 1)}  ·  OUT {fmt_time(b, 1)}  ·  {fmt_time(b - a, 1)}")

    def on_seek(self, frame, dragging):
        self.update_labels()
        if self._prev_job:
            self.after_cancel(self._prev_job)
        self._prev_job = self.after(40 if dragging else 5, self._show_playhead)

    def _show_playhead(self):
        self._prev_job = None
        if self.rendering:
            return
        frame = self.read_frame(self.timeline.playhead)
        if frame is not None:
            self.viewer.set_frame(frame)

    def on_marks(self, i, o):
        if self.clip:
            self.clip.mark_in, self.clip.mark_out = int(i), int(o)
            self.update_labels()

    def set_in(self):
        if self.clip and self.timeline.playhead < self.clip.mark_out:
            self.timeline.set_marks(self.timeline.playhead, self.clip.mark_out)
            self.timeline.selected = "in"
            self.timeline.redraw_dyn()
            self.on_marks(self.timeline.mark_in, self.timeline.mark_out)

    def set_out(self):
        if self.clip and self.timeline.playhead + 1 > self.clip.mark_in:
            self.timeline.set_marks(self.clip.mark_in, self.timeline.playhead + 1)
            self.timeline.selected = "out"
            self.timeline.redraw_dyn()
            self.on_marks(self.timeline.mark_in, self.timeline.mark_out)

    def reset_trim(self):
        if self.clip:
            self.timeline.set_marks(0, self.clip.info.frames)
            self.on_marks(0, self.clip.info.frames)

    def goto_in(self):
        if self.clip:
            self.timeline.selected = "in"
            self._goto(self.clip.mark_in)

    def goto_out(self):
        if self.clip:
            self.timeline.selected = "out"
            self._goto(min(self.clip.mark_out, self.clip.info.frames - 1))

    def _goto(self, f):
        self.stop_play()
        self.timeline.set_playhead(f, follow=True)
        self.on_seek(self.timeline.playhead, False)

    def step(self, delta):
        if not self.clip or self.rendering:
            return
        self.stop_play()
        self.timeline.selected = "playhead"
        self.timeline.set_playhead(self.timeline.playhead + int(delta), follow=True)
        self.on_seek(self.timeline.playhead, False)

    # ------------------------------------------------------------- reproducción
    def toggle_play(self):
        if self._playing:
            self.stop_play()
            return
        if not self.clip or self.rendering:
            return
        start = self.timeline.playhead
        if start >= self.clip.mark_out - 1:
            start = self.clip.mark_in
        self._play_cap = cv2.VideoCapture(self.clip.path)
        self._play_cap.set(cv2.CAP_PROP_POS_FRAMES, int(start))
        self._playing = True
        self._play_pos = self._play_f0 = int(start)
        self._play_t0 = time.time()
        self.btn_play.configure(text="❚❚")
        self.st_view.set_value("original")
        self.viewer.set_mode("original")
        self._play_tick()

    def stop_play(self):
        self._playing = False
        if self._play_job:
            try:
                self.after_cancel(self._play_job)
            except Exception:
                pass
            self._play_job = None
        if self._play_cap is not None:
            self._play_cap.release()
            self._play_cap = None
        try:
            self.btn_play.configure(text="▶")
        except Exception:
            pass

    def _play_tick(self):
        if not self._playing or self._play_cap is None:
            return
        end = min(self.clip.mark_out, self.clip.info.frames) - 1
        target = int(self._play_f0 + (time.time() - self._play_t0) * self.clip.info.fps)
        if target >= end:
            self.timeline.set_playhead(end, follow=True)
            self.stop_play()
            self.on_seek(end, False)
            return
        steps = target - self._play_pos
        if steps > 0:
            if steps > 45:
                self._play_cap.set(cv2.CAP_PROP_POS_FRAMES, int(target))
            else:
                for _ in range(steps - 1):
                    self._play_cap.grab()
            ok, frame = self._play_cap.read()
            self._play_pos = target
            if ok:
                self.viewer.set_frame(frame)
            self.timeline.set_playhead(target, follow=True)
            self.update_labels()
        self._play_job = self.after(12, self._play_tick)

    # ------------------------------------------------------------------ visor
    def on_view_mode(self, mode):
        if mode != "original" and self.viewer.ai is None and self.clip and not self.rendering:
            self.preview_frame()
        self.viewer.set_mode(mode)

    def viewer_zoom(self, on):
        self.viewer.set_zoom100(on)

    def preview_frame(self):
        if self.rendering or self.busy_preview or not self.clip:
            return
        i = self.clip.info
        ow, oh, scale = output_size(i.width, i.height, self.st_target.value)
        if scale < 1.0:
            return
        self.stop_play()
        frame = self.read_frame(self.timeline.playhead)
        if frame is None:
            return
        self.busy_preview = True
        self.btn_preview.configure(state="disabled", text="Procesando…")
        cfg = self.gather()
        self.set_status("Procesando el fotograma con IA…")

        def work():
            try:
                t0 = time.time()
                self.upscaler.set_model(cfg["profile"], scale)
                src = postfx.clean_frame(cfg["clean"], frame)
                out = self.upscaler.enhance(src, ow, oh)
                post = postfx.PostProcessor(ow, oh, cfg["intensity"], cfg["sharp"], "off", cfg["grain"])
                if post.active:
                    out = post.apply(out, src)
                dt = time.time() - t0

                def done():
                    self.viewer.set_frame(frame, (ow, oh), keep_ai=True)
                    self.viewer.set_ai(out)
                    if self.st_view.value == "original":
                        self.st_view.set_value("split")
                        self.viewer.set_mode("split")
                    self.set_status(f"Vista previa lista ({dt:.1f} s)  ·  {self.upscaler.describe()}")
                self.after(0, done)
            except Exception as e:  # noqa: BLE001
                write_error_log()
                msg = str(e)
                self.after(0, lambda: [self.set_status("No se pudo procesar el fotograma"),
                                       messagebox.showerror("Vista previa", msg)])
            finally:
                self.busy_preview = False
                self.after(0, lambda: self.btn_preview.configure(
                    state="disabled" if self.rendering else "normal", text="Previsualizar IA   P"))

        threading.Thread(target=work, daemon=True).start()

    # ------------------------------------------------------------------ render
    def set_locked(self, locked):
        for w in self._locked:
            try:
                w.configure(state="disabled" if locked else "normal")
            except Exception:
                pass
        self.timeline.set_enabled(not locked)

    def set_status(self, text, color=None):
        self.after(0, lambda: self.lbl_status.configure(text=text, text_color=color or T.DIM))

    def start_render(self, test=False, all_clips=False):
        if self.rendering:
            self.queue_stop = True
            if self.job:
                self.job.cancel()
            self.set_status("Deteniendo…")
            return
        if self.busy_preview:
            return
        if not self.clip:
            self.pick_files()
            return
        if not self.ffmpeg:
            messagebox.showerror("Falta FFmpeg", "No se encontró ffmpeg.exe junto al programa.")
            return
        cfg = self.gather()
        clips = [c for c in self.clips if c.status != "listo"] if all_clips else [self.clip]
        if not clips:
            return
        for c in clips:
            ow, oh, scale = output_size(c.info.width, c.info.height, cfg["target"])
            if scale < 1.0:
                messagebox.showwarning("Resolución", f"«{c.name}» ya es más grande que {cfg['target']}. "
                                                     "Elige una resolución mayor o quítalo de la lista.")
                return
            if engine.missing_model(cfg["profile"], scale):
                messagebox.showwarning("Modelo", "Falta el modelo de IA de ese perfil. Vuelve a instalar el programa.")
                return
        if self.adapter is None and not messagebox.askyesno(
                "Sin tarjeta compatible", "La IA va a usar el procesador: puede tardar muchísimo.\n¿Continuar?"):
            return
        try:
            if shutil.disk_usage(self._out_dir(clips[0])).free < 2 * 1024 ** 3:
                messagebox.showwarning("Disco", "Hay menos de 2 GB libres en la carpeta de destino.")
                return
        except Exception:
            pass
        self.cfg = cfg
        settings.save(cfg)
        self.stop_play()
        self.rendering = True
        self.queue_stop = False
        self.set_locked(True)
        self.btn_open_out.pack_forget()
        self.btn_render.configure(text="Detener", fg_color=T.RED, hover_color=T.RED_H, text_color=T.TEXT)
        self._update_all_button()
        self.progress.pack(side="right", padx=8)
        self.progress.set(0)
        self.monitor.interval = 1.5
        self.st_view.set_value("ai")
        self.viewer.set_mode("ai")
        threading.Thread(target=self._render_queue, args=(clips, cfg, test), daemon=True).start()

    def _render_queue(self, clips, cfg, test):
        if cfg["keep_awake"]:
            keep_awake(True)
        done, failed = [], []
        t_all = time.time()
        try:
            for n, clip in enumerate(clips):
                if self.queue_stop:
                    break
                self.after(0, lambda c=clip: self.select_clip(c))
                time.sleep(0.3)
                clip.status = "procesando"
                self.after(0, lambda c=clip: self._paint_row(c))
                try:
                    res = self._render_clip(clip, cfg, test, n, len(clips))
                    clip.status, clip.output = "listo", res["output"]
                    done.append((clip, res))
                except JobCancelled:
                    clip.status = "cancelado"
                except Exception as e:  # noqa: BLE001
                    clip.status = "error"
                    log = write_error_log()
                    failed.append((clip, str(e), log))
                self.after(0, lambda c=clip: self._paint_row(c))
        finally:
            keep_awake(False)
            self.rendering = False
            self.job = None
            self.monitor.interval = 3.0
            self.after(0, lambda: self._render_finished(done, failed, time.time() - t_all))

    def _render_clip(self, clip, cfg, test, n, total):
        i = clip.info
        ow, oh, scale = output_size(i.width, i.height, cfg["target"])
        self.upscaler.set_model(cfg["profile"], scale)
        start = clip.mark_in
        end = clip.mark_out if clip.mark_out > start else i.frames
        if test:
            end = min(end, start + int(round(i.fps * 5)))
        frames = max(1, end - start)
        ext = media.FORMATS[cfg["format"]]["ext"]
        base = os.path.splitext(clip.name)[0]
        out = unique_path(os.path.join(self._out_dir(clip),
                                       f"{base}_NeuroScale_{cfg['target']}{'_PRUEBA' if test else ''}{ext}"))
        prefix = f"Clip {n + 1}/{total} · " if total > 1 else ""

        def on_progress(d, t, speed, eta, elapsed):
            p = d / t
            self.after(0, lambda: [
                self.progress.set(p),
                self.lbl_prog.configure(text=f"{d}/{t}  ·  {speed:.2f} fps  ·  quedan {fmt_time(eta, 0)}"),
                self.lbl_status.configure(text=f"{prefix}Reescalando a {cfg['target']} · {p * 100:.0f} %",
                                          text_color=T.TEXT)])

        last = [0.0]

        def on_thumb(img):
            now = time.time()
            if now - last[0] > 0.6:
                last[0] = now
                self.after(0, lambda im=img: self.viewer.set_ai(im))

        def on_status(text):
            if text:
                self.set_status(prefix + text, T.WARN)

        self.after(0, lambda: self.viewer.set_out_size((ow, oh)))
        self.job = RenderJob(self.ffmpeg, i, out, start, frames, ow, oh, self.upscaler, audio=cfg["audio"],
                             clean=cfg["clean"], intensity=cfg["intensity"], sharp=cfg["sharp"],
                             stabilize=cfg["stabilize"], grain=cfg["grain"], fmt=cfg["format"],
                             quality=cfg["quality"], power=cfg["power"], temp_limit=cfg["temp_limit"],
                             monitor=self.monitor, on_progress=on_progress, on_status=on_status, on_thumb=on_thumb)
        return self.job.run()

    def _render_finished(self, done, failed, elapsed):
        self.set_locked(False)
        self.btn_render.configure(text="Reescalar", fg_color=T.ACCENT, hover_color=T.ACCENT_H, text_color="#06201d")
        self.progress.pack_forget()
        self.lbl_prog.configure(text="")
        self._update_all_button()
        if done:
            clip, res = done[-1]
            self._last_output = res["output"]
            avg = res["frames"] / max(1e-6, res["elapsed"] - res.get("paused", 0))
            if len(done) == 1:
                msg = (f"Listo: {os.path.basename(res['output'])}  ·  {res['encoder']}  ·  "
                       f"{fmt_time(res['elapsed'], 0)}  ·  {avg:.2f} fps")
            else:
                msg = f"Listos {len(done)} clips en {fmt_time(elapsed, 0)}"
            self.lbl_status.configure(text=msg, text_color=T.OK)
            self.btn_open_out.pack(side="left", padx=4)
            if res.get("sample"):
                src, ai = res["sample"]
                self.viewer.set_frame(src, keep_ai=True)
                self.viewer.set_ai(ai)
                self.st_view.set_value("split")
                self.viewer.set_mode("split")
            if self.cfg.get("sound"):
                beep()
        elif not failed:
            self.lbl_status.configure(text="Render detenido.", text_color=T.WARN)
        if failed:
            clip, err, log = failed[0]
            self.lbl_status.configure(text=f"Error en {clip.name}", text_color=T.BAD)
            extra = f"\n\nDetalle técnico guardado en:\n{log}" if log else ""
            messagebox.showerror("Error durante el render", f"{clip.name}:\n{err}{extra}")

    def open_last_output(self):
        if self._last_output and os.path.exists(self._last_output):
            reveal(self._last_output)

    # -------------------------------------------------------------- monitor
    def _show_stats(self, st):
        parts = []
        if st.get("temp") is not None:
            t = st["temp"]
            parts.append(f"{t:.0f} °C")
        if st.get("util") is not None:
            parts.append(f"uso {st['util']:.0f} %")
        if st.get("mem_used") is not None and st.get("mem_total"):
            parts.append(f"{st['mem_used'] / 1024:.1f}/{st['mem_total'] / 1024:.1f} GB")
        if st.get("power") is not None:
            parts.append(f"{st['power']:.0f} W")
        color = T.DIM
        if st.get("temp") is not None:
            lim = self.st_temp.value or 83
            color = T.BAD if st["temp"] >= lim else (T.WARN if st["temp"] >= lim - 8 else T.DIM)
        self.lbl_gpu.configure(text="  ·  ".join(parts), text_color=color)

    # ---------------------------------------------------------------- menú
    def open_menu(self):
        m = tk.Menu(self, tearoff=0, bg=T.PANEL2, fg=T.TEXT, activebackground=T.ACCENT_DARK,
                    activeforeground=T.TEXT, bd=0, font=(T.FONT, 10))
        m.add_command(label="Ajustes…", command=self.open_settings)
        m.add_command(label="Buscar actualizaciones", command=lambda: self.check_updates(manual=True))
        m.add_separator()
        m.add_command(label="Copiar informe del sistema", command=self.copy_report)
        m.add_command(label="Abrir carpeta de registros", command=lambda: os.startfile(paths.data_dir()))
        m.add_separator()
        m.add_command(label="Acerca de NeuroScale Studio", command=self.show_about)
        x = self.btn_menu.winfo_rootx()
        y = self.btn_menu.winfo_rooty() + self.btn_menu.winfo_height()
        m.tk_popup(x - 180, y)

    def open_settings(self):
        if self.rendering:
            messagebox.showinfo("Ajustes", "Espera a que termine el render para cambiar los ajustes.")
            return
        from .dialogs import SettingsDialog
        SettingsDialog(self)

    def apply_device(self):
        self._select_device()
        self.monitor.subscribe(lambda st: self.after(0, lambda: self._show_stats(st)))
        self.monitor.start()
        self.lbl_gpu.configure(text="")
        self._refresh_device_label()
        self.on_power(self.st_power.value)

    def show_about(self):
        from .dialogs import AboutDialog
        AboutDialog(self)

    def copy_report(self):
        def work():
            try:
                text = system_report(self)
            except Exception as e:  # noqa: BLE001
                text = f"No se pudo generar el informe: {e}"
            self.after(0, lambda: [self.clipboard_clear(), self.clipboard_append(text),
                                   self.set_status("Informe del sistema copiado al portapapeles.", T.OK)])
        self.set_status("Generando el informe del sistema…")
        threading.Thread(target=work, daemon=True).start()

    # ------------------------------------------------------------ actualizar
    def check_updates(self, manual=False):
        def work():
            try:
                info = updater.check()
            except Exception as e:  # noqa: BLE001
                if manual:
                    msg = str(e)
                    self.after(0, lambda: messagebox.showinfo("Actualizaciones",
                                                              f"No se pudo comprobar ahora.\n{msg}"))
                return
            if info is None:
                if manual:
                    self.after(0, lambda: messagebox.showinfo("Actualizaciones", "Ya tienes la última versión."))
                return
            self.update_info = info
            self.after(0, lambda: [self.btn_update.configure(text=f"⬇  Actualizar a v{info['version']}"),
                                   self.btn_update.pack(side="right", padx=6)])
        threading.Thread(target=work, daemon=True).start()

    def on_update_click(self):
        info = self.update_info
        if not info:
            return
        if not updater.install_dir() or not info.get("installer"):
            webbrowser.open(info["page"])
            return
        if self.rendering:
            messagebox.showinfo("Actualizar", "Termina o detén el render antes de actualizar.")
            return
        self.btn_update.configure(state="disabled")

        def progress(got, total):
            pct = f"{got * 100 // total} %" if total else f"{got >> 20} MB"
            self.after(0, lambda: self.btn_update.configure(text=f"Descargando {pct}"))

        def work():
            try:
                path = updater.download(info["installer"], progress)
                self.after(0, lambda: self.btn_update.configure(text="Instalando…"))
                updater.launch_installer(path)
                self.after(800, self.on_close)
            except Exception as e:  # noqa: BLE001
                msg = str(e)
                self.after(0, lambda: [self.btn_update.configure(state="normal",
                                                                 text=f"⬇  Actualizar a v{info['version']}"),
                                       messagebox.showerror("Actualizar", f"No se pudo actualizar:\n{msg}")])
        threading.Thread(target=work, daemon=True).start()

    # --------------------------------------------------------------- teclado
    def _bind_keys(self):
        def guard(fn):
            def handler(e=None):
                if not self.clip or self.rendering or isinstance(self.focus_get(), (tk.Entry, ctk.CTkEntry)):
                    return None
                fn()
                return "break"
            return handler

        def nudge(d):
            self.stop_play()
            self.timeline.nudge(d)
            self.update_labels()

        fps = lambda: int(round(self.clip.info.fps)) if self.clip else 30  # noqa: E731
        binds = {"<space>": self.toggle_play, "<Left>": lambda: nudge(-1), "<Right>": lambda: nudge(1),
                 "<Shift-Left>": lambda: nudge(-10), "<Shift-Right>": lambda: nudge(10),
                 "<Control-Left>": lambda: nudge(-fps()), "<Control-Right>": lambda: nudge(fps()),
                 "<Home>": lambda: self._goto(0), "<End>": lambda: self._goto(self.clip.info.frames - 1),
                 "<KeyPress-i>": self.set_in, "<KeyPress-I>": self.set_in,
                 "<KeyPress-o>": self.set_out, "<KeyPress-O>": self.set_out,
                 "<KeyPress-p>": self.preview_frame, "<KeyPress-P>": self.preview_frame}
        for seq, fn in binds.items():
            self.bind(seq, guard(fn))
        self.bind("<Control-o>", lambda e: self.pick_files())

    # ----------------------------------------------------------------- cerrar
    def on_close(self):
        if self.rendering:
            if not messagebox.askyesno("Salir", "Hay un render en curso. ¿Detenerlo y salir?"):
                return
            self.queue_stop = True
            if self.job:
                self.job.cancel()
        self.stop_play()
        try:
            settings.save(self.gather())
        except Exception:
            pass
        self.monitor.stop()
        if self._cap is not None:
            self._cap.release()
        self.destroy()


def system_report(app):
    import onnxruntime as ort
    L = [f"{paths.APP_NAME} v{paths.APP_VERSION}", time.strftime("Fecha: %Y-%m-%d %H:%M:%S"),
         f"Sistema: {platform.platform()}",
         f"Python {sys.version.split()[0]}  ·  compilado: {bool(getattr(sys, 'frozen', False))}",
         f"ONNX Runtime {ort.__version__}  ·  {', '.join(ort.get_available_providers())}"]
    for a in app.adapters:
        L.append(f"Tarjeta {a.index}: {a.name}  ·  {a.vendor}  ·  {a.vram_gb:.1f} GB")
    if not app.adapters:
        L.append("Tarjeta: ninguna compatible con DirectX 12 (se usa el procesador)")
    L.append(f"En uso: {app.adapter.name if app.adapter else 'procesador'}  ·  {app.upscaler.describe()}")
    st = app.monitor.query()
    if st:
        L.append("Estado: " + ", ".join(f"{k}={v}" for k, v in st.items() if k != "ts"))
    L.append(f"FFmpeg: {app.ffmpeg or 'no encontrado'}")
    if app.ffmpeg:
        try:
            r = subprocess.run([app.ffmpeg, "-version"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                               stdin=subprocess.DEVNULL, creationflags=CREATE_NO_WINDOW, timeout=10, text=True)
            L.append("  " + (r.stdout.splitlines() or [""])[0])
        except Exception:
            pass
        av = media.available_encoders(app.ffmpeg)
        L.append("  Codificadores: " + ", ".join(f"{media.ENCODER_LABELS[k]} {'sí' if v else 'no'}"
                                                  for k, v in av.items()))
    for prof, models in engine.PROFILES.items():
        for net, name in models.items():
            ok = paths.model_path(name + "_fp16.onnx") and paths.model_path(name + "_fp32.onnx")
            L.append(f"Modelo {name}: {'presente' if ok else 'falta'}")
    return "\n".join(L)
