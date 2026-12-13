# -*- coding: utf-8 -*-
"""Piezas pequeñas de la interfaz: botones, selectores por pasos, secciones y ayudas."""
import base64
import tkinter as tk

import customtkinter as ctk
import cv2

from . import theme as T


def png_b64(img):
    ok, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    return base64.b64encode(buf.tobytes()).decode("ascii")


def photo(img_bgr):
    return tk.PhotoImage(data=png_b64(img_bgr))


def button(parent, text, command, kind="secondary", width=None, height=30, size=12):
    colors = {"primary": (T.ACCENT, T.ACCENT_H, "#06201d"), "secondary": (T.FIELD, T.FIELD_H, T.TEXT),
              "danger": (T.RED, T.RED_H, T.TEXT), "ghost": ("transparent", T.FIELD, T.TEXT),
              "subtle": ("transparent", T.FIELD, T.DIM)}[kind]
    kw = {"width": width} if width else {}
    return ctk.CTkButton(parent, text=text, command=command, fg_color=colors[0], hover_color=colors[1],
                         text_color=colors[2], text_color_disabled=T.FAINT, font=T.F(size, kind == "primary"),
                         height=height, corner_radius=6, border_width=0, **kw)


class Steps(ctk.CTkSegmentedButton):
    """Selector por pasos con etiquetas visibles y valores internos (en lugar de un slider)."""

    def __init__(self, parent, options, command=None, size=11, height=28):
        self._labels = [lbl for lbl, _ in options]
        self._values = [val for _, val in options]
        self._cmd = command
        super().__init__(parent, values=self._labels, command=self._on, font=T.F(size), height=height,
                         selected_color=T.ACCENT, selected_hover_color=T.ACCENT_H,
                         unselected_color=T.FIELD, unselected_hover_color=T.FIELD_H, fg_color=T.FIELD,
                         text_color=T.TEXT, text_color_disabled=T.FAINT, corner_radius=6)

    def _on(self, label):
        if self._cmd:
            self._cmd(self.value)

    @property
    def value(self):
        lbl = self.get()
        return self._values[self._labels.index(lbl)] if lbl in self._labels else None

    def set_value(self, value):
        if value in self._values:
            self.set(self._labels[self._values.index(value)])
        else:
            # valor intermedio de versiones antiguas: el paso más cercano
            try:
                near = min(self._values, key=lambda v: abs(float(v) - float(value)))
                self.set(self._labels[self._values.index(near)])
            except (TypeError, ValueError):
                self.set(self._labels[0])


class Section(ctk.CTkFrame):
    """Bloque del inspector con título en mayúsculas pequeñas."""

    def __init__(self, parent, title, subtitle=""):
        super().__init__(parent, fg_color="transparent")
        head = ctk.CTkFrame(self, fg_color="transparent")
        head.pack(fill="x", padx=14, pady=(12, 6))
        ctk.CTkLabel(head, text=title.upper(), font=T.F(10, True), text_color=T.DIM).pack(side="left")
        self.sub = ctk.CTkLabel(head, text=subtitle, font=T.F(10), text_color=T.FAINT)
        self.sub.pack(side="right")
        self.body = ctk.CTkFrame(self, fg_color="transparent")
        self.body.pack(fill="x", padx=14)
        self.body.grid_columnconfigure(1, weight=1)
        ctk.CTkFrame(self, fg_color=T.LINE, height=1).pack(fill="x", pady=(12, 0))
        self._row = 0

    def row(self, label, widget, hint=None):
        if label:
            ctk.CTkLabel(self.body, text=label, font=T.F(12), text_color=T.DIM, anchor="w").grid(
                row=self._row, column=0, sticky="w", pady=3, padx=(0, 10))
            widget.grid(row=self._row, column=1, sticky="ew", pady=3)
        else:
            widget.grid(row=self._row, column=0, columnspan=2, sticky="ew", pady=3)
        if hint:
            ToolTip(widget, hint)
        self._row += 1
        return widget

    def note(self, text="", color=None):
        lbl = ctk.CTkLabel(self.body, text=text, font=T.F(11), text_color=color or T.FAINT, anchor="w",
                           justify="left", wraplength=290)
        lbl.grid(row=self._row, column=0, columnspan=2, sticky="ew", pady=(0, 2))
        self._row += 1
        return lbl


class ChoiceCards(ctk.CTkFrame):
    """Lista de opciones grandes con título y descripción (para elegir el modelo de IA)."""

    def __init__(self, parent, options, command=None):
        super().__init__(parent, fg_color="transparent")
        self._cmd = command
        self._cards = {}
        self.value = None
        self._enabled = True
        for i, (value, title, desc, badge) in enumerate(options):
            card = ctk.CTkFrame(self, fg_color=T.FIELD, corner_radius=7, border_width=1, border_color=T.FIELD)
            card.grid(row=i // 2, column=i % 2, sticky="nsew", padx=(0 if i % 2 == 0 else 3, 3 if i % 2 == 0 else 0),
                      pady=3)
            t = ctk.CTkLabel(card, text=title, font=T.F(12, True), text_color=T.TEXT, anchor="w")
            t.pack(fill="x", padx=9, pady=(7, 0))
            b = ctk.CTkLabel(card, text=badge, font=T.F(10), text_color=T.ACCENT, anchor="w")
            b.pack(fill="x", padx=9, pady=(0, 7))
            for w in (card, t, b):
                w.bind("<Button-1>", lambda e, v=value: self._pick(v))
            ToolTip(card, desc)
            self._cards[value] = (card, t, b)
        self.grid_columnconfigure((0, 1), weight=1, uniform="c")

    def _pick(self, value):
        if not self._enabled:
            return
        self.set(value)
        if self._cmd:
            self._cmd(value)

    def set(self, value):
        self.value = value
        for v, (card, t, b) in self._cards.items():
            sel = v == value
            card.configure(fg_color=T.ACCENT_DARK if sel else T.FIELD, border_color=T.ACCENT if sel else T.FIELD)

    def configure(self, **kw):
        if "state" in kw:
            self._enabled = kw.pop("state") != "disabled"
        if kw:
            super().configure(**kw)


class ToolTip:
    def __init__(self, widget, text, delay=600):
        self.widget, self.text, self.delay = widget, text, delay
        self._job = None
        self._tip = None
        try:
            widget.bind("<Enter>", self._enter, add="+")
            widget.bind("<Leave>", self._leave, add="+")
            widget.bind("<ButtonPress>", self._leave, add="+")
        except Exception:
            pass

    def _enter(self, _e=None):
        self._leave()
        self._job = self.widget.after(self.delay, self._show)

    def _show(self):
        try:
            x = self.widget.winfo_rootx() + 12
            y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
            self._tip = tk.Toplevel(self.widget)
            self._tip.wm_overrideredirect(True)
            self._tip.wm_geometry(f"+{x}+{y}")
            tk.Label(self._tip, text=self.text, justify="left", background="#0b0c0f", foreground=T.TEXT,
                     relief="solid", borderwidth=1, wraplength=320, padx=9, pady=6, font=(T.FONT, 9)).pack()
        except Exception:
            self._tip = None

    def _leave(self, _e=None):
        if self._job:
            try:
                self.widget.after_cancel(self._job)
            except Exception:
                pass
            self._job = None
        if self._tip is not None:
            try:
                self._tip.destroy()
            except Exception:
                pass
            self._tip = None
