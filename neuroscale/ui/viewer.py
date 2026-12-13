# -*- coding: utf-8 -*-
"""Visor: original, resultado de la IA o ambos con una línea divisoria que se arrastra.

En «Ajustar» se ve el fotograma completo; en «100 %» se ve a la resolución real de
salida y se mueve arrastrando. La comparación usa el original estirado a la
misma resolución (lo que haría un editor sin IA).
"""
import tkinter as tk

import cv2
import numpy as np
from PIL import Image, ImageTk

from . import theme as T


class Viewer(tk.Canvas):
    def __init__(self, parent, **kw):
        super().__init__(parent, bg=T.VIEWER, highlightthickness=0, bd=0, **kw)
        self.mode = "original"        # original | split | ai
        self.zoom100 = False
        self.split = 0.5
        self.orig = None              # BGR a resolución de origen
        self.ai = None                # BGR a resolución de salida
        self.out_size = None          # (w, h) de salida
        self.placeholder = "Añade un video para empezar"
        self.hint = ""
        self.caption = ""
        self._photo = None
        self._cache = {}
        self._cx = self._cy = None
        self._drag = None
        self._job = None
        self._img_box = (0, 0, 1, 1)
        self.bind("<Configure>", lambda e: self.schedule())
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<B1-Motion>", self._move)
        self.bind("<ButtonRelease-1>", lambda e: setattr(self, "_drag", None))
        self.bind("<Motion>", self._hover)

    # ------------------------------------------------------------------ estado
    def set_frame(self, frame, out_size=None, keep_ai=False):
        self.orig = frame
        if out_size:
            self.out_size = out_size
        if not keep_ai:
            self.ai = None
        self._cache.clear()
        self.schedule(0)

    def set_ai(self, img):
        self.ai = img
        self._cache.pop("ai", None)
        self._cache.pop("ai_fit", None)
        self.schedule(0)

    def set_out_size(self, size):
        if size != self.out_size:
            self.out_size = size
            self._cache.clear()
            self.schedule(0)

    def set_mode(self, mode):
        self.mode = mode
        self.schedule(0)

    def set_zoom100(self, on):
        self.zoom100 = bool(on)
        self.schedule(0)

    def clear(self, text=None):
        self.orig = self.ai = None
        if text is not None:
            self.placeholder = text
        self._cache.clear()
        self.schedule(0)

    def schedule(self, delay=30):
        if self._job:
            try:
                self.after_cancel(self._job)
            except Exception:
                pass
        self._job = self.after(delay, self.redraw)

    # ------------------------------------------------------------------ dibujo
    def _base_full(self):
        """Original estirado a la resolución de salida (bicúbico)."""
        if "base" not in self._cache:
            ow, oh = self.out_size
            self._cache["base"] = cv2.resize(self.orig, (ow, oh), interpolation=cv2.INTER_CUBIC)
        return self._cache["base"]

    def _fit(self, key, img, dw, dh):
        c = self._cache.get(key)
        if c is not None and c.shape[1] == dw and c.shape[0] == dh:
            return c
        interp = cv2.INTER_AREA if img.shape[1] > dw else cv2.INTER_CUBIC
        c = cv2.resize(img, (dw, dh), interpolation=interp)
        self._cache[key] = c
        return c

    def redraw(self):
        self._job = None
        self.delete("all")
        cw, ch = self.winfo_width(), self.winfo_height()
        if cw < 20 or ch < 20:
            return
        if self.orig is None:
            self.create_text(cw // 2, ch // 2, text=self.placeholder, fill=T.FAINT, font=(T.FONT, 12),
                             width=max(80, cw - 40), justify="center")
            return
        mode = self.mode
        ai = self.ai
        if mode != "original" and ai is None:
            mode = "original"
        ow, oh = self.out_size or (self.orig.shape[1], self.orig.shape[0])

        if self.zoom100 and (mode != "original" or self.out_size):
            dw, dh = min(cw, ow), min(ch, oh)
            if self._cx is None:
                self._cx, self._cy = ow // 2, oh // 2
            x0 = int(min(max(self._cx - dw // 2, 0), ow - dw))
            y0 = int(min(max(self._cy - dh // 2, 0), oh - dh))
            self._cx, self._cy = x0 + dw // 2, y0 + dh // 2
            a = self._base_full()[y0:y0 + dh, x0:x0 + dw] if mode != "ai" else None
            b = ai[y0:y0 + dh, x0:x0 + dw] if mode != "original" else None
        else:
            s = min(cw / ow, ch / oh)
            dw, dh = max(1, int(ow * s)), max(1, int(oh * s))
            a = self._fit("orig_fit", self.orig, dw, dh) if mode != "ai" else None
            b = self._fit("ai_fit", ai, dw, dh) if mode != "original" else None

        if mode == "split":
            sx = int(dw * self.split)
            comp = a.copy()
            comp[:, sx:] = b[:, sx:]
        else:
            comp = a if mode == "original" else b
        rgb = cv2.cvtColor(np.ascontiguousarray(comp), cv2.COLOR_BGR2RGB)
        self._photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        x0, y0 = cw // 2 - dw // 2, ch // 2 - dh // 2
        self._img_box = (x0, y0, dw, dh)
        self.create_image(cw // 2, ch // 2, image=self._photo)

        if mode == "split":
            lx = x0 + int(dw * self.split)
            self.create_line(lx, y0, lx, y0 + dh, fill=T.ACCENT, width=2)
            self.create_oval(lx - 9, y0 + dh // 2 - 9, lx + 9, y0 + dh // 2 + 9, fill=T.ACCENT, outline="")
            self.create_text(lx, y0 + dh // 2, text="⇔", fill="#06201d", font=(T.FONT, 9, "bold"))
            self._tag(x0 + 8, y0 + 8, "ORIGINAL", "nw")
            self._tag(x0 + dw - 8, y0 + 8, "IA", "ne")
        elif mode == "ai":
            self._tag(x0 + dw - 8, y0 + 8, "IA", "ne")
        if self.zoom100:
            self._tag(x0 + 8, y0 + dh - 8, "100 %", "sw")
        if self.caption:
            self._tag(x0 + dw - 8, y0 + dh - 8, self.caption, "se")
        if self.mode != "original" and self.ai is None and self.hint:
            self._banner(cw, y0 + dh - 34, self.hint)

    def _tag(self, x, y, text, anchor):
        t = self.create_text(x, y, text=text, anchor=anchor, fill=T.TEXT, font=(T.FONT, 9, "bold"))
        bx = self.bbox(t)
        r = self.create_rectangle(bx[0] - 5, bx[1] - 2, bx[2] + 5, bx[3] + 2, fill="#0b0c0f", outline=T.LINE)
        self.tag_lower(r, t)

    def _banner(self, cw, y, text):
        t = self.create_text(cw // 2, y, text=text, fill=T.TEXT, font=(T.FONT, 10))
        bx = self.bbox(t)
        r = self.create_rectangle(bx[0] - 12, bx[1] - 6, bx[2] + 12, bx[3] + 6, fill="#0b0c0f", outline=T.LINE)
        self.tag_lower(r, t)

    # ------------------------------------------------------------- interacción
    def _near_split(self, x):
        if self.mode != "split" or self.ai is None:
            return False
        x0, _, dw, _ = self._img_box
        return abs(x - (x0 + dw * self.split)) <= 12

    def _press(self, e):
        if self.orig is None:
            return
        if self._near_split(e.x) or (self.mode == "split" and not self.zoom100):
            self._drag = ("split",)
            self._move(e)
        elif self.zoom100:
            self._drag = ("pan", e.x, e.y)

    def _move(self, e):
        if not self._drag:
            return
        if self._drag[0] == "split":
            x0, _, dw, _ = self._img_box
            self.split = min(1.0, max(0.0, (e.x - x0) / max(1, dw)))
        else:
            _, px, py = self._drag
            self._cx -= e.x - px
            self._cy -= e.y - py
            self._drag = ("pan", e.x, e.y)
        self.schedule(0)

    def _hover(self, e):
        if self._near_split(e.x):
            self.configure(cursor="sb_h_double_arrow")
        elif self.zoom100 and self.orig is not None:
            self.configure(cursor="fleur")
        else:
            self.configure(cursor="arrow")
