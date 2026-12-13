# -*- coding: utf-8 -*-
"""Línea de tiempo: regla, miniaturas, forma de onda, rango IN/OUT y cabezal."""
import math
import threading
import tkinter as tk

import cv2
import numpy as np

from . import theme as T
from .widgets import png_b64


def fmt_time(t, decimals=1):
    t = max(0.0, round(float(t), decimals))
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t - h * 3600 - m * 60
    sec = f"{s:0{3 + decimals}.{decimals}f}" if decimals > 0 else f"{int(s):02d}"
    return f"{h}:{m:02d}:{sec}" if h else f"{m:02d}:{sec}"


class TimelineCanvas(tk.Canvas):
    """Timeline profesional: regla, tira de miniaturas, forma de onda, rango IN/OUT y cabezal."""

    def __init__(self, parent, on_seek=None, on_marks=None, **kw):
        super().__init__(parent, bg=T.TL_BG, highlightthickness=0, bd=0, **kw)
        self.on_seek = on_seek or (lambda f, dragging: None)
        self.on_marks = on_marks or (lambda i, o: None)
        self.total = 0
        self.fps = 30.0
        self.aspect = 16 / 9
        self.video_path = ""
        self.playhead = 0
        self.mark_in = 0
        self.mark_out = 0
        self.vs = 0.0
        self.ve = 1.0
        self.selected = "playhead"
        self.audio = None
        self.audio_state = "none"  # none | loading | ok
        self.enabled = True
        self._drag = None
        self._pan = None
        self._wave = None
        self._thumb_b64 = {}
        self._thumb_img = {}
        self._thumb_token = 0
        self._thumb_job = None
        try:
            self.k = max(1.0, float(self.tk.call("tk", "scaling")) / 1.3333333)
        except Exception:
            self.k = 1.0
        self._layout()
        self.configure(height=self.total_h)
        self.bind("<Configure>", lambda e: self.redraw())
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<B1-Motion>", self._on_drag)
        self.bind("<ButtonRelease-1>", self._on_release)
        self.bind("<Motion>", self._on_motion)
        self.bind("<MouseWheel>", self._on_wheel)
        self.bind("<ButtonPress-3>", self._on_pan_start)
        self.bind("<B3-Motion>", self._on_pan_move)

    # ------------------------------------------------------------ geometria
    def _layout(self):
        k = self.k
        g = int(5 * k)
        self.pad = int(14 * k)
        self.ruler_h = int(24 * k)
        self.video_h = int(50 * k)
        self.audio_h = int(50 * k)
        self.range_h = int(16 * k)
        self.y_video = self.ruler_h + g
        self.y_audio = self.y_video + self.video_h + g
        self.y_range = self.y_audio + self.audio_h + g
        self.total_h = self.y_range + self.range_h + g

    def _tw(self):
        return max(50, self.winfo_width() - 2 * self.pad)

    def x_of(self, f):
        return self.pad + (f - self.vs) / max(1e-9, (self.ve - self.vs)) * self._tw()

    def f_of(self, x):
        return self.vs + (x - self.pad) / self._tw() * (self.ve - self.vs)

    def _min_span(self):
        return max(10.0, min(float(self.total), self.fps * 1.0))

    def _clamp_view(self):
        span = min(max(self.ve - self.vs, self._min_span()), float(max(self.total, 1)))
        self.vs = min(max(self.vs, 0.0), max(0.0, self.total - span))
        self.ve = self.vs + span

    def clamp_frame(self, f, lo=0, hi=None):
        hi = self.total - 1 if hi is None else hi
        return int(min(max(int(round(f)), lo), max(lo, hi)))

    # --------------------------------------------------------------- estado
    def set_video(self, total, fps, path, aspect=16 / 9):
        self.total = max(1, int(total))
        self.fps = float(fps) if fps and fps > 0 else 30.0
        self.video_path = path
        self.aspect = aspect if aspect > 0 else 16 / 9
        self.playhead = 0
        self.mark_in = 0
        self.mark_out = self.total
        self.vs, self.ve = 0.0, float(self.total)
        self.selected = "playhead"
        self.audio, self.audio_state = None, "loading"
        self._thumb_token += 1
        self._thumb_b64.clear()
        self._thumb_img.clear()
        self.redraw()
        self._request_thumbs()

    def set_audio(self, audio):
        self.audio = audio
        self.audio_state = "ok" if audio is not None else "none"
        self.redraw()

    def set_enabled(self, enabled):
        self.enabled = bool(enabled)
        self.configure(cursor="arrow" if enabled else "watch")

    def set_playhead(self, f, follow=False):
        self.playhead = self.clamp_frame(f)
        if follow and (self.playhead < self.vs or self.playhead > self.ve - (self.ve - self.vs) * 0.04):
            span = self.ve - self.vs
            self.vs = max(0.0, self.playhead - span * 0.1)
            self.ve = self.vs + span
            self._clamp_view()
            self.redraw()
            self._request_thumbs()
        else:
            self.redraw_dyn()

    def set_marks(self, i, o):
        self.mark_in = max(0, min(int(i), self.total - 1))
        self.mark_out = max(self.mark_in + 1, min(int(o), self.total))
        self.redraw_dyn()

    def fit(self):
        self.vs, self.ve = 0.0, float(max(self.total, 1))
        self.redraw()
        self._request_thumbs()

    def zoom(self, factor, center=None):
        if self.total <= 0:
            return
        span = self.ve - self.vs
        c = (self.vs + span / 2) if center is None else center
        ratio = (c - self.vs) / max(1e-9, span)
        new_span = min(max(span * factor, self._min_span()), float(self.total))
        self.vs = c - ratio * new_span
        self.ve = self.vs + new_span
        self._clamp_view()
        self.redraw()
        self._request_thumbs()

    def nudge(self, delta):
        """Mueve el elemento seleccionado (cabezal, IN u OUT) 'delta' fotogramas."""
        if self.total <= 0:
            return
        if self.selected == "in":
            self.mark_in = self.clamp_frame(self.mark_in + delta, 0, self.mark_out - 1)
            self.playhead = self.mark_in
            self.on_marks(self.mark_in, self.mark_out)
        elif self.selected == "out":
            self.mark_out = self.clamp_frame(self.mark_out + delta, self.mark_in + 1, self.total)
            self.playhead = min(self.mark_out, self.total - 1)
            self.on_marks(self.mark_in, self.mark_out)
        else:
            self.playhead = self.clamp_frame(self.playhead + delta)
        self.set_playhead(self.playhead, follow=True)
        self.on_seek(self.playhead, False)

    # ----------------------------------------------------------- miniaturas
    def _thumb_params(self):
        th = max(8, self.video_h - 4)
        tw = max(8, int(th * self.aspect))
        count = max(1, int(round(self._tw() / tw)))
        return th, tw, count

    def _quant(self):
        _, _, count = self._thumb_params()
        return max(1, int((self.ve - self.vs) / (count * 8)))

    def _slot_frames(self):
        th, tw, count = self._thumb_params()
        slot = (self.ve - self.vs) / count
        q = self._quant()
        out = []
        for i in range(count):
            f = int(self.vs + (i + 0.5) * slot)
            f = int(round(f / q) * q)
            out.append(self.clamp_frame(f))
        return out

    def _request_thumbs(self):
        if self.total <= 0 or not self.video_path:
            return
        if self._thumb_job:
            try:
                self.after_cancel(self._thumb_job)
            except Exception:
                pass
        self._thumb_job = self.after(300, self._start_thumbs)

    def _start_thumbs(self):
        self._thumb_job = None
        need = [f for f in self._slot_frames() if f not in self._thumb_b64]
        if not need:
            return
        if len(self._thumb_b64) > 400:
            self._thumb_b64.clear()
            self._thumb_img.clear()
        self._thumb_token += 1
        th = self._thumb_params()[0]
        threading.Thread(target=self._thumb_worker, args=(self._thumb_token, self.video_path, need, th),
                         daemon=True).start()

    def _thumb_worker(self, token, path, frames, th):
        cap = cv2.VideoCapture(path)
        try:
            for i, f in enumerate(frames):
                if token != self._thumb_token:
                    break
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
                ok, fr = cap.read()
                if not ok:
                    continue
                h, w = fr.shape[:2]
                small = cv2.resize(fr, (max(1, int(w * th / h)), th), interpolation=cv2.INTER_AREA)
                self._thumb_b64[f] = png_b64(small)
                if i % 3 == 2 or i == len(frames) - 1:
                    self.after(0, self.redraw)
        finally:
            cap.release()
            self.after(0, self.redraw)

    def _get_thumb(self, f):
        if f in self._thumb_img:
            return self._thumb_img[f]
        data = self._thumb_b64.get(f)
        if data is None:
            return None
        try:
            img = tk.PhotoImage(data=data)
        except Exception:
            return None
        self._thumb_img[f] = img
        return img

    # --------------------------------------------------------------- dibujo
    def redraw(self):
        self._draw_static()
        self._draw_dyn()

    def redraw_dyn(self):
        self._draw_dyn()

    def _draw_ruler(self, width):
        k = self.k
        self.create_rectangle(0, 0, width, self.ruler_h, fill="#15181d", outline="", tags="static")
        span_s = (self.ve - self.vs) / self.fps
        raw = (90 * k) * span_s / self._tw()
        steps = (0.04, 0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200)
        step = next((s for s in steps if s >= raw), steps[-1])
        decimals = 2 if step < 0.1 else (1 if step < 1 else 0)
        t = math.ceil((self.vs / self.fps) / step) * step
        t_end = self.ve / self.fps + 1e-6
        guard = 0
        while t <= t_end and guard < 400:
            guard += 1
            x = self.x_of(t * self.fps)
            self.create_line(x, self.ruler_h - int(11 * k), x, self.ruler_h, fill="#5b6778", tags="static")
            self.create_text(x + 4, int(6 * k), text=fmt_time(t, decimals), anchor="nw", fill=T.DIM,
                             font=(T.FONT, 8), tags="static")
            for j in range(1, 5):
                xm = self.x_of((t + step * j / 5.0) * self.fps)
                if xm < width:
                    self.create_line(xm, self.ruler_h - int(5 * k), xm, self.ruler_h, fill="#3a4452", tags="static")
            t += step

    def _draw_static(self):
        self.delete("static")
        self._wave = None
        W, H = self.winfo_width(), self.winfo_height()
        if W < 40 or self.total <= 0:
            return
        k, pad = self.k, self.pad
        self.create_rectangle(0, 0, W, H, fill=T.TL_BG, outline="", tags="static")
        self._draw_ruler(W)

        # pista de video con miniaturas
        yv = self.y_video
        self.create_rectangle(pad, yv, W - pad, yv + self.video_h, fill=T.TL_TRACK, outline=T.LINE, tags="static")
        th, tw, count = self._thumb_params()
        slot = (self.ve - self.vs) / count
        for i, f in enumerate(self._slot_frames()):
            img = self._get_thumb(f)
            if img is not None:
                cx = (self.x_of(self.vs + i * slot) + self.x_of(self.vs + (i + 1) * slot)) / 2
                self.create_image(cx, yv + self.video_h / 2, image=img, tags="static")
        self.create_text(pad + 6, yv + 4, text="VIDEO", anchor="nw", fill=T.TEXT, font=(T.FONT, 8, "bold"),
                         tags="static")

        # pista de audio con forma de onda
        ya = self.y_audio
        self.create_rectangle(pad, ya, W - pad, ya + self.audio_h, fill=T.TL_TRACK, outline=T.LINE, tags="static")
        mid = ya + self.audio_h / 2
        if self.audio_state == "ok" and self.audio is not None:
            n = max(2, int(self._tw() / 2))
            peaks = self.audio.columns(self.vs / self.fps, self.ve / self.fps, n)
            amp = self.audio_h / 2 - 4 * k
            xs = np.linspace(pad, pad + self._tw(), n)
            h = np.maximum(peaks * amp, 1.0)
            self._wave = (xs, h, mid)
            pts = np.concatenate([np.column_stack([xs, mid - h]), np.column_stack([xs[::-1], mid + h[::-1]])])
            self.create_polygon(pts.ravel().tolist(), fill=T.WAVE_DIM, outline=T.WAVE_DIM, tags="static")
        elif self.audio_state == "loading":
            self.create_text(W / 2, mid, text="Analizando audio...", fill=T.DIM, font=(T.FONT, 9),
                             tags="static")
        else:
            self.create_text(W / 2, mid, text="Este video no tiene pista de audio", fill=T.DIM,
                             font=(T.FONT, 9), tags="static")
        self.create_line(pad, mid, W - pad, mid, fill="#2a3340", tags="static")
        self.create_text(pad + 6, ya + 4, text="AUDIO", anchor="nw", fill=T.TEXT, font=(T.FONT, 8, "bold"),
                         tags="static")

        # franja de rango
        yr = self.y_range
        self.create_rectangle(pad, yr, W - pad, yr + self.range_h, fill=T.RANGE_OUT, outline=T.LINE, tags="static")

    def _draw_dyn(self):
        self.delete("dyn")
        W = self.winfo_width()
        if W < 40 or self.total <= 0:
            return
        k, pad = self.k, self.pad
        xi, xo, xp = self.x_of(self.mark_in), self.x_of(self.mark_out), self.x_of(self.playhead)
        bottom = self.y_range + self.range_h
        left, right = pad, W - pad

        # rango seleccionado (franja inferior) y onda resaltada
        x0, x1 = max(left, xi), min(right, xo)
        if x1 > x0:
            self.create_rectangle(x0, self.y_range, x1, self.y_range + self.range_h, fill=T.RANGE_IN, outline="",
                                  tags="dyn")
            if self._wave is not None:
                xs, h, mid = self._wave
                sel = (xs >= x0) & (xs <= x1)
                if int(sel.sum()) >= 2:
                    xs_s, h_s = xs[sel], h[sel]
                    pts = np.concatenate([np.column_stack([xs_s, mid - h_s]),
                                          np.column_stack([xs_s[::-1], mid + h_s[::-1]])])
                    self.create_polygon(pts.ravel().tolist(), fill=T.WAVE, outline=T.WAVE, tags="dyn")
        self.create_text((x0 + x1) / 2 if x1 > x0 else left, self.y_range + self.range_h / 2,
                         text=f"RECORTE  {fmt_time((self.mark_out - self.mark_in) / self.fps, 1)}" if x1 - x0 > 110 * k else "",
                         fill="#d7fffa", font=(T.FONT, 8, "bold"), tags="dyn")

        # marcadores IN / OUT
        fw, fh = int(36 * k), int(17 * k)
        for name, x, color in (("in", xi, T.IN), ("out", xo, T.OUT)):
            if x < left - 2 or x > right + 2:
                continue
            sel = self.selected == name
            self.create_line(x, int(3 * k), x, bottom, fill=color, width=3 if sel else 2, tags="dyn")
            if name == "in":
                fx0, fx1 = x, x + fw
            else:
                fx0, fx1 = x - fw, x
            self.create_rectangle(fx0, int(3 * k), fx1, int(3 * k) + fh, fill=color,
                                  outline="#ffffff" if sel else color, width=2 if sel else 1, tags="dyn")
            self.create_text((fx0 + fx1) / 2, int(3 * k) + fh / 2, text=name.upper(), fill="#0b0e12",
                             font=(T.FONT, 8, "bold"), tags="dyn")
            hy = self.y_range + self.range_h / 2
            self.create_rectangle(x - int(3 * k), hy - int(8 * k), x + int(3 * k), hy + int(8 * k), fill=color,
                                  outline="", tags="dyn")
            if sel:
                t_f = self.mark_in if name == "in" else self.mark_out
                lbl = fmt_time(t_f / self.fps, 2)
                tx = fx1 + 5 if name == "in" else fx0 - 5
                self.create_text(tx, int(3 * k) + fh / 2, text=lbl, anchor="w" if name == "in" else "e",
                                 fill=color, font=(T.FONT, 9, "bold"), tags="dyn")

        # cabezal
        if left - 2 <= xp <= right + 2:
            sel = self.selected == "playhead"
            self.create_line(xp, 0, xp, bottom, fill=T.PLAY, width=3 if sel else 2, tags="dyn")
            tri = int(7 * k)
            self.create_polygon(xp - tri, 0, xp + tri, 0, xp, int(12 * k), fill=T.PLAY, outline="", tags="dyn")
            if sel:
                lbl = fmt_time(self.playhead / self.fps, 2)
                bx = xp + 10
                self.create_rectangle(bx - 3, self.ruler_h + 2, bx + int(66 * k), self.ruler_h + int(18 * k),
                                      fill="#0b0e12", outline=T.PLAY, tags="dyn")
                self.create_text(bx + 2, self.ruler_h + int(10 * k), text=lbl, anchor="w", fill=T.PLAY,
                                 font=(T.FONT, 8, "bold"), tags="dyn")

    # ------------------------------------------------------------- interaccion
    def _hit(self, x, y):
        if self.total <= 0:
            return None
        k = self.k
        fw, fh = int(36 * k), int(17 * k)
        for name, f, sign in (("in", self.mark_in, 1), ("out", self.mark_out, -1)):
            xx = self.x_of(f)
            fx0, fx1 = (xx, xx + fw) if sign > 0 else (xx - fw, xx)
            if int(3 * k) <= y <= int(3 * k) + fh and fx0 <= x <= fx1:
                return name
        best, best_d = None, 8 * k
        for name, f in (("playhead", self.playhead), ("in", self.mark_in), ("out", self.mark_out)):
            d = abs(x - self.x_of(f))
            if d < best_d:
                best, best_d = name, d
        return best

    def _on_press(self, e):
        if not self.enabled or self.total <= 0:
            return
        self.focus_set()
        name = self._hit(e.x, e.y)
        if name is None:
            name = "playhead"
            self.playhead = self.clamp_frame(self.f_of(e.x))
        elif name == "in":
            self.playhead = self.mark_in
        elif name == "out":
            self.playhead = min(self.mark_out, self.total - 1)
        self.selected = name
        self._drag = name
        self.redraw_dyn()
        self.on_seek(self.playhead, True)

    def _on_drag(self, e):
        if not self.enabled or self._drag is None or self.total <= 0:
            return
        span = self.ve - self.vs
        if e.x < self.pad and self.vs > 0:
            self.vs = max(0.0, self.vs - span * 0.02)
            self.ve = self.vs + span
            self.redraw()
        elif e.x > self.winfo_width() - self.pad and self.ve < self.total:
            self.vs = min(self.total - span, self.vs + span * 0.02)
            self.ve = self.vs + span
            self.redraw()
        f = self.f_of(e.x)
        if self._drag == "playhead":
            self.playhead = self.clamp_frame(f)
        elif self._drag == "in":
            self.mark_in = self.clamp_frame(f, 0, self.mark_out - 1)
            self.playhead = self.mark_in
            self.on_marks(self.mark_in, self.mark_out)
        elif self._drag == "out":
            self.mark_out = self.clamp_frame(f, self.mark_in + 1, self.total)
            self.playhead = min(self.mark_out, self.total - 1)
            self.on_marks(self.mark_in, self.mark_out)
        self.redraw_dyn()
        self.on_seek(self.playhead, True)

    def _on_release(self, _e):
        if self._drag is not None:
            self._drag = None
            self.on_seek(self.playhead, False)
            self._request_thumbs()

    def _on_motion(self, e):
        if not self.enabled or self._drag is not None:
            return
        name = self._hit(e.x, e.y)
        self.configure(cursor="sb_h_double_arrow" if name else "arrow")

    def _on_wheel(self, e):
        if not self.enabled or self.total <= 0:
            return
        span = self.ve - self.vs
        if e.state & 0x1:  # Shift: desplazar
            self.vs += (-1 if e.delta > 0 else 1) * span * 0.12
            self.ve = self.vs + span
            self._clamp_view()
            self.redraw()
            self._request_thumbs()
        else:
            self.zoom(0.8 if e.delta > 0 else 1.25, center=self.f_of(e.x))

    def _on_pan_start(self, e):
        self._pan = (e.x, self.vs)

    def _on_pan_move(self, e):
        if self._pan is None or self.total <= 0:
            return
        span = self.ve - self.vs
        self.vs = self._pan[1] - (e.x - self._pan[0]) / self._tw() * span
        self.ve = self.vs + span
        self._clamp_view()
        self.redraw()
        self._request_thumbs()
