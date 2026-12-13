# -*- coding: utf-8 -*-
"""Cadena de calidad de imagen: limpieza previa y retoques después de la IA."""
import cv2
import numpy as np

# Limpieza previa (antes de la IA), hecha por FFmpeg al leer el video: rápida y en paralelo.
# hqdn3d quita ruido mirando también los fotogramas vecinos; deblock suaviza los bloques de compresión.
CLEAN_FILTERS = {
    "off": None,
    "suave": "deblock=filter=weak:block=8,hqdn3d=1.5:1.2:3:2.5",
    "media": "deblock=filter=strong:block=8,hqdn3d=3:2.5:5:4",
    "fuerte": "deblock=filter=strong:block=8,hqdn3d=5:4:7:6",
}
STAB_PARAMS = {"off": None, "suave": (0.40, 4, 14), "media": (0.55, 6, 20)}


class PostProcessor:
    """Intensidad de IA -> estabilizador de parpadeo -> nitidez -> grano."""

    def __init__(self, out_w, out_h, intensity=100, sharp=0, stabilize="off", grain=0, seed=7):
        self.w, self.h = int(out_w), int(out_h)
        self.intensity = int(intensity)
        self.sharp = int(sharp)
        self.stab = STAB_PARAMS.get(stabilize)
        self.grain = int(grain)
        self.prev = None
        self.prev_small = None
        self.rng = np.random.default_rng(seed)
        self.sigma = 0.7 + 0.6 * min(self.w, 3840) / 3840.0
        self.gpos = self.gneg = None
        if self.grain > 0:
            amp = self.grain / 100.0 * 4.0
            n = self.rng.normal(0.0, amp, (self.h + 256, self.w + 256)).astype(np.float32)
            n = np.rint(cv2.GaussianBlur(n, (0, 0), 0.6)).astype(np.int16)
            pos = np.clip(n, 0, 255).astype(np.uint8)
            neg = np.clip(-n, 0, 255).astype(np.uint8)
            self.gpos = cv2.merge([pos, pos, pos])
            self.gneg = cv2.merge([neg, neg, neg])

    @property
    def active(self):
        return self.intensity < 100 or self.sharp > 0 or self.stab is not None or self.grain > 0

    def _stabilize(self, cur):
        alpha, t0, t1 = self.stab
        sw, sh = max(1, self.w // 4), max(1, self.h // 4)
        small = cv2.resize(cur, (sw, sh), interpolation=cv2.INTER_AREA)
        if self.prev is None or self.prev_small is None or self.prev.shape != cur.shape:
            self.prev_small = small
            return cur
        d = cv2.absdiff(small, self.prev_small).max(axis=2)
        d = cv2.GaussianBlur(d, (5, 5), 0).astype(np.float32)
        m = np.clip((t1 - d) / float(t1 - t0), 0.0, 1.0)
        m = cv2.resize(m, (self.w, self.h), interpolation=cv2.INTER_LINEAR) * alpha
        m3 = cv2.merge([m, m, m])
        # res = cur + (prev - cur) * m, todo en OpenCV (mucho más rápido que por franjas en NumPy)
        res = cv2.addWeighted(cur.astype(np.float32), 1.0, cv2.multiply(
            cv2.subtract(self.prev.astype(np.float32), cur.astype(np.float32)), m3), 1.0, 0.5)
        res = np.clip(res, 0, 255).astype(np.uint8)
        self.prev_small = cv2.resize(res, (sw, sh), interpolation=cv2.INTER_AREA)
        return res

    def apply(self, out, src):
        res = out
        if self.intensity < 100:
            base = cv2.resize(src, (self.w, self.h), interpolation=cv2.INTER_CUBIC)
            a = self.intensity / 100.0
            res = cv2.addWeighted(res, a, base, 1.0 - a, 0)
        if self.stab is not None:
            res = self._stabilize(res)
        self.prev = res
        if self.sharp > 0:
            blur = cv2.GaussianBlur(res, (0, 0), self.sigma)
            amt = self.sharp / 100.0 * 0.6
            res = cv2.addWeighted(res, 1.0 + amt, blur, -amt, 0)
        if self.grain > 0:
            ox = int(self.rng.integers(0, 256))
            oy = int(self.rng.integers(0, 256))
            res = cv2.add(res, self.gpos[oy:oy + self.h, ox:ox + self.w])
            res = cv2.subtract(res, self.gneg[oy:oy + self.h, ox:ox + self.w])
        return res


def clean_frame(ffmpeg_filter_name, frame):
    """Versión en un solo fotograma de la limpieza (para la vista previa): usa OpenCV."""
    if ffmpeg_filter_name in (None, "off"):
        return frame
    h = {"suave": 3, "media": 6, "fuerte": 9}.get(ffmpeg_filter_name, 3)
    return cv2.fastNlMeansDenoisingColored(frame, None, h, h, 5, 15)
