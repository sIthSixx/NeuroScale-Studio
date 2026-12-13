# -*- coding: utf-8 -*-
"""Motor de reescalado con IA: modelos Real-ESRGAN en ONNX Runtime.

- DirectML: funciona en cualquier tarjeta con DirectX 12 (NVIDIA, AMD, Intel).
- CPU: respaldo cuando no hay tarjeta compatible (lento, pero funciona).

El fotograma se reparte en bloques iguales ("tiles") con un margen de contexto,
para que la memoria de video usada sea pequeña y predecible y no se noten las
uniones. Los bloques se ajustan al tamaño del video para no calcular relleno de
más. Si la tarjeta se queda sin memoria, los bloques se reducen solos.
"""
import math
import os
import threading

import cv2
import numpy as np

from .paths import model_path

# perfil -> modelos (escala de la red -> nombre del archivo sin extensión)
PROFILES = {
    "general": {4: "RealESRGAN_x4plus", 2: "RealESRGAN_x2plus"},
    "general_fast": {4: "realesr-general-x4v3"},
    "anime": {4: "RealESRGAN_x4plus_anime_6B"},
    "anime_video": {4: "realesr-animevideov3"},
}
HEAVY = {"RealESRGAN_x4plus", "RealESRGAN_x2plus", "RealESRGAN_x4plus_anime_6B"}
PAD = 16  # margen de contexto alrededor de cada bloque (px de entrada)


class OutOfMemory(RuntimeError):
    pass


def choose_model(profile, scale):
    """Modelo para un perfil y una escala de salida. El x2 se usa cuando basta (es 4 veces más rápido)."""
    models = PROFILES.get(profile, PROFILES["general"])
    if scale <= 2.0 + 1e-6 and 2 in models and (model_path(models[2] + "_fp16.onnx")
                                                 or model_path(models[2] + "_fp32.onnx")):
        return models[2], 2
    return models[4], 4


def missing_model(profile, scale):
    name, _ = choose_model(profile, scale)
    if model_path(name + "_fp16.onnx") or model_path(name + "_fp32.onnx"):
        return None
    return name


def _is_oom(e):
    s = str(e).lower()
    return any(k in s for k in ("out of memory", "e_outofmemory", "8007000e", "887a0005", "failed to allocate",
                                "not enough memory", "device_removed", "bad_alloc"))


def tile_budget(vram, heavy, device):
    """Lado máximo del bloque (px de entrada) según la memoria de la tarjeta. Conservador a propósito."""
    if device == "cpu":
        return 192 if heavy else 320
    gb = (vram or 0) / 1024 ** 3
    table = ((11, 512), (7.5, 384), (5.5, 288), (3.5, 224), (1.8, 160)) if heavy else \
        ((7.5, 768), (5.5, 576), (3.5, 448), (1.8, 320))
    for limit, t in table:
        if gb >= limit:
            return t
    return 128 if heavy else 256


def plan_tiles(w, h, side, mult=4):
    """Reparte (w, h) en una rejilla de bloques iguales de como máximo side x side px."""
    cols, rows = max(1, math.ceil(w / side)), max(1, math.ceil(h / side))
    tw = math.ceil(math.ceil(w / cols) / mult) * mult
    th = math.ceil(math.ceil(h / rows) / mult) * mult
    return cols, rows, tw, th


class Upscaler:
    """Sesión de ONNX Runtime para un modelo, con bloques ajustados al tamaño del video."""

    def __init__(self, device="dml", device_id=0, vram=0, status_cb=None):
        self.device = device          # "dml" o "cpu"
        self.device_id = device_id
        self.vram = vram
        self.status_cb = status_cb or (lambda s: None)
        self.profile = None
        self.name = None
        self.net_scale = 4
        self.side = 0                 # lado máximo de bloque
        self.sess = None
        self.sess_key = None
        self.fp16 = False
        self.fp16_broken = False
        self.plan = None
        self.lock = threading.RLock()

    # ----------------------------------------------------------------- sesión
    def _session(self, path, th, tw):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.add_free_dimension_override_by_name("batch", 1)
        so.add_free_dimension_override_by_name("height", th + 2 * PAD)
        so.add_free_dimension_override_by_name("width", tw + 2 * PAD)
        so.log_severity_level = 3
        if self.device == "dml":
            so.enable_mem_pattern = False
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            providers = [("DmlExecutionProvider", {"device_id": self.device_id}), "CPUExecutionProvider"]
        else:
            so.intra_op_num_threads = max(1, (os.cpu_count() or 4) - 2)  # deja núcleos libres para el resto
            providers = ["CPUExecutionProvider"]
        return ort.InferenceSession(path, sess_options=so, providers=providers)

    def _fp16_ok(self, th, tw):
        """Algunas tarjetas dan resultados rotos en media precisión: se comprueba con un degradado."""
        g = np.tile(np.linspace(40, 215, tw + 2 * PAD).astype(np.uint8), (th + 2 * PAD, 1))
        x = np.stack([g, g, g], axis=2)[None]
        y = self.sess.run(None, {"input": x})[0]
        return abs(float(y.mean()) - float(x.mean())) < 30

    def set_model(self, profile, scale, side=None):
        """Elige el modelo; la sesión se crea al ver el primer fotograma (cuando se sabe su tamaño)."""
        with self.lock:
            name, net = choose_model(profile, scale)
            side = side or tile_budget(self.vram, name in HEAVY, self.device)
            if (name, side) != (self.name, self.side):
                self.sess, self.sess_key, self.plan = None, None, None
            self.profile, self.name, self.net_scale, self.side = profile, name, net, side
            if missing_model(profile, scale):
                raise FileNotFoundError(f"Falta el modelo de IA «{name}» en la carpeta models.")

    def _ensure_session(self, w, h):
        mult = 4 if self.net_scale == 4 else 8
        plan = plan_tiles(w, h, self.side, mult)
        key = (self.name, plan[2], plan[3])
        if self.sess is not None and self.sess_key == key:
            self.plan = plan
            return
        self.sess = None
        self.status_cb("Preparando el modelo de IA en la tarjeta...")
        order = ["_fp32"] if (self.device == "cpu" or self.fp16_broken) else ["_fp16", "_fp32"]
        last = None
        for suffix in order:
            path = model_path(self.name + suffix + ".onnx")
            if not path:
                continue
            try:
                self.sess = self._session(path, plan[3], plan[2])
                self.fp16 = suffix == "_fp16"
                if self.fp16 and not self._fp16_ok(plan[3], plan[2]):
                    self.fp16_broken = True
                    self.sess = None
                    continue
                self.sess_key, self.plan = key, plan
                return
            except Exception as e:  # noqa: BLE001
                last = e
                self.sess = None
                if _is_oom(e):
                    raise
        if last is not None:
            raise last
        raise FileNotFoundError(f"Falta el modelo de IA «{self.name}» en la carpeta models.")

    # -------------------------------------------------------------- inferencia
    def _run(self, img, w, h):
        """img: BGR uint8 con margen PAD alrededor y relleno hasta completar la rejilla."""
        cols, rows, tw, th = self.plan
        s = self.net_scale
        out = np.empty((rows * th * s, cols * tw * s, 3), dtype=np.uint8)
        for r in range(rows):
            for c in range(cols):
                y, x = r * th, c * tw
                patch = np.ascontiguousarray(img[y:y + th + 2 * PAD, x:x + tw + 2 * PAD])[None]
                res = self.sess.run(None, {"input": patch})[0][0]
                out[y * s:(y + th) * s, x * s:(x + tw) * s] = res[PAD * s:(PAD + th) * s, PAD * s:(PAD + tw) * s]
        return out[:h * s, :w * s]

    def enhance(self, frame_bgr, out_w, out_h):
        """BGR uint8 -> BGR uint8 de tamaño (out_w, out_h)."""
        h, w = frame_bgr.shape[:2]
        attempts = 0
        while True:
            try:
                with self.lock:
                    self._ensure_session(w, h)
                    cols, rows, tw, th = self.plan
                    # margen de contexto (espejo) + relleno hasta completar la rejilla
                    pb, pr = rows * th - h, cols * tw - w
                    border = cv2.BORDER_REFLECT_101 if min(w, h) > PAD + max(pb, pr) else cv2.BORDER_REPLICATE
                    img = cv2.copyMakeBorder(frame_bgr, PAD, PAD + pb, PAD, PAD + pr, border)
                    up = self._run(img, w, h)
                break
            except Exception as e:  # noqa: BLE001
                if not _is_oom(e):
                    raise
                if attempts >= 4 or self.side <= 96:
                    raise OutOfMemory("La tarjeta se quedó sin memoria de video incluso con el bloque mínimo. "
                                      "Cierra otros programas que usen la tarjeta o elige una resolución menor.")
                attempts += 1
                new_side = max(96, int(self.side * 0.7) // 16 * 16)
                self.status_cb(f"Poca memoria de video: bloques de {self.side} a {new_side} px y reintentando...")
                with self.lock:
                    self.side, self.sess, self.sess_key = new_side, None, None
        if up.shape[1] != out_w or up.shape[0] != out_h:
            shrink = out_w < up.shape[1]
            # Al reducir, INTER_AREA evita el aliasing (el Lanczos de OpenCV no filtra al reducir).
            # Al ampliar el resto (siempre menos de x1,2) el bicúbico es igual a la vista y 8 veces más rápido.
            up = cv2.resize(up, (out_w, out_h), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_CUBIC)
        return up

    def describe(self):
        if self.name is None:
            return "sin cargar"
        prec = ("FP16" if self.fp16 else "FP32") if self.sess is not None else "-"
        grid = f"{self.plan[0]}x{self.plan[1]} bloques de {self.plan[2]}x{self.plan[3]}" if self.plan else ""
        return f"{self.name} · {prec} · {grid} · {self.device.upper()}"

    def release(self):
        with self.lock:
            self.sess, self.sess_key, self.plan = None, None, None
