# -*- coding: utf-8 -*-
"""
RTX AI Video Enhancer Pro - v4.0 (Studio Suite) - revision final

Motor: Real-ESRGAN ejecutado en tu GPU NVIDIA (CUDA / PyTorch).
  - Salida por objetivo 1080p / 2K / 4K (conserva la proporcion).
  - Decodifica y codifica con FFmpeg (NVENC H.264/HEVC) con color BT.709 correcto y audio en una pasada.
  - Cadena de calidad de imagen: limpieza previa, intensidad de IA, nitidez, estabilizador de parpadeo, textura.
  - Seguridad de GPU: tile automatico por VRAM, recuperacion ante falta de memoria, limite de temperatura.
  - Timeline profesional: forma de onda de audio, tira de miniaturas, marcadores IN/OUT/posicion, zoom.
"""
import os
import sys

# PyInstaller --windowed: stdout/stderr son None. Debe ir antes de importar torch/basicsr/realesrgan.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")

import json
import math
import time
import queue
import base64
import shutil
import platform
import tempfile
import threading
import subprocess
import traceback
import multiprocessing
from fractions import Fraction

import numpy as np
import cv2
import torch
import tkinter as tk
import customtkinter as ctk
from tkinter import filedialog, messagebox

from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer
from realesrgan.archs.srvgg_arch import SRVGGNetCompact

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

APP_VERSION = "4.0"
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
HOME = os.path.expanduser("~")
SETTINGS_PATH = os.path.join(HOME, "rtx_enhancer_settings.json")
LOG_PATH = os.path.join(HOME, "rtx_enhancer_error.log")

# ----------------------------------------------------------------------------- paleta
C_BG = "#0f1217"
C_PANEL = "#161a21"
C_CARD = "#1d232c"
C_CARD2 = "#262e3a"
C_LINE = "#2f3947"
C_TEXT = "#e6edf3"
C_DIM = "#8b98a8"
C_ACCENT = "#14b8a6"
C_ACCENT_H = "#0f9d8f"
C_OK = "#22c55e"
C_WARN = "#f59e0b"
C_BAD = "#ef4444"
C_BLUE = "#2f6fb5"
C_BLUE_H = "#255a94"
C_BTN = "#323c4a"
C_BTN_H = "#3e4a5b"
C_RED = "#c0392b"
C_RED_H = "#962d22"
C_PREVIEW = "#0b0e12"
C_TL_BG = "#10141a"
C_TL_TRACK = "#171d26"
C_WAVE = "#2dd4bf"
C_WAVE_DIM = "#26525a"
C_IN = "#22c55e"
C_OUT = "#f97316"
C_PLAY = "#facc15"
C_RANGE_OUT = "#252d38"
C_RANGE_IN = "#0f766e"
FONT_FAMILY = "Segoe UI"


def F(size=12, bold=False):
    return ctk.CTkFont(family=FONT_FAMILY, size=size, weight="bold" if bold else "normal")


# =============================================================================
# Utilidades generales
# =============================================================================
def resource_path(relative_path):
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, relative_path)


def exe_dir():
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


def write_error_log():
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} (v{APP_VERSION}) ===\n")
            f.write(traceback.format_exc())
        return LOG_PATH
    except Exception:
        return None


PRESETS = {
    "Fiel":    {"denoise": "Suave", "intensity": 85, "sharp": 0, "stabilize": "Suave", "grain": 0},
    "Balance": {"denoise": "Suave", "intensity": 100, "sharp": 15, "stabilize": "Suave", "grain": 0},
    "Detalle": {"denoise": "Off", "intensity": 100, "sharp": 30, "stabilize": "Off", "grain": 8},
}

DEFAULT_SETTINGS = {
    "target": "4K", "profile": "General / Real", "audio": True, "test_mode": False,
    "preset": "Balance", "denoise": "Suave", "intensity": 100, "sharp": 15, "stabilize": "Suave", "grain": 0,
    "power": "Equilibrado", "temp_limit": 83,
    "encoder": "Auto (NVENC H.264)", "quality": "Alta",
    "keep_awake": True, "beep": True, "open_folder": True, "idle_monitor": True,
    "sidebar": True, "sec_result": True, "sec_quality": True, "sec_perf": True,
}


def load_settings():
    cfg = dict(DEFAULT_SETTINGS)
    try:
        with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        for k in cfg:
            if k in data and type(data[k]) == type(cfg[k]):
                cfg[k] = data[k]
    except Exception:
        pass
    return cfg


def save_settings(cfg):
    try:
        with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def unique_path(path):
    if not os.path.exists(path):
        return path
    root, ext = os.path.splitext(path)
    n = 2
    while os.path.exists(f"{root}_{n}{ext}"):
        n += 1
    return f"{root}_{n}{ext}"


def tail_of(file_obj, limit=1500):
    try:
        file_obj.flush()
        file_obj.seek(0)
        data = file_obj.read().decode("utf-8", errors="replace").strip()
        return data[-limit:]
    except Exception:
        return ""


def fmt_time(t, decimals=1):
    t = max(0.0, round(float(t), decimals))
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t - h * 3600 - m * 60
    sec = f"{s:0{3 + decimals}.{decimals}f}" if decimals > 0 else f"{int(s):02d}"
    return f"{h}:{m:02d}:{sec}" if h else f"{m:02d}:{sec}"


def png_b64(img):
    ok, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    return base64.b64encode(buf.tobytes()).decode("ascii")


def keep_awake(on):
    """Evita que Windows suspenda el equipo durante un render largo."""
    try:
        import ctypes
        es_continuous, es_system = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | (es_system if on else 0))
    except Exception:
        pass


def reveal_in_explorer(path):
    try:
        if os.name == "nt":
            subprocess.Popen(["explorer", "/select,", os.path.normpath(path)])
    except Exception:
        pass


def beep():
    try:
        import winsound
        winsound.MessageBeep()
    except Exception:
        pass


# =============================================================================
# Resolucion de salida y modelos
# =============================================================================
TARGETS = {"1080p": (1920, 1080), "2K": (2560, 1440), "4K": (3840, 2160)}


def compute_output_size(in_w, in_h, target_key):
    """Ajusta el video DENTRO del objetivo conservando la proporcion (dimensiones pares)."""
    tw, th = TARGETS[target_key]
    scale = min(tw / in_w, th / in_h)
    out_w = int(in_w * scale) // 2 * 2
    out_h = int(in_h * scale) // 2 * 2
    return out_w, out_h, scale


def pick_tile(free_bytes, half=True):
    gb = free_bytes / (1024 ** 3)
    base = 200
    for limit, tile in ((14, 800), (10, 640), (7, 512), (5, 400), (3.5, 300)):
        if gb >= limit:
            base = tile
            break
    return base if half else int(base * 0.75)


GH = "https://github.com/xinntao/Real-ESRGAN/releases/download"
PROFILES = ["General / Real", "General rápido", "Anime / 2D Graphics", "Anime video (rápido)"]
MODEL_SPECS = {
    ("General / Real", 4): {"file": "RealESRGAN_x4plus.pth", "url": f"{GH}/v0.1.0/RealESRGAN_x4plus.pth",
                            "arch": "rrdb", "blocks": 23},
    ("General / Real", 2): {"file": "RealESRGAN_x2plus.pth", "url": f"{GH}/v0.2.1/RealESRGAN_x2plus.pth",
                            "arch": "rrdb", "blocks": 23},
    ("General rápido", 4): {"file": "realesr-general-x4v3.pth", "url": f"{GH}/v0.2.5.0/realesr-general-x4v3.pth",
                            "arch": "srvgg", "convs": 32},
    ("Anime / 2D Graphics", 4): {"file": "RealESRGAN_x4plus_anime_6B.pth",
                                 "url": f"{GH}/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
                                 "arch": "rrdb", "blocks": 6},
    ("Anime video (rápido)", 4): {"file": "realesr-animevideov3.pth", "url": f"{GH}/v0.2.5.0/realesr-animevideov3.pth",
                                  "arch": "srvgg", "convs": 16},
}
PROFILE_HELP = {
    "General / Real": "Máxima calidad para video real, juegos y grabaciones de pantalla. Es el más lento.",
    "General rápido": "Mucho más rápido que el general. Buena calidad con menos carga de GPU.",
    "Anime / 2D Graphics": "Líneas limpias y colores planos (anime, dibujos, gráficos 2D). Máxima calidad.",
    "Anime video (rápido)": "Anime en video con mejor consistencia entre fotogramas y mucha velocidad.",
}


def local_model_path(file_name):
    for c in (os.path.join(exe_dir(), "weights", file_name), resource_path(os.path.join("weights", file_name))):
        if os.path.exists(c):
            return c
    return None


def choose_model_key(profile, scale):
    """Usa el modelo x2plus (opcional) cuando la escala es <= 2; si no esta, el x4."""
    if profile == "General / Real" and scale <= 2.05:
        if local_model_path(MODEL_SPECS[(profile, 2)]["file"]):
            return (profile, 2)
    if (profile, 4) in MODEL_SPECS:
        return (profile, 4)
    return ("General / Real", 4)


def missing_model_file(profile, scale):
    """Nombre del archivo faltante si estamos en el .exe y el modelo no esta en 'weights'."""
    key = choose_model_key(profile, scale)
    spec = MODEL_SPECS[key]
    if getattr(sys, "frozen", False) and local_model_path(spec["file"]) is None:
        return spec["file"]
    return None


# =============================================================================
# FFmpeg: deteccion, color y codificadores
# =============================================================================
def find_ffmpeg():
    for base in (exe_dir(), getattr(sys, "_MEIPASS", None), os.path.dirname(os.path.abspath(__file__))):
        if not base:
            continue
        for n in ("ffmpeg.exe", "ffmpeg"):
            p = os.path.join(base, n)
            if os.path.isfile(p):
                return p
    return shutil.which("ffmpeg") or shutil.which("ffmpeg.exe")


def color_params(w, h):
    """(matriz del filtro scale, colorspace, primaries, trc). HD = BT.709, SD = BT.601."""
    if w >= 1280 or h >= 720:
        return "bt709", "bt709", "bt709", "bt709"
    return "bt601", "smpte170m", "smpte170m", "smpte170m"


QUALITY_LEVELS = {"Equilibrada": (23, 21), "Alta": (19, 18), "Máxima": (15, 15)}  # (nvenc cq, x264 crf)
ENCODER_CHOICES = ["Auto (NVENC H.264)", "NVENC HEVC (más pequeño)", "CPU x264 (más lento)"]
ENCODER_LABELS = {
    "h264_nvenc": "H.264 NVENC (GPU)", "hevc_nvenc": "HEVC NVENC (GPU)",
    "libx264": "H.264 x264 (CPU)", "mpeg4": "MPEG-4 (respaldo)",
}


def encoder_args(kind, quality):
    cq, crf = QUALITY_LEVELS.get(quality, QUALITY_LEVELS["Alta"])
    if kind == "h264_nvenc":
        return ["-c:v", "h264_nvenc", "-preset", "p5", "-tune", "hq", "-rc", "vbr",
                "-cq", str(cq), "-b:v", "0", "-profile:v", "high"]
    if kind == "hevc_nvenc":
        return ["-c:v", "hevc_nvenc", "-preset", "p5", "-tune", "hq", "-rc", "vbr",
                "-cq", str(cq), "-b:v", "0", "-tag:v", "hvc1"]
    if kind == "libx264":
        return ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf)]
    return ["-c:v", "mpeg4", "-q:v", "2"]


def encoder_order(choice):
    if choice.startswith("NVENC HEVC"):
        return ["hevc_nvenc", "h264_nvenc", "libx264", "mpeg4"]
    if choice.startswith("CPU"):
        return ["libx264", "mpeg4"]
    return ["h264_nvenc", "libx264", "mpeg4"]


def test_encoder(ffmpeg, args):
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
           "color=c=gray:s=320x240:d=0.3:r=10", "-pix_fmt", "yuv420p"] + args + ["-f", "null", "-"]
    try:
        r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           stdin=subprocess.DEVNULL, creationflags=CREATE_NO_WINDOW, timeout=40)
        return r.returncode == 0
    except Exception:
        return False


def pick_encoder(ffmpeg, choice, quality):
    for kind in encoder_order(choice):
        args = encoder_args(kind, quality)
        if test_encoder(ffmpeg, args):
            return kind, args
    raise RuntimeError("Tu FFmpeg no pudo iniciar ningún codificador de video (NVENC, x264 ni MPEG-4).")


def fps_to_str(fps):
    fr = Fraction(float(fps)).limit_denominator(10000)
    return str(fr.numerator) if fr.denominator == 1 else f"{fr.numerator}/{fr.denominator}"


# =============================================================================
# Audio: picos para la forma de onda del timeline
# =============================================================================
class AudioPeaks:
    BIN_S = 0.01

    def __init__(self, peaks):
        self.peaks = np.asarray(peaks, dtype=np.float32)
        self.n = len(self.peaks)

    def columns(self, t0, t1, n):
        """Pico maximo (0..1) para n columnas entre t0 y t1 segundos."""
        out = np.zeros(max(n, 0), dtype=np.float32)
        if self.n == 0 or n <= 0 or t1 <= t0:
            return out
        edges = np.linspace(t0 / self.BIN_S, t1 / self.BIN_S, n + 1)
        a = np.floor(edges[:-1]).astype(np.int64)
        b = np.ceil(edges[1:]).astype(np.int64)
        b = np.maximum(b, a + 1)
        valid = (b > 0) & (a < self.n)
        a = np.clip(a, 0, self.n - 1)
        b = np.clip(b, a + 1, self.n)
        if int((b - a).max()) <= 1:
            out = self.peaks[a].copy()
        else:
            for i in range(n):
                if valid[i]:
                    out[i] = self.peaks[a[i]:b[i]].max()
        out[~valid] = 0.0
        return out


def extract_audio_peaks(ffmpeg, path, should_cancel=None):
    """Decodifica el audio a 4 kHz mono y devuelve AudioPeaks (o None si no hay audio)."""
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", path, "-vn", "-ac", "1",
           "-ar", "4000", "-f", "s16le", "pipe:1"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                            creationflags=CREATE_NO_WINDOW)
    chunks = []
    try:
        while True:
            if should_cancel and should_cancel():
                proc.kill()
                return None
            b = proc.stdout.read(1 << 20)
            if not b:
                break
            chunks.append(b)
        proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()
    data = b"".join(chunks)
    if len(data) < 160:
        return None
    s = np.frombuffer(data[:len(data) // 2 * 2], dtype=np.int16)
    per = 40  # 10 ms a 4 kHz
    n = len(s) // per
    if n == 0:
        return None
    pk = np.abs(s[:n * per].astype(np.int32)).reshape(n, per).max(axis=1).astype(np.float32)
    norm = max(float(np.percentile(pk, 99.5)), 200.0)
    return AudioPeaks(np.minimum(pk / norm, 1.0))


# =============================================================================
# Cadena de calidad de imagen (posterior a la IA)
# =============================================================================
DENOISE_LEVELS = {"Off": None, "Suave": (3, 3, 5, 15), "Medio": (6, 6, 7, 21)}  # (h, hColor, plantilla, busqueda)
STAB_PARAMS = {"Off": None, "Suave": (0.40, 4, 14), "Medio": (0.55, 6, 20)}  # (alpha, umbral0, umbral1)


class PostProcessor:
    """Intensidad de IA -> estabilizador temporal -> nitidez -> textura (grano)."""

    def __init__(self, out_w, out_h, intensity=100, sharp=0, stabilize="Off", grain=0, seed=7):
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
        res = np.empty_like(cur)
        band = 256
        for y in range(0, self.h, band):
            y2 = min(self.h, y + band)
            c = cur[y:y2].astype(np.float32)
            p = self.prev[y:y2].astype(np.float32)
            wgt = m[y:y2, :, None]
            res[y:y2] = np.clip(c + (p - c) * wgt + 0.5, 0, 255).astype(np.uint8)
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


# =============================================================================
# Monitor de GPU (nvidia-smi)
# =============================================================================
def find_nvidia_smi():
    p = shutil.which("nvidia-smi")
    if p:
        return p
    for c in (r"C:\Windows\System32\nvidia-smi.exe",
              r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"):
        if os.path.isfile(c):
            return c
    return None


class GpuMonitor:
    FIELDS = "name,temperature.gpu,power.draw,power.limit,memory.used,memory.total,utilization.gpu,driver_version"

    def __init__(self, name_hint=""):
        self.exe = find_nvidia_smi()
        self.hint = (name_hint or "").lower()
        self.stats = None
        self.interval = 3.0
        self._stop = threading.Event()
        self._stop.set()
        self._thread = None

    @staticmethod
    def _num(s):
        try:
            return float(s)
        except Exception:
            return None

    def query(self):
        if not self.exe:
            return None
        try:
            r = subprocess.run([self.exe, f"--query-gpu={self.FIELDS}", "--format=csv,noheader,nounits"],
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                               creationflags=CREATE_NO_WINDOW, timeout=6, text=True)
            rows = []
            for line in r.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 8:
                    rows.append(parts)
            if not rows:
                return None
            row = rows[0]
            for p in rows:
                if self.hint and self.hint in p[0].lower():
                    row = p
                    break
            n = self._num
            return {"name": row[0], "temp": n(row[1]), "power": n(row[2]), "power_limit": n(row[3]),
                    "mem_used": n(row[4]), "mem_total": n(row[5]), "util": n(row[6]),
                    "driver": row[7], "ts": time.time()}
        except Exception:
            return None

    @property
    def running(self):
        return not self._stop.is_set()

    def start(self, callback=None):
        if self.running:
            return
        self._stop = threading.Event()

        def loop(stop_evt):
            while not stop_evt.is_set():
                st = self.query()
                self.stats = st
                if callback and st:
                    try:
                        callback(st)
                    except Exception:
                        pass
                stop_evt.wait(self.interval)

        self._thread = threading.Thread(target=loop, args=(self._stop,), daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        self.stats = None


# =============================================================================
# Modelo de IA (carga, tile automatico, recuperacion ante falta de VRAM)
# =============================================================================
class ModelManager:
    def __init__(self, device, status_cb):
        self.device = device
        self.status_cb = status_cb
        self.upsampler = None
        self.key = None
        self.tile = 0
        self.half = False
        self.lock = threading.Lock()

    def _build(self, path, key, half, tile):
        spec = MODEL_SPECS[key]
        net = key[1]
        if spec["arch"] == "srvgg":
            arch = SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=spec["convs"],
                                   upscale=net, act_type="prelu")
        else:
            arch = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=spec["blocks"],
                           num_grow_ch=32, scale=net)
        return RealESRGANer(scale=net, model_path=path, model=arch, tile=tile, tile_pad=16,
                            pre_pad=0, half=half, device=self.device)

    @staticmethod
    def _fp16_ok(up, net):
        """Si FP16 produce basura (NaN), la salida no conserva el brillo de la entrada."""
        g = np.tile(np.linspace(40, 215, 96, dtype=np.uint8), (96, 1))
        img = np.stack([g, g, g], axis=2)
        out, _ = up.enhance(img, outscale=net)
        return abs(float(out.mean()) - float(img.mean())) < 30

    def ensure(self, profile, scale):
        with self.lock:
            key = choose_model_key(profile, scale)
            if self.upsampler is not None and key == self.key:
                return key
            spec = MODEL_SPECS[key]
            net = key[1]
            self.status_cb(f"Cargando perfil AI ({key[0]}, x{net}) en VRAM...")
            path = local_model_path(spec["file"])
            if path is None:
                if getattr(sys, "frozen", False):
                    raise FileNotFoundError(
                        f"No se encontró el modelo '{spec['file']}'.\n"
                        f"Cópialo a la carpeta 'weights' junto al .exe (o dentro de _internal\\weights).\n"
                        f"Descarga: {spec['url']}")
                path = spec["url"]  # modo desarrollo: se descarga una vez

            self.upsampler = None
            cuda = self.device.type == "cuda"
            if cuda:
                torch.cuda.empty_cache()
                free = torch.cuda.mem_get_info()[0]
            else:
                free = 0
            half = cuda
            tile = pick_tile(free, half) if cuda else 200

            up = self._build(path, key, half, tile)
            if half and not self._fp16_ok(up, net):
                half = False
                tile = pick_tile(free, half)
                up = self._build(path, key, half, tile)
            self.upsampler, self.key, self.tile, self.half = up, key, tile, half
            return key

    def enhance(self, frame, out_w, out_h):
        outscale = out_w / frame.shape[1]
        attempts = 0
        while True:
            try:
                out, _ = self.upsampler.enhance(frame, outscale=outscale)
                break
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    attempts += 1
                    if self.tile <= 128 or attempts > 6:
                        raise RuntimeError(
                            "La GPU se quedó sin memoria (VRAM) incluso con el tile mínimo. "
                            "Cierra otros programas que usen la GPU o elige una resolución menor.")
                    self.tile = max(128, int(self.tile * 0.7))
                    self.upsampler.tile_size = self.tile
                    if self.device.type == "cuda":
                        torch.cuda.empty_cache()
                    self.status_cb(f"Poca VRAM: reduciendo tile a {self.tile}px y reintentando...")
                    continue
                raise
        if out.shape[1] != out_w or out.shape[0] != out_h:
            out = cv2.resize(out, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)
        return out


# =============================================================================
# Trabajo de render (hilos: lectura FFmpeg -> GPU -> post-proceso -> escritura FFmpeg)
# =============================================================================
class JobCancelled(Exception):
    pass


POWER_PAUSE = {"Eco": 0.6, "Equilibrado": 0.15, "Máximo": 0.0}


class RenderJob:
    def __init__(self, ffmpeg, input_path, output_path, in_w, in_h, fps, start_f, frames,
                 out_w, out_h, include_audio, denoise_level, intensity, sharp, stabilize, grain,
                 encoder_choice, quality, power_mode, temp_limit, enhancer, monitor=None,
                 on_progress=None, on_status=None, on_thumb=None):
        self.ffmpeg = ffmpeg
        self.input_path = input_path
        self.output_path = output_path
        self.in_w, self.in_h = in_w, in_h
        self.fps = fps
        self.start_f = start_f
        self.frames = frames
        self.out_w, self.out_h = out_w, out_h
        self.include_audio = include_audio
        self.denoise_level = denoise_level
        self.intensity, self.sharp, self.stabilize, self.grain = intensity, sharp, stabilize, grain
        self.encoder_choice = encoder_choice
        self.quality = quality
        self.power_mode = power_mode
        self.temp_limit = temp_limit
        self.enhancer = enhancer
        self.monitor = monitor
        self.on_progress = on_progress or (lambda *a: None)
        self.on_status = on_status or (lambda *a: None)
        self.on_thumb = on_thumb or (lambda *a: None)
        self.abort = threading.Event()
        self.cancelled = False
        self.sample = None
        self.encoder_label = ""

    def cancel(self):
        self.cancelled = True
        self.abort.set()

    def _put(self, q, item):
        while not self.abort.is_set():
            try:
                q.put(item, timeout=0.2)
                return True
            except queue.Full:
                pass
        return False

    def _thermal_wait(self):
        mon = self.monitor
        if mon is None:
            return True
        resume = self.temp_limit - 7
        paused = False
        while not self.abort.is_set():
            st = mon.stats
            if not st or st.get("temp") is None or time.time() - st.get("ts", 0) > 10:
                break
            t = st["temp"]
            if (not paused and t < self.temp_limit) or (paused and t <= resume):
                break
            paused = True
            self.on_status(f"Pausa de seguridad: GPU a {t:.0f} °C. Reanuda al bajar de {resume:.0f} °C...")
            self.abort.wait(2.0)
        return not self.abort.is_set()

    def _kill(self, procs):
        for p in procs:
            try:
                if p and p.poll() is None:
                    p.kill()
            except Exception:
                pass

    def run(self):
        kind, vargs = pick_encoder(self.ffmpeg, self.encoder_choice, self.quality)
        self.encoder_label = ENCODER_LABELS[kind]

        fps_str = fps_to_str(self.fps)
        fps_val = float(Fraction(fps_str))
        start_s = self.start_f / fps_val
        dur_s = self.frames / fps_val

        in_m = color_params(self.in_w, self.in_h)[0]
        m, cs, prim, trc = color_params(self.out_w, self.out_h)
        flags = "flags=accurate_rnd+full_chroma_int+bicubic"

        dec_cmd = [self.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
                   "-ss", f"{start_s:.6f}", "-i", self.input_path, "-t", f"{dur_s:.6f}",
                   "-an", "-sn", "-dn",
                   "-vf", f"fps={fps_str},scale={self.in_w}:{self.in_h}:in_color_matrix={in_m}:in_range=auto:{flags},format=bgr24",
                   "-f", "rawvideo", "pipe:1"]

        enc_cmd = [self.ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-nostats",
                   "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{self.out_w}x{self.out_h}",
                   "-framerate", fps_str, "-i", "pipe:0"]
        if self.include_audio:
            enc_cmd += ["-ss", f"{start_s:.6f}", "-t", f"{dur_s:.6f}", "-i", self.input_path,
                        "-map", "0:v:0", "-map", "1:a:0?"]
        else:
            enc_cmd += ["-map", "0:v:0"]
        enc_cmd += ["-vf", f"scale=out_color_matrix={m}:out_range=tv:{flags},format=yuv420p"]
        enc_cmd += vargs
        enc_cmd += ["-colorspace", cs, "-color_primaries", prim, "-color_trc", trc, "-color_range", "tv"]
        if self.include_audio:
            enc_cmd += ["-c:a", "aac", "-b:a", "192k", "-shortest"]
        enc_cmd += ["-movflags", "+faststart", self.output_path]

        dn = DENOISE_LEVELS.get(self.denoise_level)
        post = PostProcessor(self.out_w, self.out_h, self.intensity, self.sharp, self.stabilize, self.grain)

        dec_err = tempfile.TemporaryFile()
        enc_err = tempfile.TemporaryFile()
        dec = enc = None
        errors = []
        counters = {"gpu": 0, "written": 0}
        t_start = time.time()
        frame_bytes = self.in_w * self.in_h * 3
        q_in = queue.Queue(maxsize=3)
        q_mid = queue.Queue(maxsize=2)
        q_out = queue.Queue(maxsize=3)

        def fail(e):
            errors.append(e)
            self.abort.set()

        try:
            dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, stderr=dec_err, stdin=subprocess.DEVNULL,
                                   creationflags=CREATE_NO_WINDOW, bufsize=frame_bytes)
            enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=enc_err,
                                   creationflags=CREATE_NO_WINDOW)

            def reader():
                try:
                    idx = 0
                    sample_idx = self.frames // 5
                    while not self.abort.is_set() and idx < self.frames:
                        buf = bytearray(frame_bytes)
                        mv = memoryview(buf)
                        got = 0
                        while got < frame_bytes:
                            n = dec.stdout.readinto(mv[got:])
                            if not n:
                                break
                            got += n
                        if got < frame_bytes:
                            break
                        frame = np.frombuffer(buf, dtype=np.uint8).reshape(self.in_h, self.in_w, 3)
                        raw = frame.copy() if idx == sample_idx else None
                        if dn:
                            frame = cv2.fastNlMeansDenoisingColored(frame, None, dn[0], dn[1], dn[2], dn[3])
                        if not self._put(q_in, (frame, raw)):
                            return
                        idx += 1
                except Exception as e:
                    fail(e)
                finally:
                    self._put(q_in, None)

            def poster():
                try:
                    n_thumb = 0
                    while True:
                        try:
                            item = q_mid.get(timeout=0.2)
                        except queue.Empty:
                            if self.abort.is_set():
                                return
                            continue
                        if item is None:
                            break
                        out, src, raw = item
                        res = post.apply(out, src) if post.active else out
                        if raw is not None:
                            base = cv2.resize(raw, (self.out_w, self.out_h), interpolation=cv2.INTER_CUBIC)
                            self.sample = (base, res.copy())
                        if n_thumb % 10 == 0:
                            s = min(960 / res.shape[1], 540 / res.shape[0], 1.0)
                            th = cv2.resize(res, (max(1, int(res.shape[1] * s)), max(1, int(res.shape[0] * s))),
                                            interpolation=cv2.INTER_AREA)
                            self.on_thumb(th)
                        n_thumb += 1
                        if not self._put(q_out, res):
                            return
                    self._put(q_out, None)
                except Exception as e:
                    fail(e)

            def writer():
                try:
                    while True:
                        try:
                            item = q_out.get(timeout=0.2)
                        except queue.Empty:
                            if self.abort.is_set():
                                return
                            continue
                        if item is None:
                            break
                        enc.stdin.write(np.ascontiguousarray(item).tobytes())
                        counters["written"] += 1
                    enc.stdin.close()
                except Exception as e:
                    fail(e)

            t_r = threading.Thread(target=reader, daemon=True)
            t_p = threading.Thread(target=poster, daemon=True)
            t_w = threading.Thread(target=writer, daemon=True)
            for t in (t_r, t_p, t_w):
                t.start()

            last_ui = 0.0
            pause_ratio = POWER_PAUSE.get(self.power_mode, 0.0)
            while not self.abort.is_set():
                try:
                    item = q_in.get(timeout=0.2)
                except queue.Empty:
                    continue
                if item is None:
                    break
                frame, raw = item
                if not self._thermal_wait():
                    break
                t0 = time.time()
                out = self.enhancer.enhance(frame, self.out_w, self.out_h)
                proc_dt = time.time() - t0
                if not self._put(q_mid, (out, frame, raw)):
                    break
                counters["gpu"] += 1
                done = counters["gpu"]
                now = time.time()
                if done == 1 or now - last_ui >= 0.25 or done == self.frames:
                    last_ui = now
                    elapsed = now - t_start
                    speed = done / max(1e-6, elapsed)
                    eta = (self.frames - done) / speed if speed > 0 else 0
                    self.on_progress(done, self.frames, speed, eta, elapsed)
                if pause_ratio > 0:
                    self.abort.wait(proc_dt * pause_ratio)

            if not self.abort.is_set():
                self._put(q_mid, None)
                t_p.join()
                t_w.join()
                if not self.abort.is_set():
                    try:
                        enc.wait(timeout=180)
                    except subprocess.TimeoutExpired:
                        enc.kill()
                        raise RuntimeError("FFmpeg tardó demasiado en cerrar el archivo de salida.")
            else:
                t_p.join(timeout=3)
                t_w.join(timeout=3)

            if self.abort.is_set():
                self._kill((dec, enc))
                try:
                    if os.path.exists(self.output_path):
                        os.remove(self.output_path)
                except Exception:
                    pass
                if errors:
                    detail = tail_of(enc_err) or tail_of(dec_err)
                    msg = str(errors[0])
                    if detail:
                        msg += f"\n\nDetalle de FFmpeg:\n{detail}"
                    raise RuntimeError(msg)
                raise JobCancelled()

            if dec.poll() is None:
                dec.kill()
            if counters["gpu"] == 0:
                raise RuntimeError(f"No se pudo decodificar ningún fotograma del video.\n{tail_of(dec_err)}")
            if enc.returncode != 0:
                raise RuntimeError(f"FFmpeg no pudo escribir el video de salida.\n{tail_of(enc_err)}")

            return {"frames": counters["written"], "elapsed": time.time() - t_start,
                    "encoder": self.encoder_label, "sample": self.sample, "output": self.output_path}
        except BaseException:
            self.abort.set()
            self._kill((dec, enc))
            try:
                if os.path.exists(self.output_path):
                    os.remove(self.output_path)
            except Exception:
                pass
            raise
        finally:
            self.abort.set()
            self._kill((dec, enc))
            dec_err.close()
            enc_err.close()


# =============================================================================
# Widgets propios
# =============================================================================
class ToolTip:
    def __init__(self, widget, text, delay=650):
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
            x = self.widget.winfo_rootx() + 18
            y = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
            self._tip = tk.Toplevel(self.widget)
            self._tip.wm_overrideredirect(True)
            self._tip.wm_geometry(f"+{x}+{y}")
            tk.Label(self._tip, text=self.text, justify="left", background="#0b0e12", foreground=C_TEXT,
                     relief="solid", borderwidth=1, wraplength=330, padx=9, pady=6,
                     font=(FONT_FAMILY, 9)).pack()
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


class PreviewPane(tk.Canvas):
    """Vista previa que se ajusta sola al espacio disponible."""

    def __init__(self, parent, placeholder="", **kw):
        super().__init__(parent, bg=C_PREVIEW, highlightthickness=0, bd=0, width=180, height=120, **kw)
        self.placeholder = placeholder
        self.img_bgr = None
        self.caption = ""
        self._photo = None
        self._job = None
        self.bind("<Configure>", self._on_conf)

    def _on_conf(self, _e=None):
        if self._job:
            try:
                self.after_cancel(self._job)
            except Exception:
                pass
        self._job = self.after(60, self._draw)

    def show(self, frame, caption=""):
        self.img_bgr = frame
        self.caption = caption
        self._draw()

    def clear(self, text=None):
        self.img_bgr = None
        if text is not None:
            self.placeholder = text
        self._draw()

    def _draw(self):
        self._job = None
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        if w < 12 or h < 12:
            return
        if self.img_bgr is None:
            self.create_text(w // 2, h // 2, text=self.placeholder, fill=C_DIM, font=(FONT_FAMILY, 11),
                             width=max(60, w - 30), justify="center")
            return
        fh, fw = self.img_bgr.shape[:2]
        s = min((w - 8) / fw, (h - 8) / fh, 2.0)
        dw, dh = max(1, int(fw * s)), max(1, int(fh * s))
        img = cv2.resize(self.img_bgr, (dw, dh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        self._photo = tk.PhotoImage(data=png_b64(img))
        self.create_image(w // 2, h // 2, image=self._photo)
        if self.caption:
            self.create_text(w // 2 - dw // 2 + 8, h // 2 + dh // 2 - 8, text=self.caption, anchor="sw",
                             fill=C_TEXT, font=(FONT_FAMILY, 9, "bold"))


class Collapsible(ctk.CTkFrame):
    """Seccion con cabecera que se puede plegar/desplegar."""

    def __init__(self, parent, title, expanded=True, on_toggle=None):
        super().__init__(parent, fg_color=C_CARD, corner_radius=10)
        self._title = title
        self.expanded = bool(expanded)
        self._cb = on_toggle
        self.header = ctk.CTkButton(self, text="", anchor="w", height=34, fg_color="transparent",
                                    hover_color=C_CARD2, text_color=C_TEXT, font=F(13, True),
                                    corner_radius=8, command=self.toggle)
        self.header.pack(fill="x", padx=6, pady=(6, 2))
        self.body = ctk.CTkFrame(self, fg_color="transparent")
        self._apply()

    def _apply(self):
        arrow = "▼" if self.expanded else "▶"
        self.header.configure(text=f"{arrow}   {self._title}")
        if self.expanded:
            self.body.pack(fill="x", padx=10, pady=(0, 10))
        else:
            self.body.pack_forget()

    def toggle(self):
        self.expanded = not self.expanded
        self._apply()
        if self._cb:
            self._cb(self._title, self.expanded)


class GpuPanel(ctk.CTkFrame):
    """Monitor de GPU siempre visible: temperatura, uso, VRAM y consumo."""

    def __init__(self, parent, limit_getter):
        super().__init__(parent, fg_color=C_CARD, corner_radius=10)
        self.limit_getter = limit_getter
        head = ctk.CTkFrame(self, fg_color="transparent")
        head.pack(fill="x", padx=12, pady=(8, 0))
        ctk.CTkLabel(head, text="MONITOR DE GPU", font=F(11, True), text_color=C_DIM).pack(side="left")
        self.lbl_state = ctk.CTkLabel(head, text="En reposo", font=F(11, True), text_color=C_DIM)
        self.lbl_state.pack(side="right")
        self.lbl_name = ctk.CTkLabel(head, text="", font=F(11), text_color=C_DIM)
        self.lbl_name.pack(side="right", padx=14)
        grid = ctk.CTkFrame(self, fg_color="transparent")
        grid.pack(fill="x", padx=8, pady=(2, 10))
        self.cells = {}
        for i, (key, title) in enumerate((("temp", "Temperatura"), ("util", "Uso de GPU"),
                                          ("vram", "Memoria (VRAM)"), ("power", "Consumo"))):
            grid.grid_columnconfigure(i, weight=1)
            cell = ctk.CTkFrame(grid, fg_color="transparent")
            cell.grid(row=0, column=i, sticky="ew", padx=6)
            ctk.CTkLabel(cell, text=title, font=F(11), text_color=C_DIM, anchor="w").pack(fill="x")
            val = ctk.CTkLabel(cell, text="--", font=F(18, True), text_color=C_TEXT, anchor="w")
            val.pack(fill="x")
            bar = ctk.CTkProgressBar(cell, height=8, progress_color=C_ACCENT, fg_color=C_CARD2)
            bar.pack(fill="x", pady=(2, 0))
            bar.set(0)
            self.cells[key] = (val, bar)

    def set_state(self, text, color=C_DIM):
        self.lbl_state.configure(text=text, text_color=color)

    def set_unavailable(self, msg):
        self.lbl_name.configure(text=msg)
        for val, bar in self.cells.values():
            val.configure(text="--", text_color=C_DIM)
            bar.set(0)

    def _put(self, key, text, frac, color):
        val, bar = self.cells[key]
        val.configure(text=text, text_color=C_TEXT)
        bar.set(max(0.0, min(1.0, frac)))
        bar.configure(progress_color=color)

    def update_stats(self, st):
        if not st:
            return
        self.lbl_name.configure(text=str(st.get("name", "")))
        t = st.get("temp")
        if t is not None:
            lim = float(self.limit_getter())
            color = C_OK if t < lim - 12 else (C_WARN if t < lim else C_BAD)
            self._put("temp", f"{t:.0f} °C", t / 100.0, color)
        u = st.get("util")
        if u is not None:
            self._put("util", f"{u:.0f} %", u / 100.0, C_ACCENT)
        mu, mt = st.get("mem_used"), st.get("mem_total")
        if mu is not None and mt:
            frac = mu / mt
            color = C_OK if frac < 0.75 else (C_WARN if frac < 0.92 else C_BAD)
            self._put("vram", f"{mu / 1024:.1f} / {mt / 1024:.1f} GB", frac, color)
        p, pl = st.get("power"), st.get("power_limit")
        if p is not None:
            frac = p / pl if pl else min(1.0, p / 200.0)
            txt = f"{p:.0f} W" + (f" / {pl:.0f}" if pl else "")
            self._put("power", txt, frac, C_BLUE)


class TimelineCanvas(tk.Canvas):
    """Timeline profesional: regla, tira de miniaturas, forma de onda, rango IN/OUT y cabezal."""

    def __init__(self, parent, on_seek=None, on_marks=None, **kw):
        super().__init__(parent, bg=C_TL_BG, highlightthickness=0, bd=0, **kw)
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
        self.ruler_h = int(28 * k)
        self.video_h = int(62 * k)
        self.audio_h = int(74 * k)
        self.range_h = int(20 * k)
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
        self.create_rectangle(0, 0, width, self.ruler_h, fill="#141922", outline="", tags="static")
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
            self.create_text(x + 4, int(6 * k), text=fmt_time(t, decimals), anchor="nw", fill=C_DIM,
                             font=(FONT_FAMILY, 8), tags="static")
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
        self.create_rectangle(0, 0, W, H, fill=C_TL_BG, outline="", tags="static")
        self._draw_ruler(W)

        # pista de video con miniaturas
        yv = self.y_video
        self.create_rectangle(pad, yv, W - pad, yv + self.video_h, fill=C_TL_TRACK, outline=C_LINE, tags="static")
        th, tw, count = self._thumb_params()
        slot = (self.ve - self.vs) / count
        for i, f in enumerate(self._slot_frames()):
            img = self._get_thumb(f)
            if img is not None:
                cx = (self.x_of(self.vs + i * slot) + self.x_of(self.vs + (i + 1) * slot)) / 2
                self.create_image(cx, yv + self.video_h / 2, image=img, tags="static")
        self.create_text(pad + 6, yv + 4, text="VIDEO", anchor="nw", fill=C_TEXT, font=(FONT_FAMILY, 8, "bold"),
                         tags="static")

        # pista de audio con forma de onda
        ya = self.y_audio
        self.create_rectangle(pad, ya, W - pad, ya + self.audio_h, fill=C_TL_TRACK, outline=C_LINE, tags="static")
        mid = ya + self.audio_h / 2
        if self.audio_state == "ok" and self.audio is not None:
            n = max(2, int(self._tw() / 2))
            peaks = self.audio.columns(self.vs / self.fps, self.ve / self.fps, n)
            amp = self.audio_h / 2 - 4 * k
            xs = np.linspace(pad, pad + self._tw(), n)
            h = np.maximum(peaks * amp, 1.0)
            self._wave = (xs, h, mid)
            pts = np.concatenate([np.column_stack([xs, mid - h]), np.column_stack([xs[::-1], mid + h[::-1]])])
            self.create_polygon(pts.ravel().tolist(), fill=C_WAVE_DIM, outline=C_WAVE_DIM, tags="static")
        elif self.audio_state == "loading":
            self.create_text(W / 2, mid, text="Analizando audio...", fill=C_DIM, font=(FONT_FAMILY, 9),
                             tags="static")
        else:
            self.create_text(W / 2, mid, text="Este video no tiene pista de audio", fill=C_DIM,
                             font=(FONT_FAMILY, 9), tags="static")
        self.create_line(pad, mid, W - pad, mid, fill="#2a3340", tags="static")
        self.create_text(pad + 6, ya + 4, text="AUDIO", anchor="nw", fill=C_TEXT, font=(FONT_FAMILY, 8, "bold"),
                         tags="static")

        # franja de rango
        yr = self.y_range
        self.create_rectangle(pad, yr, W - pad, yr + self.range_h, fill=C_RANGE_OUT, outline=C_LINE, tags="static")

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
            self.create_rectangle(x0, self.y_range, x1, self.y_range + self.range_h, fill=C_RANGE_IN, outline="",
                                  tags="dyn")
            if self._wave is not None:
                xs, h, mid = self._wave
                sel = (xs >= x0) & (xs <= x1)
                if int(sel.sum()) >= 2:
                    xs_s, h_s = xs[sel], h[sel]
                    pts = np.concatenate([np.column_stack([xs_s, mid - h_s]),
                                          np.column_stack([xs_s[::-1], mid + h_s[::-1]])])
                    self.create_polygon(pts.ravel().tolist(), fill=C_WAVE, outline=C_WAVE, tags="dyn")
        self.create_text((x0 + x1) / 2 if x1 > x0 else left, self.y_range + self.range_h / 2,
                         text=f"RECORTE  {fmt_time((self.mark_out - self.mark_in) / self.fps, 1)}" if x1 - x0 > 110 * k else "",
                         fill="#d7fffa", font=(FONT_FAMILY, 8, "bold"), tags="dyn")

        # marcadores IN / OUT
        fw, fh = int(36 * k), int(17 * k)
        for name, x, color in (("in", xi, C_IN), ("out", xo, C_OUT)):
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
                             font=(FONT_FAMILY, 8, "bold"), tags="dyn")
            hy = self.y_range + self.range_h / 2
            self.create_rectangle(x - int(3 * k), hy - int(8 * k), x + int(3 * k), hy + int(8 * k), fill=color,
                                  outline="", tags="dyn")
            if sel:
                t_f = self.mark_in if name == "in" else self.mark_out
                lbl = fmt_time(t_f / self.fps, 2)
                tx = fx1 + 5 if name == "in" else fx0 - 5
                self.create_text(tx, int(3 * k) + fh / 2, text=lbl, anchor="w" if name == "in" else "e",
                                 fill=color, font=(FONT_FAMILY, 9, "bold"), tags="dyn")

        # cabezal
        if left - 2 <= xp <= right + 2:
            sel = self.selected == "playhead"
            self.create_line(xp, 0, xp, bottom, fill=C_PLAY, width=3 if sel else 2, tags="dyn")
            tri = int(7 * k)
            self.create_polygon(xp - tri, 0, xp + tri, 0, xp, int(12 * k), fill=C_PLAY, outline="", tags="dyn")
            if sel:
                lbl = fmt_time(self.playhead / self.fps, 2)
                bx = xp + 10
                self.create_rectangle(bx - 3, self.ruler_h + 2, bx + int(66 * k), self.ruler_h + int(18 * k),
                                      fill="#0b0e12", outline=C_PLAY, tags="dyn")
                self.create_text(bx + 2, self.ruler_h + int(10 * k), text=lbl, anchor="w", fill=C_PLAY,
                                 font=(FONT_FAMILY, 8, "bold"), tags="dyn")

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


class ComparisonWindow(ctk.CTkToplevel):
    """Original estirado vs IA a resolucion real de salida, con zoom 100%."""

    def __init__(self, parent, base_img, ai_img):
        super().__init__(parent)
        self.title("Comparador de calidad - Original estirado vs IA")
        self.geometry("1040x740")
        self.minsize(760, 560)
        self.configure(fg_color=C_BG)
        self.base, self.ai = base_img, ai_img
        self.ih, self.iw = ai_img.shape[:2]
        self.cx, self.cy = self.iw // 2, self.ih // 2
        self.ratio = 0.5
        self._photo = None
        self._drag = None
        self._ox = 0
        self._dw = 1
        self._job = None
        self.var_zoom = ctk.BooleanVar(value=False)

        ctk.CTkLabel(self, text=f"Comparación a resolución real de salida  ({self.iw} x {self.ih})",
                     font=F(15, True), text_color=C_TEXT).pack(pady=(12, 0))
        ctk.CTkLabel(self, text="Izquierda: original estirado (bicúbico, lo que haría un editor normal)   |   Derecha: IA",
                     font=F(11), text_color=C_DIM).pack(pady=(0, 6))
        self.cv = tk.Canvas(self, bg=C_PREVIEW, highlightthickness=0, bd=0)
        self.cv.pack(fill="both", expand=True, padx=14, pady=4)
        self.cv.bind("<Configure>", self._on_conf)
        self.cv.bind("<ButtonPress-1>", self._on_press)
        self.cv.bind("<B1-Motion>", self._on_drag)

        ctrl = ctk.CTkFrame(self, fg_color="transparent")
        ctrl.pack(fill="x", padx=20, pady=(2, 12))
        self.slider = ctk.CTkSlider(ctrl, from_=0.0, to=1.0, number_of_steps=400, command=self.on_slider,
                                    progress_color=C_ACCENT, button_color=C_ACCENT, button_hover_color=C_ACCENT_H)
        self.slider.pack(side="left", fill="x", expand=True, padx=(0, 16))
        self.slider.set(0.5)
        ctk.CTkCheckBox(ctrl, text="Zoom 100% (arrastra para moverte)", variable=self.var_zoom, font=F(12),
                        fg_color=C_ACCENT, hover_color=C_ACCENT_H, command=self.refresh).pack(side="right")
        self.after(150, self.lift)

    def _on_conf(self, _e=None):
        if self._job:
            try:
                self.after_cancel(self._job)
            except Exception:
                pass
        self._job = self.after(50, self.refresh)

    def on_slider(self, value):
        self.ratio = float(value)
        self.refresh()

    def _on_press(self, e):
        self._drag = (e.x, e.y)
        if not self.var_zoom.get():
            self.ratio = min(1.0, max(0.0, (e.x - self._ox) / max(1, self._dw)))
            self.slider.set(self.ratio)
            self.refresh()

    def _on_drag(self, e):
        if self._drag is None:
            return
        if self.var_zoom.get():
            self.cx -= e.x - self._drag[0]
            self.cy -= e.y - self._drag[1]
            self._drag = (e.x, e.y)
        else:
            self.ratio = min(1.0, max(0.0, (e.x - self._ox) / max(1, self._dw)))
            self.slider.set(self.ratio)
        self.refresh()

    def refresh(self):
        self._job = None
        cw, ch = self.cv.winfo_width(), self.cv.winfo_height()
        if cw < 40 or ch < 40:
            return
        if not self.var_zoom.get():
            s = min(cw / self.iw, ch / self.ih, 1.0)
            dw, dh = max(1, int(self.iw * s)), max(1, int(self.ih * s))
            a = cv2.resize(self.base, (dw, dh), interpolation=cv2.INTER_AREA)
            b = cv2.resize(self.ai, (dw, dh), interpolation=cv2.INTER_AREA)
        else:
            dw, dh = min(cw, self.iw), min(ch, self.ih)
            x0 = int(min(max(self.cx - dw // 2, 0), self.iw - dw))
            y0 = int(min(max(self.cy - dh // 2, 0), self.ih - dh))
            self.cx, self.cy = x0 + dw // 2, y0 + dh // 2
            a = self.base[y0:y0 + dh, x0:x0 + dw].copy()
            b = self.ai[y0:y0 + dh, x0:x0 + dw].copy()
        sx = int(dw * self.ratio)
        comp = a.copy()
        comp[:, sx:] = b[:, sx:]
        cv2.line(comp, (sx, 0), (sx, dh), (170, 184, 20), 2)
        for text, pos in (("ORIGINAL (estirado)", (10, 24)), ("IA", (max(10, dw - 44), 24))):
            cv2.putText(comp, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(comp, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        self._photo = tk.PhotoImage(data=png_b64(comp))
        self.cv.delete("all")
        self.cv.create_image(cw // 2, ch // 2, image=self._photo)
        self._ox, self._dw = cw // 2 - dw // 2, dw


# =============================================================================
# Diagnostico (para pedir ayuda o probar en otras PCs)
# =============================================================================
def build_diagnostics(models):
    L = [f"RTX AI Video Enhancer Pro v{APP_VERSION}", time.strftime("Fecha: %Y-%m-%d %H:%M:%S"),
         f"Sistema: {platform.platform()}",
         f"Python: {sys.version.split()[0]}  (compilado: {bool(getattr(sys, 'frozen', False))})"]
    try:
        L.append(f"PyTorch: {torch.__version__}  |  CUDA runtime: {torch.version.cuda}")
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            L.append(f"GPU: {p.name}  |  VRAM: {p.total_memory / 1024 ** 3:.1f} GB  |  Capacidad: {p.major}.{p.minor}")
            L.append(f"Arquitecturas soportadas por este PyTorch: {torch.cuda.get_arch_list()}")
        else:
            L.append("GPU: CUDA no disponible")
    except Exception as e:
        L.append(f"GPU: error al consultar ({e})")
    mon = GpuMonitor()
    st = mon.query()
    L.append(f"nvidia-smi: {mon.exe or 'no encontrado'}")
    if st:
        L.append(f"Driver NVIDIA: {st.get('driver')}  |  Temp: {st.get('temp')} C  |  VRAM usada: {st.get('mem_used')} MB")
    ff = find_ffmpeg()
    L.append(f"FFmpeg: {ff or 'no encontrado'}")
    if ff:
        try:
            r = subprocess.run([ff, "-version"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                               stdin=subprocess.DEVNULL, creationflags=CREATE_NO_WINDOW, timeout=10, text=True)
            L.append("  " + (r.stdout.splitlines() or [""])[0])
        except Exception:
            pass
        for kind in ("h264_nvenc", "hevc_nvenc", "libx264"):
            L.append(f"  Codificador {kind}: {'OK' if test_encoder(ff, encoder_args(kind, 'Alta')) else 'no disponible'}")
    for key, spec in MODEL_SPECS.items():
        L.append(f"Modelo {spec['file']}: {'presente' if local_model_path(spec['file']) else 'falta'}")
    if models is not None and models.upsampler is not None:
        L.append(f"Modelo cargado: {models.key}  |  FP16: {models.half}  |  Tile: {models.tile}")
    return "\n".join(L)


# =============================================================================
# Aplicacion
# =============================================================================
class RTXVideoUpscalerApp(ctk.CTk):
    TAB_RENDER = "Render"
    TAB_TIMELINE = "Timeline"
    TAB_ADVANCED = "Avanzado"

    def __init__(self):
        super().__init__()
        self.title(f"RTX AI Video Enhancer Pro (Studio Suite v{APP_VERSION})")
        self.configure(fg_color=C_BG)
        self._fit_window()

        self.cfg = load_settings()
        self.cuda = torch.cuda.is_available()
        self.device = torch.device("cuda" if self.cuda else "cpu")
        self.gpu_name = torch.cuda.get_device_name(0) if self.cuda else ""
        self.models = ModelManager(self.device, self.set_status)
        self.monitor = GpuMonitor(self.gpu_name)

        self.job = None
        self.is_processing = False
        self.busy_preview = False
        self.input_path = ""
        self.output_dir = ""
        self.total_video_frames = 0
        self.video_fps = 30.0
        self.video_w = 0
        self.video_h = 0
        self.frame_in = 0
        self.frame_out = 0
        self.cmp_pair = None
        self._scrub_cap = None
        self._tl_prev_job = None
        self._wave_token = 0
        self._locked = []
        self._playing = False
        self._play_cap = None
        self._play_job = None
        self._play_pos = 0
        self._play_t0 = 0.0
        self._play_f0 = 0

        self.build_ui()
        self.apply_settings(self.cfg)
        self.refresh_output_info()
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self._bind_keys()
        if self.cfg["idle_monitor"] and self.monitor.exe:
            self.monitor.interval = 3.0
            self.monitor.start(self._on_stats)
        elif not self.monitor.exe:
            self.gpu_panel.set_unavailable("nvidia-smi no encontrado (monitor no disponible)")

    def _fit_window(self):
        try:
            scale = max(1.0, self.winfo_fpixels("1i") / 96.0)
            sw, sh = self.winfo_screenwidth() / scale, self.winfo_screenheight() / scale
        except Exception:
            sw, sh = 1366, 768
        w, h = int(min(1320, sw - 60)), int(min(900, sh - 110))
        self.geometry(f"{w}x{h}+{int(max(0, (sw - w) / 2))}+{int(max(0, (sh - h) / 2 - 20))}")
        self.minsize(int(min(1080, w)), int(min(680, h)))

    # ------------------------------------------------------------------ UI base
    def btn(self, parent, text, command, kind="secondary", width=None, height=32):
        colors = {"primary": (C_ACCENT, C_ACCENT_H), "secondary": (C_BTN, C_BTN_H), "blue": (C_BLUE, C_BLUE_H),
                  "danger": (C_RED, C_RED_H), "ghost": ("transparent", C_CARD2)}[kind]
        kw = {"width": width} if width else {}
        return ctk.CTkButton(parent, text=text, command=command, fg_color=colors[0], hover_color=colors[1],
                             text_color=C_TEXT, font=F(12, kind == "primary"), height=height, corner_radius=8, **kw)

    def seg(self, parent, values, command=None):
        return ctk.CTkSegmentedButton(parent, values=values, command=command, font=F(11),
                                      selected_color=C_ACCENT, selected_hover_color=C_ACCENT_H,
                                      unselected_color=C_CARD2, unselected_hover_color=C_BTN_H,
                                      fg_color=C_CARD2, text_color=C_TEXT)

    def slider(self, parent, from_, to, steps, command):
        return ctk.CTkSlider(parent, from_=from_, to=to, number_of_steps=steps, command=command,
                             progress_color=C_ACCENT, button_color=C_ACCENT, button_hover_color=C_ACCENT_H)

    def check(self, parent, text, variable):
        return ctk.CTkCheckBox(parent, text=text, variable=variable, font=F(12), fg_color=C_ACCENT,
                               hover_color=C_ACCENT_H, text_color=C_TEXT)

    def tip(self, widget, text):
        ToolTip(widget, text)

    def card(self, parent, title):
        card = ctk.CTkFrame(parent, fg_color=C_CARD, corner_radius=10)
        ctk.CTkLabel(card, text=title, font=F(13, True), text_color=C_TEXT).grid(
            row=0, column=0, columnspan=3, sticky="w", padx=14, pady=(10, 4))
        return card

    def build_ui(self):
        top = ctk.CTkFrame(self, fg_color=C_PANEL, corner_radius=0, height=50)
        top.pack(fill="x", side="top")
        top.pack_propagate(False)
        ctk.CTkLabel(top, text="RTX AI VIDEO ENHANCER PRO", font=F(17, True), text_color=C_TEXT).pack(
            side="left", padx=(18, 8))
        ctk.CTkLabel(top, text=f"v{APP_VERSION}", font=F(11, True), text_color="#0b0e12", fg_color=C_ACCENT,
                     corner_radius=6, width=40, height=20).pack(side="left", padx=4)
        self.btn(top, "Acerca de", self.show_about, "ghost", width=84, height=28).pack(side="left", padx=12)
        if self.cuda:
            vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            gpu_text, gpu_color = f"{self.gpu_name}  ·  {vram:.0f} GB", C_ACCENT
        else:
            gpu_text, gpu_color = "No se detectó GPU NVIDIA con CUDA", C_BAD
        ctk.CTkLabel(top, text=gpu_text, font=F(12, True), text_color=gpu_color).pack(side="right", padx=18)

        self.build_bottom()

        self.tabview = ctk.CTkTabview(
            self, fg_color=C_PANEL, corner_radius=12, text_color=C_TEXT,
            segmented_button_fg_color=C_CARD, segmented_button_selected_color=C_ACCENT,
            segmented_button_selected_hover_color=C_ACCENT_H, segmented_button_unselected_color=C_CARD,
            segmented_button_unselected_hover_color=C_CARD2)
        self.tabview.pack(fill="both", expand=True, padx=12, pady=(8, 4))
        self.tab_render = self.tabview.add(self.TAB_RENDER)
        self.tab_timeline = self.tabview.add(self.TAB_TIMELINE)
        self.tab_adv = self.tabview.add(self.TAB_ADVANCED)
        self.build_tab_render()
        self.build_tab_timeline()
        self.build_tab_advanced()

    def build_bottom(self):
        bottom = ctk.CTkFrame(self, fg_color=C_PANEL, corner_radius=12)
        bottom.pack(fill="x", side="bottom", padx=12, pady=(4, 12))
        self.progress_bar = ctk.CTkProgressBar(bottom, height=10, progress_color=C_ACCENT, fg_color=C_CARD2)
        self.progress_bar.pack(fill="x", padx=18, pady=(14, 8))
        self.progress_bar.set(0)
        stats = ctk.CTkFrame(bottom, fg_color="transparent")
        stats.pack(fill="x", padx=14)
        self.stat = {}
        for i, (key, title) in enumerate((("frame", "Fotograma"), ("speed", "Velocidad"),
                                          ("elapsed", "Transcurrido"), ("eta", "Restante"))):
            stats.grid_columnconfigure(i, weight=1)
            cell = ctk.CTkFrame(stats, fg_color="transparent")
            cell.grid(row=0, column=i, sticky="ew")
            ctk.CTkLabel(cell, text=title, font=F(10), text_color=C_DIM).pack()
            lbl = ctk.CTkLabel(cell, text="--", font=F(14, True), text_color=C_TEXT)
            lbl.pack()
            self.stat[key] = lbl
        self.lbl_status = ctk.CTkLabel(bottom, text="Estado: en espera", font=F(12), text_color=C_DIM)
        self.lbl_status.pack(pady=(6, 2))
        self.btn_process = self.btn(bottom, "REESCALAR Y MEJORAR VIDEO CON RTX", self.toggle_processing,
                                    "primary", height=44)
        self.btn_process.configure(font=F(14, True))
        self.btn_process.pack(fill="x", padx=18, pady=(4, 14))

    def _section_toggle(self, key):
        def cb(title, expanded):
            self.cfg[key] = expanded
        return cb

    def build_tab_render(self):
        tab = self.tab_render
        tab.grid_columnconfigure(1, weight=1)
        tab.grid_rowconfigure(0, weight=1)

        # ---- panel lateral (scroll) con secciones plegables
        self.sidebar = ctk.CTkScrollableFrame(tab, width=372, fg_color=C_PANEL, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="ns", padx=(0, 8), pady=0)

        sec1 = Collapsible(self.sidebar, "Resultado", self.cfg["sec_result"], self._section_toggle("sec_result"))
        sec1.pack(fill="x", pady=(0, 8))
        b = sec1.body
        b.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(b, text="Resolución", font=F(12), text_color=C_DIM).grid(row=0, column=0, sticky="w", pady=4)
        self.seg_target = self.seg(b, list(TARGETS.keys()), self.on_target_change)
        self.seg_target.grid(row=0, column=1, sticky="ew", padx=(10, 0), pady=4)
        self.tip(self.seg_target, "Resolución máxima de salida. Se conserva la proporción de tu video, "
                                  "así que no se deforma ni se recorta.")
        self.lbl_out_info = ctk.CTkLabel(b, text="", font=F(11), text_color=C_DIM, wraplength=330, justify="left",
                                         anchor="w")
        self.lbl_out_info.grid(row=1, column=0, columnspan=2, sticky="w", pady=(0, 6))
        ctk.CTkLabel(b, text="Perfil de IA", font=F(12), text_color=C_DIM).grid(row=2, column=0, sticky="w", pady=4)
        self.var_profile = ctk.StringVar(value=PROFILES[0])
        self.om_profile = ctk.CTkOptionMenu(b, values=PROFILES, variable=self.var_profile, font=F(12),
                                            fg_color=C_CARD2, button_color=C_BTN, button_hover_color=C_BTN_H,
                                            command=self.on_profile_change)
        self.om_profile.grid(row=2, column=1, sticky="ew", padx=(10, 0), pady=4)
        self.lbl_profile_help = ctk.CTkLabel(b, text="", font=F(11), text_color=C_DIM, wraplength=330,
                                             justify="left", anchor="w")
        self.lbl_profile_help.grid(row=3, column=0, columnspan=2, sticky="w", pady=(0, 6))
        self.var_audio = ctk.BooleanVar(value=True)
        self.var_test = ctk.BooleanVar(value=False)
        self.cb_audio = self.check(b, "Incluir audio", self.var_audio)
        self.cb_audio.grid(row=4, column=0, columnspan=2, sticky="w", pady=3)
        self.cb_test = self.check(b, "Modo prueba (solo 5 segundos)", self.var_test)
        self.cb_test.grid(row=5, column=0, columnspan=2, sticky="w", pady=3)
        actions = ctk.CTkFrame(b, fg_color="transparent")
        actions.grid(row=6, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        actions.grid_columnconfigure((0, 1), weight=1)
        self.btn_preview_frame = self.btn(actions, "Probar un fotograma", self.quick_preview, "blue")
        self.btn_preview_frame.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.btn_compare = self.btn(actions, "Ver comparación", self.open_comparison_window, "blue")
        self.btn_compare.configure(state="disabled")
        self.btn_compare.grid(row=0, column=1, sticky="ew", padx=(4, 0))

        sec2 = Collapsible(self.sidebar, "Calidad de imagen", self.cfg["sec_quality"],
                           self._section_toggle("sec_quality"))
        sec2.pack(fill="x", pady=(0, 8))
        q = sec2.body
        q.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(q, text="Preajuste", font=F(12), text_color=C_DIM).grid(row=0, column=0, sticky="w", pady=4)
        self.seg_preset = self.seg(q, ["Fiel", "Balance", "Detalle", "Manual"], self.on_preset_change)
        self.seg_preset.grid(row=0, column=1, sticky="ew", padx=(10, 0), pady=4)
        self.tip(self.seg_preset, "Fiel: respeta el original. Balance: recomendado. Detalle: más nitidez y textura. "
                                  "Manual: ajusta cada control.")
        ctk.CTkLabel(q, text="Limpiar compresión", font=F(12), text_color=C_DIM).grid(row=1, column=0, sticky="w", pady=4)
        self.seg_denoise = self.seg(q, ["Off", "Suave", "Medio"], lambda v: self.mark_manual())
        self.seg_denoise.grid(row=1, column=1, sticky="ew", padx=(10, 0), pady=4)
        self.tip(self.seg_denoise, "Quita bloques y ruido de compresión ANTES de reescalar, para que la IA no los "
                                   "amplíe. Más fuerte = más limpio pero menos textura fina.")
        self.sl_intensity, self.lbl_intensity = self._slider_row(q, 2, "Intensidad de IA", 60, 100, 40, "%")
        self.tip(self.sl_intensity, "100% = resultado puro de la IA. Valores menores mezclan con el original "
                                    "(más natural, menos 'plástico'; útil con texto e interfaces).")
        self.sl_sharp, self.lbl_sharp = self._slider_row(q, 3, "Nitidez", 0, 100, 100, "")
        self.tip(self.sl_sharp, "Realce de detalle fino después de la IA. Demasiado puede crear halos en los bordes.")
        ctk.CTkLabel(q, text="Estabilizar parpadeo", font=F(12), text_color=C_DIM).grid(row=4, column=0, sticky="w", pady=4)
        self.seg_stab = self.seg(q, ["Off", "Suave", "Medio"], lambda v: self.mark_manual())
        self.seg_stab.grid(row=4, column=1, sticky="ew", padx=(10, 0), pady=4)
        self.tip(self.seg_stab, "Reduce el brillo/parpadeo entre fotogramas en las zonas estáticas. "
                                "No afecta las zonas con movimiento.")
        self.sl_grain, self.lbl_grain = self._slider_row(q, 5, "Textura (grano)", 0, 100, 100, "")
        self.tip(self.sl_grain, "Grano fino muy suave que disimula el aspecto liso de la IA. 0 = desactivado.")

        sec3 = Collapsible(self.sidebar, "Rendimiento y seguridad", self.cfg["sec_perf"],
                           self._section_toggle("sec_perf"))
        sec3.pack(fill="x", pady=(0, 8))
        p = sec3.body
        p.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(p, text="Modo", font=F(12), text_color=C_DIM).grid(row=0, column=0, sticky="w", pady=4)
        self.seg_power = self.seg(p, list(POWER_PAUSE.keys()), self.on_power_change)
        self.seg_power.grid(row=0, column=1, sticky="ew", padx=(10, 0), pady=4)
        self.tip(self.seg_power, "Eco hace pausas cortas entre fotogramas: menos calor y ruido. "
                                 "Máximo usa la GPU sin descanso.")
        self.lbl_power_info = ctk.CTkLabel(p, text="", font=F(11), text_color=C_DIM, wraplength=330,
                                           justify="left", anchor="w")
        self.lbl_power_info.grid(row=1, column=0, columnspan=2, sticky="w", pady=(0, 6))
        ctk.CTkLabel(p, text="Límite de temperatura", font=F(12), text_color=C_DIM).grid(row=2, column=0, sticky="w", pady=4)
        tf = ctk.CTkFrame(p, fg_color="transparent")
        tf.grid(row=2, column=1, sticky="ew", padx=(10, 0), pady=4)
        tf.grid_columnconfigure(0, weight=1)
        self.slider_temp = self.slider(tf, 70, 90, 20, self.on_temp_change)
        self.slider_temp.grid(row=0, column=0, sticky="ew")
        self.lbl_temp = ctk.CTkLabel(tf, text="", font=F(12, True), text_color=C_TEXT, width=52)
        self.lbl_temp.grid(row=0, column=1, padx=(8, 0))
        self.tip(self.slider_temp, "Si la GPU llega a esta temperatura, el render se pausa solo y continúa cuando "
                                   "baja unos 7 °C.")
        self.lbl_safety = ctk.CTkLabel(p, text="", font=F(11), text_color=C_DIM, wraplength=330, justify="left",
                                       anchor="w")
        self.lbl_safety.grid(row=3, column=0, columnspan=2, sticky="w", pady=(2, 0))

        # ---- area principal
        main = ctk.CTkFrame(tab, fg_color="transparent")
        main.grid(row=0, column=1, sticky="nsew")
        main.grid_columnconfigure((0, 1), weight=1, uniform="pv")
        main.grid_rowconfigure(1, weight=1)

        bar = ctk.CTkFrame(main, fg_color="transparent")
        bar.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        self.btn_sidebar = self.btn(bar, "◀  Ocultar panel", self.toggle_sidebar, "secondary", width=130, height=28)
        self.btn_sidebar.pack(side="left")
        self.lbl_route = ctk.CTkLabel(bar, text="", font=F(12, True), text_color=C_DIM)
        self.lbl_route.pack(side="right", padx=6)

        for col, (title, attr, ph) in enumerate((("Entrada", "pane_in", "Carga un video para comenzar"),
                                                  ("Salida", "pane_out", "El resultado aparecerá aquí al renderizar"))):
            card = ctk.CTkFrame(main, fg_color=C_CARD, corner_radius=10)
            card.grid(row=1, column=col, sticky="nsew", padx=(0, 4) if col == 0 else (4, 0))
            card.grid_columnconfigure(0, weight=1)
            card.grid_rowconfigure(1, weight=1)
            ctk.CTkLabel(card, text=title, font=F(13, True), text_color=C_TEXT).grid(row=0, column=0, sticky="w",
                                                                                     padx=14, pady=(8, 4))
            pane = PreviewPane(card, placeholder=ph)
            pane.grid(row=1, column=0, sticky="nsew", padx=10, pady=2)
            setattr(self, attr, pane)
            foot = ctk.CTkFrame(card, fg_color="transparent")
            foot.grid(row=2, column=0, sticky="ew", padx=10, pady=(4, 8))
            foot.grid_columnconfigure(0, weight=1)
            if col == 0:
                self.lbl_file_info = ctk.CTkLabel(foot, text="Sin archivo seleccionado", font=F(11),
                                                  text_color=C_DIM, anchor="w")
                self.lbl_file_info.grid(row=0, column=0, sticky="ew")
                self.btn_select_video = self.btn(foot, "Seleccionar video", self.select_video, "primary", width=150)
                self.btn_select_video.grid(row=0, column=1, padx=(8, 0))
            else:
                self.lbl_dest_info = ctk.CTkLabel(foot, text="Destino: misma carpeta del video", font=F(11),
                                                  text_color=C_DIM, anchor="w")
                self.lbl_dest_info.grid(row=0, column=0, sticky="ew")
                self.btn_select_dest = self.btn(foot, "Elegir carpeta", self.select_export_dir, "secondary", width=150)
                self.btn_select_dest.grid(row=0, column=1, padx=(8, 0))

        self.gpu_panel = GpuPanel(main, lambda: self.slider_temp.get())
        self.gpu_panel.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(8, 0))

        self._locked += [self.seg_target, self.om_profile, self.cb_audio, self.cb_test, self.seg_preset,
                         self.seg_denoise, self.sl_intensity, self.sl_sharp, self.seg_stab, self.sl_grain,
                         self.seg_power, self.slider_temp, self.btn_select_video, self.btn_select_dest,
                         self.btn_preview_frame]

    def _slider_row(self, parent, row, title, lo, hi, steps, suffix):
        ctk.CTkLabel(parent, text=title, font=F(12), text_color=C_DIM).grid(row=row, column=0, sticky="w", pady=4)
        fr = ctk.CTkFrame(parent, fg_color="transparent")
        fr.grid(row=row, column=1, sticky="ew", padx=(10, 0), pady=4)
        fr.grid_columnconfigure(0, weight=1)
        lbl = ctk.CTkLabel(fr, text="", font=F(12, True), text_color=C_TEXT, width=46)
        sl = self.slider(fr, lo, hi, steps, lambda v, l=lbl, s=suffix: self._on_quality_slider(l, s, v))
        sl.grid(row=0, column=0, sticky="ew")
        lbl.grid(row=0, column=1, padx=(8, 0))
        return sl, lbl

    def _on_quality_slider(self, label, suffix, value):
        label.configure(text=f"{int(round(float(value)))}{suffix}")
        self.mark_manual()

    def build_tab_timeline(self):
        tab = self.tab_timeline
        tab.grid_columnconfigure(0, weight=3)
        tab.grid_columnconfigure(1, weight=2, minsize=520)
        tab.grid_rowconfigure(0, weight=1)

        # ---- izquierda: visor grande con transporte (estilo Premiere)
        viewer = ctk.CTkFrame(tab, fg_color=C_CARD, corner_radius=10)
        viewer.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        viewer.grid_columnconfigure(0, weight=1)
        viewer.grid_rowconfigure(1, weight=1)
        ctk.CTkLabel(viewer, text="Visor", font=F(13, True), text_color=C_TEXT).grid(
            row=0, column=0, sticky="w", padx=14, pady=(10, 2))
        self.pane_tl = PreviewPane(viewer, placeholder="Carga un video en la pestaña Render para usar el timeline")
        self.pane_tl.grid(row=1, column=0, sticky="nsew", padx=10, pady=4)
        self.lbl_tl_time = ctk.CTkLabel(viewer, text="--", font=F(13, True), text_color=C_PLAY)
        self.lbl_tl_time.grid(row=2, column=0, pady=(2, 4))
        trans = ctk.CTkFrame(viewer, fg_color="transparent")
        trans.grid(row=3, column=0, pady=(0, 12))
        self.btn_goto_in = self.btn(trans, "|◀ IN", self.goto_in, "secondary", width=64, height=30)
        self.btn_m1s = self.btn(trans, "-1 s", lambda: self.step_playhead(-self.video_fps), "secondary", width=52, height=30)
        self.btn_m1f = self.btn(trans, "◀ 1f", lambda: self.step_playhead(-1), "secondary", width=58, height=30)
        self.btn_play = self.btn(trans, "▶  Reproducir", self.toggle_play, "primary", width=130, height=30)
        self.btn_p1f = self.btn(trans, "1f ▶", lambda: self.step_playhead(1), "secondary", width=58, height=30)
        self.btn_p1s = self.btn(trans, "+1 s", lambda: self.step_playhead(self.video_fps), "secondary", width=52, height=30)
        self.btn_goto_out = self.btn(trans, "OUT ▶|", self.goto_out, "secondary", width=70, height=30)
        for w in (self.btn_goto_in, self.btn_m1s, self.btn_m1f, self.btn_play, self.btn_p1f, self.btn_p1s,
                  self.btn_goto_out):
            w.pack(side="left", padx=3)

        # ---- derecha: timeline y opciones
        right = ctk.CTkFrame(tab, fg_color="transparent")
        right.grid(row=0, column=1, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)

        tl_card = ctk.CTkFrame(right, fg_color=C_CARD, corner_radius=10)
        tl_card.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        tl_card.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(tl_card, text="Línea de tiempo", font=F(13, True), text_color=C_TEXT).grid(
            row=0, column=0, sticky="w", padx=14, pady=(10, 4))
        self.timeline = TimelineCanvas(tl_card, on_seek=self.on_tl_seek, on_marks=self.on_tl_marks)
        self.timeline.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 4))
        self.lbl_tl_hint = ctk.CTkLabel(
            tl_card, text="Clic: mover posición  ·  Arrastra las banderas IN / OUT\n"
                          "Rueda: zoom  ·  Shift+rueda o clic derecho: desplazar\n"
                          "Espacio: reproducir  ·  I / O: marcar  ·  Flechas: fotograma a fotograma",
            font=F(10), text_color=C_DIM, justify="left", anchor="w")
        self.lbl_tl_hint.grid(row=2, column=0, sticky="w", padx=14, pady=(0, 10))

        mk = self.card(right, "Recorte")
        mk.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        mk.grid_columnconfigure((0, 1), weight=1)
        self.btn_set_in = self.btn(mk, "Marcar IN   [ I ]", self.set_mark_in, "secondary", height=32)
        self.btn_set_in.configure(fg_color="#1f6f3f", hover_color="#18552f")
        self.btn_set_in.grid(row=1, column=0, sticky="ew", padx=(14, 4), pady=4)
        self.btn_set_out = self.btn(mk, "Marcar OUT   [ O ]", self.set_mark_out, "secondary", height=32)
        self.btn_set_out.configure(fg_color="#9a4a14", hover_color="#7a3a10")
        self.btn_set_out.grid(row=1, column=1, sticky="ew", padx=(4, 14), pady=4)
        self.btn_reset_trim = self.btn(mk, "Quitar recorte", self.reset_trim, "secondary", height=30)
        self.btn_reset_trim.grid(row=2, column=0, columnspan=2, sticky="ew", padx=14, pady=(2, 4))
        self.lbl_trim_summary = ctk.CTkLabel(mk, text="Recorte: completo", font=F(12, True), text_color=C_TEXT,
                                             wraplength=470, justify="left", anchor="w")
        self.lbl_trim_summary.grid(row=3, column=0, columnspan=2, sticky="w", padx=14, pady=(2, 10))

        zm = self.card(right, "Vista del timeline")
        zm.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        zm.grid_columnconfigure((0, 1, 2), weight=1)
        self.btn_zoom_out = self.btn(zm, "−  Alejar", lambda: self.timeline.zoom(1.5), "secondary", height=30)
        self.btn_zoom_in = self.btn(zm, "+  Acercar", lambda: self.timeline.zoom(0.67), "secondary", height=30)
        self.btn_fit = self.btn(zm, "Ajustar", lambda: self.timeline.fit(), "secondary", height=30)
        self.btn_zoom_out.grid(row=1, column=0, sticky="ew", padx=(14, 4), pady=(2, 10))
        self.btn_zoom_in.grid(row=1, column=1, sticky="ew", padx=4, pady=(2, 10))
        self.btn_fit.grid(row=1, column=2, sticky="ew", padx=(4, 14), pady=(2, 10))

        act = self.card(right, "Acciones")
        act.grid(row=3, column=0, sticky="ew")
        act.grid_columnconfigure(0, weight=1)
        self.btn_preview_frame2 = self.btn(act, "Probar este fotograma", self.quick_preview, "blue", height=34)
        self.btn_preview_frame2.grid(row=1, column=0, sticky="ew", padx=14, pady=4)
        self.btn_apply_trim = self.btn(act, "Aplicar recorte y volver a Render", self.apply_trim_and_switch,
                                       "primary", height=38)
        self.btn_apply_trim.grid(row=2, column=0, sticky="ew", padx=14, pady=(4, 12))

        self._locked += [self.btn_goto_in, self.btn_m1s, self.btn_m1f, self.btn_play, self.btn_p1f, self.btn_p1s,
                         self.btn_goto_out, self.btn_set_in, self.btn_set_out, self.btn_reset_trim,
                         self.btn_preview_frame2, self.btn_apply_trim, self.btn_zoom_out, self.btn_zoom_in,
                         self.btn_fit]

    def build_tab_advanced(self):
        scroll = ctk.CTkScrollableFrame(self.tab_adv, fg_color="transparent")
        scroll.pack(fill="both", expand=True)

        c1 = self.card(scroll, "Codificación del video de salida")
        c1.pack(fill="x", pady=(0, 8))
        c1.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(c1, text="Codificador", font=F(12), text_color=C_DIM).grid(row=1, column=0, sticky="w", padx=14, pady=4)
        self.var_encoder = ctk.StringVar(value=ENCODER_CHOICES[0])
        self.om_encoder = ctk.CTkOptionMenu(c1, values=ENCODER_CHOICES, variable=self.var_encoder, width=260,
                                            font=F(12), fg_color=C_CARD2, button_color=C_BTN, button_hover_color=C_BTN_H)
        self.om_encoder.grid(row=1, column=1, sticky="w", padx=8, pady=4)
        ctk.CTkLabel(c1, text="Calidad del archivo", font=F(12), text_color=C_DIM).grid(row=2, column=0, sticky="w", padx=14, pady=4)
        self.seg_quality = self.seg(c1, list(QUALITY_LEVELS.keys()))
        self.seg_quality.grid(row=2, column=1, sticky="w", padx=8, pady=4)
        ctk.CTkLabel(c1, text="Auto usa la codificación por hardware de tu RTX (NVENC) y, si no está disponible, cambia "
                              "sola a CPU. 'Máxima' genera archivos más grandes.", font=F(11), text_color=C_DIM,
                     wraplength=760, justify="left", anchor="w").grid(row=3, column=0, columnspan=3, sticky="w",
                                                                       padx=14, pady=(2, 10))

        c2 = self.card(scroll, "Comportamiento")
        c2.pack(fill="x", pady=8)
        self.var_keep_awake = ctk.BooleanVar(value=True)
        self.var_beep = ctk.BooleanVar(value=True)
        self.var_open_folder = ctk.BooleanVar(value=True)
        self.var_idle_monitor = ctk.BooleanVar(value=True)
        rows = ((self.var_keep_awake, "Evitar que Windows suspenda el equipo mientras renderiza"),
                (self.var_beep, "Avisar con un sonido al terminar"),
                (self.var_open_folder, "Ofrecer abrir la carpeta del resultado al terminar"),
                (self.var_idle_monitor, "Mostrar el monitor de GPU también en reposo (se aplica al reiniciar)"))
        for i, (var, text) in enumerate(rows):
            self.check(c2, text, var).grid(row=1 + i, column=0, sticky="w", padx=14, pady=3)
        ctk.CTkLabel(c2, text="", height=4).grid(row=6, column=0)

        c3 = self.card(scroll, "Herramientas")
        c3.pack(fill="x", pady=8)
        row = ctk.CTkFrame(c3, fg_color="transparent")
        row.grid(row=1, column=0, sticky="w", padx=12, pady=(0, 12))
        self.btn_diag = self.btn(row, "Copiar informe del sistema", self.copy_diagnostics, "blue", width=210)
        self.btn_diag.pack(side="left", padx=4)
        self.btn(row, "Abrir carpeta del registro", self.open_log_folder, "secondary", width=190).pack(side="left", padx=4)
        self.btn(row, "Restablecer ajustes", self.reset_settings, "secondary", width=160).pack(side="left", padx=4)
        ctk.CTkLabel(c3, text="El informe incluye tu GPU, driver, FFmpeg y modelos: útil para pedir ayuda o para comprobar "
                              "otra PC.", font=F(11), text_color=C_DIM, wraplength=760, justify="left",
                     anchor="w").grid(row=2, column=0, sticky="w", padx=14, pady=(0, 10))

        self._locked += [self.om_encoder, self.seg_quality]

    # ----------------------------------------------------------- ajustes
    def gather_settings(self):
        cfg = dict(self.cfg)
        cfg.update({
            "target": self.seg_target.get(), "profile": self.var_profile.get(),
            "audio": bool(self.var_audio.get()), "test_mode": bool(self.var_test.get()),
            "preset": self.seg_preset.get(), "denoise": self.seg_denoise.get(),
            "intensity": int(round(self.sl_intensity.get())), "sharp": int(round(self.sl_sharp.get())),
            "stabilize": self.seg_stab.get(), "grain": int(round(self.sl_grain.get())),
            "power": self.seg_power.get(), "temp_limit": int(round(self.slider_temp.get())),
            "encoder": self.var_encoder.get(), "quality": self.seg_quality.get(),
            "keep_awake": bool(self.var_keep_awake.get()), "beep": bool(self.var_beep.get()),
            "open_folder": bool(self.var_open_folder.get()), "idle_monitor": bool(self.var_idle_monitor.get()),
        })
        return cfg

    def apply_settings(self, cfg):
        self.seg_target.set(cfg["target"] if cfg["target"] in TARGETS else "4K")
        self.var_profile.set(cfg["profile"] if cfg["profile"] in PROFILES else PROFILES[0])
        self.var_audio.set(cfg["audio"])
        self.var_test.set(cfg["test_mode"])
        self.seg_preset.set(cfg["preset"] if cfg["preset"] in ("Fiel", "Balance", "Detalle", "Manual") else "Balance")
        self.seg_denoise.set(cfg["denoise"] if cfg["denoise"] in DENOISE_LEVELS else "Suave")
        self.sl_intensity.set(min(100, max(60, cfg["intensity"])))
        self.sl_sharp.set(min(100, max(0, cfg["sharp"])))
        self.seg_stab.set(cfg["stabilize"] if cfg["stabilize"] in STAB_PARAMS else "Suave")
        self.sl_grain.set(min(100, max(0, cfg["grain"])))
        self.seg_power.set(cfg["power"] if cfg["power"] in POWER_PAUSE else "Equilibrado")
        self.slider_temp.set(min(90, max(70, cfg["temp_limit"])))
        self.var_encoder.set(cfg["encoder"] if cfg["encoder"] in ENCODER_CHOICES else ENCODER_CHOICES[0])
        self.seg_quality.set(cfg["quality"] if cfg["quality"] in QUALITY_LEVELS else "Alta")
        self.var_keep_awake.set(cfg["keep_awake"])
        self.var_beep.set(cfg["beep"])
        self.var_open_folder.set(cfg["open_folder"])
        self.var_idle_monitor.set(cfg["idle_monitor"])
        self._sync_quality_labels()
        self.on_power_change(self.seg_power.get())
        self.on_temp_change(self.slider_temp.get())
        self.on_profile_change(self.var_profile.get())
        if not cfg.get("sidebar", True):
            self.toggle_sidebar()

    def _sync_quality_labels(self):
        self.lbl_intensity.configure(text=f"{int(round(self.sl_intensity.get()))}%")
        self.lbl_sharp.configure(text=f"{int(round(self.sl_sharp.get()))}")
        self.lbl_grain.configure(text=f"{int(round(self.sl_grain.get()))}")

    def reset_settings(self):
        self.apply_settings(dict(DEFAULT_SETTINGS))
        self.refresh_output_info()

    def on_preset_change(self, value):
        if value in PRESETS:
            p = PRESETS[value]
            self.seg_denoise.set(p["denoise"])
            self.sl_intensity.set(p["intensity"])
            self.sl_sharp.set(p["sharp"])
            self.seg_stab.set(p["stabilize"])
            self.sl_grain.set(p["grain"])
            self._sync_quality_labels()

    def mark_manual(self):
        self.seg_preset.set("Manual")

    def on_power_change(self, value):
        info = {
            "Eco": "Menos calor y ruido de ventiladores (render ~40% más lento).",
            "Equilibrado": "Recomendado en laptops (~13% más lento que Máximo).",
            "Máximo": "Sin pausas: la GPU trabaja al 100% todo el tiempo.",
        }
        self.lbl_power_info.configure(text=info.get(value, ""))
        mon = "activa" if self.monitor.exe else "no disponible (no se encontró nvidia-smi)"
        self.lbl_safety.configure(text=f"Protección de temperatura: {mon}. El tile se ajusta solo según tu VRAM.")

    def on_temp_change(self, value):
        self.lbl_temp.configure(text=f"{int(round(float(value)))} °C")

    def on_target_change(self, value):
        self.refresh_output_info()

    def on_profile_change(self, value):
        self.lbl_profile_help.configure(text=PROFILE_HELP.get(value, ""))
        self.refresh_output_info()

    def toggle_sidebar(self):
        if self.sidebar.winfo_ismapped():
            self.sidebar.grid_remove()
            self.btn_sidebar.configure(text="▶  Mostrar panel")
            self.cfg["sidebar"] = False
        else:
            self.sidebar.grid()
            self.btn_sidebar.configure(text="◀  Ocultar panel")
            self.cfg["sidebar"] = True

    def refresh_output_info(self):
        if not self.video_w:
            self.lbl_out_info.configure(text="Carga un video para ver la resolución exacta de salida.",
                                        text_color=C_DIM)
            self.lbl_route.configure(text="")
            return
        key = self.seg_target.get()
        ow, oh, scale = compute_output_size(self.video_w, self.video_h, key)
        profile = self.var_profile.get()
        if scale < 1.0:
            self.lbl_out_info.configure(
                text=f"Tu video ({self.video_w}x{self.video_h}) ya es más grande que {key}. Elige una resolución mayor.",
                text_color=C_WARN)
            self.lbl_route.configure(text=f"{self.video_w}x{self.video_h}", text_color=C_WARN)
            return
        net = choose_model_key(profile, scale)[1]
        if scale < 1.05:
            txt = f"Salida {ow}x{oh} (casi la misma resolución): mejora y limpieza con IA. Modelo x{net}."
        else:
            txt = f"Salida {ow}x{oh}  (x{scale:.2f}). Modelo x{net}."
        color = C_DIM
        miss = missing_model_file(profile, scale)
        if miss:
            txt += f"\nFalta el modelo '{miss}' en la carpeta weights."
            color = C_WARN
        self.lbl_out_info.configure(text=txt, text_color=color)
        self.lbl_route.configure(text=f"{self.video_w}x{self.video_h}   →   {ow}x{oh}", text_color=C_ACCENT)

    def set_locked(self, locked):
        state = "disabled" if locked else "normal"
        for w in self._locked:
            try:
                w.configure(state=state)
            except Exception:
                pass
        self.timeline.set_enabled(not locked)

    def set_status(self, text):
        try:
            self.after(0, lambda: self.lbl_status.configure(text=text))
        except Exception:
            pass

    def show_about(self):
        messagebox.showinfo(
            "Acerca de RTX AI Video Enhancer",
            f"RTX AI Video Enhancer Pro\nVersión {APP_VERSION} Studio Suite\n\n"
            "Motor de reescalado: Real-ESRGAN (código abierto), ejecutado en tu GPU NVIDIA mediante CUDA/PyTorch. "
            "Codificación por hardware con NVENC cuando está disponible.\n\n"
            "Desarrollado y optimizado por:\nCésar Ureña - Video Editor & VFX Artist")

    def open_log_folder(self):
        try:
            os.startfile(HOME)
        except Exception:
            messagebox.showinfo("Registro", f"El registro está en:\n{LOG_PATH}")

    def copy_diagnostics(self):
        self.btn_diag.configure(state="disabled", text="Generando informe...")

        def work():
            try:
                text = build_diagnostics(self.models)
            except Exception as e:
                text = f"No se pudo generar el informe: {e}"

            def done():
                self.clipboard_clear()
                self.clipboard_append(text)
                self.btn_diag.configure(state="normal", text="Copiar informe del sistema")
                messagebox.showinfo("Informe copiado", "El informe del sistema se copió al portapapeles. "
                                                       "Pégalo donde lo necesites.\n\n" + text[:600])
            self.after(0, done)

        threading.Thread(target=work, daemon=True).start()

    # --------------------------------------------------------- telemetria
    def _on_stats(self, st):
        self.after(0, lambda: self.gpu_panel.update_stats(st))

    # ------------------------------------------------------- video y timeline
    def read_frame(self, index):
        try:
            if self._scrub_cap is None or not self._scrub_cap.isOpened():
                self._scrub_cap = cv2.VideoCapture(self.input_path)
            self._scrub_cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ret, frame = self._scrub_cap.read()
            return frame if ret else None
        except Exception:
            return None

    def select_video(self):
        file_path = filedialog.askopenfilename(
            title="Selecciona el video",
            filetypes=[("Video", "*.mp4 *.mkv *.avi *.mov *.webm *.m4v"), ("Todos", "*.*")])
        if not file_path:
            return
        cap = cv2.VideoCapture(file_path)
        ret, frame = cap.read()
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        if not ret or w <= 0 or h <= 0:
            messagebox.showerror("Error", "No se pudo abrir ese video. Prueba con otro formato.")
            return
        self.stop_play()
        if self._scrub_cap is not None:
            self._scrub_cap.release()
            self._scrub_cap = None
        self.input_path = file_path
        self.total_video_frames = max(1, total)
        self.video_fps = fps if fps and fps > 0 else 30.0
        self.video_w, self.video_h = w, h
        self.frame_in, self.frame_out = 0, self.total_video_frames
        self.pane_in.show(frame, "")
        self.pane_tl.show(frame, "")
        self.pane_out.clear("El resultado aparecerá aquí al renderizar")
        self.lbl_file_info.configure(text=f"{os.path.basename(file_path)}   ({w}x{h} @ {self.video_fps:.2f} fps)")
        self.timeline.set_video(self.total_video_frames, self.video_fps, file_path, aspect=w / h)
        self.update_trim_text()
        self.update_tl_labels()
        self.cmp_pair = None
        self.btn_compare.configure(state="disabled")
        if not self.output_dir:
            self.lbl_dest_info.configure(text=f"Destino: {os.path.dirname(file_path)}")
        self.refresh_output_info()
        self._start_waveform(file_path)

    def _start_waveform(self, path):
        ff = find_ffmpeg()
        self._wave_token += 1
        token = self._wave_token
        if not ff:
            self.timeline.set_audio(None)
            return

        def work():
            try:
                audio = extract_audio_peaks(ff, path, lambda: token != self._wave_token)
            except Exception:
                audio = None
            if token == self._wave_token:
                self.after(0, lambda: self.timeline.set_audio(audio))

        threading.Thread(target=work, daemon=True).start()

    def select_export_dir(self):
        folder = filedialog.askdirectory(title="Selecciona la carpeta de destino")
        if folder:
            self.output_dir = folder
            self.lbl_dest_info.configure(text=f"Destino: {folder}")

    def update_tl_labels(self):
        if not self.input_path:
            return
        f = self.timeline.playhead
        self.lbl_tl_time.configure(
            text=f"{fmt_time(f / self.video_fps, 2)}   ·   fotograma {f} / {self.total_video_frames}")

    def update_trim_text(self):
        if self.total_video_frames > 0 and self.input_path:
            a, b = self.frame_in / self.video_fps, self.frame_out / self.video_fps
            full = self.frame_in == 0 and self.frame_out == self.total_video_frames
            self.lbl_trim_summary.configure(
                text=("Recorte: completo   " if full else "Recorte:   ") +
                     f"IN {fmt_time(a, 1)}  |  OUT {fmt_time(b, 1)}  |  {b - a:.1f} s ({self.frame_out - self.frame_in} f)")

    def on_tl_seek(self, frame, dragging):
        self.update_tl_labels()
        self._schedule_tl_preview(40 if dragging else 5)

    def on_tl_marks(self, mark_in, mark_out):
        self.frame_in, self.frame_out = int(mark_in), int(mark_out)
        self.update_trim_text()

    def _schedule_tl_preview(self, delay=50):
        if self._tl_prev_job:
            try:
                self.after_cancel(self._tl_prev_job)
            except Exception:
                pass
        self._tl_prev_job = self.after(delay, self._do_tl_preview)

    def _do_tl_preview(self):
        self._tl_prev_job = None
        if not self.input_path:
            return
        frame = self.read_frame(self.timeline.playhead)
        if frame is not None:
            self.pane_tl.show(frame, "")

    def set_mark_in(self):
        if not self.input_path:
            return
        f = self.timeline.playhead
        if f < self.frame_out:
            self.timeline.set_marks(f, self.frame_out)
            self.timeline.selected = "in"
            self.timeline.redraw_dyn()
            self.on_tl_marks(self.timeline.mark_in, self.timeline.mark_out)

    def set_mark_out(self):
        if not self.input_path:
            return
        f = self.timeline.playhead + 1
        if f > self.frame_in:
            self.timeline.set_marks(self.frame_in, f)
            self.timeline.selected = "out"
            self.timeline.redraw_dyn()
            self.on_tl_marks(self.timeline.mark_in, self.timeline.mark_out)

    def reset_trim(self):
        if not self.input_path:
            return
        self.timeline.set_marks(0, self.total_video_frames)
        self.on_tl_marks(0, self.total_video_frames)

    def goto_in(self):
        self.timeline.selected = "in"
        self._goto(self.timeline.mark_in)

    def goto_out(self):
        self.timeline.selected = "out"
        self._goto(min(self.timeline.mark_out, self.total_video_frames - 1))

    def _goto(self, frame):
        if not self.input_path:
            return
        self.stop_play()
        self.timeline.set_playhead(frame, follow=True)
        self.on_tl_seek(self.timeline.playhead, False)

    def step_playhead(self, delta):
        if not self.input_path:
            return
        self.stop_play()
        self.timeline.selected = "playhead"
        self.timeline.set_playhead(self.timeline.playhead + int(round(delta)), follow=True)
        self.on_tl_seek(self.timeline.playhead, False)

    def apply_trim_and_switch(self):
        self.stop_play()
        self.update_trim_text()
        frame = self.read_frame(self.frame_in)
        if frame is not None:
            self.pane_in.show(frame, f"IN  {fmt_time(self.frame_in / self.video_fps, 1)}")
        self.tabview.set(self.TAB_RENDER)

    # ------------------------------------------------------------ reproduccion
    def toggle_play(self):
        if self._playing:
            self.stop_play()
            return
        if not self.input_path or self.is_processing:
            return
        start = self.timeline.playhead
        if start >= self.frame_out - 1:
            start = self.frame_in
        try:
            self._play_cap = cv2.VideoCapture(self.input_path)
            self._play_cap.set(cv2.CAP_PROP_POS_FRAMES, int(start))
        except Exception:
            self._play_cap = None
            return
        self._playing = True
        self._play_pos, self._play_f0, self._play_t0 = int(start), int(start), time.time()
        self.btn_play.configure(text="❚❚  Pausar")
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
            try:
                self._play_cap.release()
            except Exception:
                pass
            self._play_cap = None
        try:
            self.btn_play.configure(text="▶  Reproducir")
        except Exception:
            pass

    def _play_tick(self):
        if not self._playing or self._play_cap is None:
            return
        end = min(self.frame_out, self.total_video_frames) - 1
        target = int(self._play_f0 + (time.time() - self._play_t0) * self.video_fps)
        if target >= end:
            self.timeline.set_playhead(end, follow=True)
            self.on_tl_seek(end, False)
            self.stop_play()
            return
        steps = target - self._play_pos
        if steps > 0:
            frame = None
            if steps > 45:
                self._play_cap.set(cv2.CAP_PROP_POS_FRAMES, int(target))
                ret, frame = self._play_cap.read()
            else:
                for _ in range(steps - 1):
                    self._play_cap.grab()
                ret, frame = self._play_cap.read()
            self._play_pos = target
            if ret and frame is not None:
                self.pane_tl.show(frame, "")
            self.timeline.set_playhead(target, follow=True)
            self.update_tl_labels()
        self._play_job = self.after(15, self._play_tick)

    # ------------------------------------------------------------- teclado
    def _bind_keys(self):
        def guard(fn):
            def handler(e=None):
                if self.tabview.get() != self.TAB_TIMELINE or not self.input_path or self.is_processing:
                    return None
                fn()
                return "break"
            return handler

        def nudge(delta):
            self.stop_play()
            self.timeline.nudge(delta)
            self.update_tl_labels()

        binds = {
            "<space>": self.toggle_play,
            "<Left>": lambda: nudge(-1), "<Right>": lambda: nudge(1),
            "<Shift-Left>": lambda: nudge(-10), "<Shift-Right>": lambda: nudge(10),
            "<Control-Left>": lambda: nudge(-int(self.video_fps)), "<Control-Right>": lambda: nudge(int(self.video_fps)),
            "<Home>": lambda: self._goto(0), "<End>": lambda: self._goto(self.total_video_frames - 1),
            "<KeyPress-i>": self.set_mark_in, "<KeyPress-I>": self.set_mark_in,
            "<KeyPress-o>": self.set_mark_out, "<KeyPress-O>": self.set_mark_out,
            "<bracketleft>": self.set_mark_in, "<bracketright>": self.set_mark_out,
        }
        for seq, fn in binds.items():
            self.bind(seq, guard(fn))

    # ---------------------------------------------------- prueba de fotograma
    def get_quality_cfg(self):
        return {"denoise": self.seg_denoise.get(), "intensity": int(round(self.sl_intensity.get())),
                "sharp": int(round(self.sl_sharp.get())), "stabilize": self.seg_stab.get(),
                "grain": int(round(self.sl_grain.get()))}

    def quick_preview(self):
        if self.is_processing or self.busy_preview:
            return
        if not self.input_path:
            messagebox.showwarning("Atención", "Primero selecciona un video.")
            return
        key = self.seg_target.get()
        ow, oh, scale = compute_output_size(self.video_w, self.video_h, key)
        if scale < 1.0:
            messagebox.showwarning("Atención", f"Tu video ya es más grande que {key}. Elige una resolución mayor.")
            return
        miss = missing_model_file(self.var_profile.get(), scale)
        if miss:
            messagebox.showwarning("Modelo", f"Falta el modelo '{miss}' en la carpeta weights.")
            return
        self.stop_play()
        frame = self.read_frame(self.timeline.playhead)
        if frame is None:
            messagebox.showwarning("Atención", "No se pudo leer ese fotograma.")
            return
        self.busy_preview = True
        self.btn_preview_frame.configure(state="disabled")
        self.btn_preview_frame2.configure(state="disabled")
        self.set_status("Procesando un fotograma de prueba...")
        threading.Thread(target=self._quick_preview_worker,
                         args=(frame, self.var_profile.get(), ow, oh, scale, self.get_quality_cfg()),
                         daemon=True).start()

    def _quick_preview_worker(self, frame, profile, ow, oh, scale, q):
        try:
            self.models.ensure(profile, scale)
            dn = DENOISE_LEVELS.get(q["denoise"])
            src = cv2.fastNlMeansDenoisingColored(frame, None, dn[0], dn[1], dn[2], dn[3]) if dn else frame
            t0 = time.time()
            out = self.models.enhance(src, ow, oh)
            post = PostProcessor(ow, oh, q["intensity"], q["sharp"], "Off", q["grain"])
            if post.active:
                out = post.apply(out, src)
            dt = time.time() - t0
            base = cv2.resize(frame, (ow, oh), interpolation=cv2.INTER_CUBIC)
            self.cmp_pair = (base, out)
            self.after(0, lambda: [
                self.btn_compare.configure(state="normal"),
                self.lbl_status.configure(text=f"Fotograma de prueba listo ({dt:.1f} s por fotograma)."),
                self.open_comparison_window()])
        except Exception as e:
            err = str(e)
            write_error_log()
            self.after(0, lambda m=err: [
                messagebox.showerror("Error", f"No se pudo procesar el fotograma:\n{m}"),
                self.lbl_status.configure(text="Error en la prueba de fotograma")])
        finally:
            self.busy_preview = False
            self.after(0, lambda: [self.btn_preview_frame.configure(state="normal"),
                                   self.btn_preview_frame2.configure(state="normal")])

    def open_comparison_window(self):
        if self.cmp_pair is not None:
            ComparisonWindow(self, self.cmp_pair[0], self.cmp_pair[1])

    # ----------------------------------------------------------------- render
    def toggle_processing(self):
        if self.is_processing:
            if self.job:
                self.job.cancel()
            self.set_status("Deteniendo renderizado...")
            return
        if self.busy_preview:
            messagebox.showinfo("Espera", "Se está procesando un fotograma de prueba. Intenta en unos segundos.")
            return
        if not self.input_path:
            messagebox.showwarning("Atención", "Por favor selecciona un video de entrada.")
            return
        ffmpeg = find_ffmpeg()
        if not ffmpeg:
            messagebox.showerror("FFmpeg", "No se encontró ffmpeg.exe. Colócalo junto al programa.")
            return
        key = self.seg_target.get()
        ow, oh, scale = compute_output_size(self.video_w, self.video_h, key)
        if scale < 1.0:
            messagebox.showwarning("Atención", f"Tu video ({self.video_w}x{self.video_h}) ya es más grande que {key}.")
            return
        miss = missing_model_file(self.var_profile.get(), scale)
        if miss:
            messagebox.showwarning("Modelo", f"Falta el modelo '{miss}' en la carpeta weights.\n"
                                             "Cópialo allí o elige otro perfil de IA.")
            return
        if not self.cuda:
            if not messagebox.askyesno(
                    "Sin GPU NVIDIA",
                    "No se detectó una GPU NVIDIA con CUDA. El render en CPU puede tardar horas.\n¿Continuar?"):
                return
        out_dir = self.output_dir or os.path.dirname(self.input_path)
        try:
            if shutil.disk_usage(out_dir).free < 2 * 1024 ** 3:
                messagebox.showwarning("Disco", "Hay menos de 2 GB libres en la carpeta de destino.")
                return
        except Exception:
            pass

        self.stop_play()
        self.cfg = self.gather_settings()
        save_settings(self.cfg)
        self.is_processing = True
        self.tabview.set(self.TAB_RENDER)
        self.set_locked(True)
        self.btn_compare.configure(state="disabled")
        self.btn_process.configure(text="DETENER RENDERIZADO", fg_color=C_RED, hover_color=C_RED_H)
        self.progress_bar.set(0)
        for lbl in self.stat.values():
            lbl.configure(text="--")
        self.gpu_panel.set_state("Renderizando", C_OK)
        if self.monitor.exe:
            self.monitor.interval = 1.5
            self.monitor.start(self._on_stats)
        threading.Thread(target=self.run_render, args=(ffmpeg, key, ow, oh, scale, out_dir), daemon=True).start()

    def _job_status(self, text):
        self.set_status(text)
        if "Pausa de seguridad" in text:
            self.after(0, lambda: self.gpu_panel.set_state("Pausa por temperatura", C_WARN))

    def run_render(self, ffmpeg, key, ow, oh, scale, out_dir):
        cfg = self.cfg
        if cfg["keep_awake"]:
            keep_awake(True)
        try:
            self.models.ensure(cfg["profile"], scale)
            fps = self.video_fps
            start_f = self.frame_in
            end_f = self.frame_out if self.frame_out > 0 else self.total_video_frames
            if cfg["test_mode"]:
                end_f = min(end_f, start_f + int(fps * 5))
            frames = max(1, end_f - start_f)
            base = os.path.splitext(os.path.basename(self.input_path))[0]
            suffix = f"_TEST_5S_{key}" if cfg["test_mode"] else f"_{key}"
            out_path = unique_path(os.path.join(out_dir, f"{base}_RTX{suffix}.mp4"))

            def on_progress(done, total, speed, eta, elapsed):
                p = done / total
                self.after(0, lambda: [
                    self.progress_bar.set(p),
                    self.stat["frame"].configure(text=f"{done} / {total}"),
                    self.stat["speed"].configure(text=f"{speed:.2f} fps"),
                    self.stat["elapsed"].configure(text=f"{int(elapsed // 60)}m {int(elapsed % 60):02d}s"),
                    self.stat["eta"].configure(text=f"{int(eta // 60)}m {int(eta % 60):02d}s"),
                    self.lbl_status.configure(
                        text=f"Renderizando {key} con IA ({p * 100:.1f}%)  ·  perfil {cfg['profile']}"),
                    self.gpu_panel.set_state("Renderizando", C_OK)])

            def on_thumb(thumb):
                self.after(0, lambda t=thumb: self.pane_out.show(t, f"{ow}x{oh}"))

            self.job = RenderJob(
                ffmpeg=ffmpeg, input_path=self.input_path, output_path=out_path, in_w=self.video_w,
                in_h=self.video_h, fps=fps, start_f=start_f, frames=frames, out_w=ow, out_h=oh,
                include_audio=cfg["audio"], denoise_level=cfg["denoise"], intensity=cfg["intensity"],
                sharp=cfg["sharp"], stabilize=cfg["stabilize"], grain=cfg["grain"],
                encoder_choice=cfg["encoder"], quality=cfg["quality"], power_mode=cfg["power"],
                temp_limit=cfg["temp_limit"], enhancer=self.models,
                monitor=self.monitor if self.monitor.exe else None,
                on_progress=on_progress, on_status=self._job_status, on_thumb=on_thumb)
            result = self.job.run()

            if result["sample"] is not None:
                self.cmp_pair = result["sample"]
            mins = result["elapsed"] / 60
            avg = result["frames"] / max(1e-6, result["elapsed"])
            out_file = result["output"]
            if cfg["beep"]:
                beep()

            def finished():
                self.progress_bar.set(1)
                self.lbl_status.configure(text="¡Proceso completado con éxito!")
                self.btn_compare.configure(state="normal" if self.cmp_pair else "disabled")
                msg = (f"Video guardado en:\n{out_file}\n\nResolución: {ow}x{oh}\nCodificador: {result['encoder']}\n"
                       f"Tiempo: {mins:.1f} min ({avg:.2f} fps promedio)")
                if cfg["open_folder"]:
                    if messagebox.askyesno("Éxito", msg + "\n\n¿Abrir la carpeta del resultado?"):
                        reveal_in_explorer(out_file)
                else:
                    messagebox.showinfo("Éxito", msg)
            self.after(0, finished)
        except JobCancelled:
            self.after(0, lambda: self.lbl_status.configure(text="Renderizado cancelado por el usuario."))
        except Exception as e:
            err = str(e)
            log_path = write_error_log()
            extra = f"\n\nDetalle técnico guardado en:\n{log_path}" if log_path else ""
            self.after(0, lambda m=err, x=extra: [
                messagebox.showerror("Error", f"Ocurrió un error durante el render:\n{m}{x}"),
                self.lbl_status.configure(text="Error durante el render")])
        finally:
            keep_awake(False)
            self.is_processing = False
            self.job = None
            if not self.cfg.get("idle_monitor", True):
                self.monitor.stop()
            else:
                self.monitor.interval = 3.0
            self.after(0, lambda: [
                self.set_locked(False),
                self.gpu_panel.set_state("En reposo", C_DIM),
                self.btn_process.configure(text="REESCALAR Y MEJORAR VIDEO CON RTX", fg_color=C_ACCENT,
                                           hover_color=C_ACCENT_H)])

    def on_close(self):
        if self.is_processing:
            if not messagebox.askyesno("Salir", "Hay un render en curso. ¿Cancelarlo y salir?"):
                return
            if self.job:
                self.job.cancel()
        self.stop_play()
        try:
            self.cfg = self.gather_settings()
            save_settings(self.cfg)
        except Exception:
            pass
        self.monitor.stop()
        if self._scrub_cap is not None:
            try:
                self._scrub_cap.release()
            except Exception:
                pass
        self.destroy()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    app = RTXVideoUpscalerApp()
    app.mainloop()