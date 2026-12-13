# -*- coding: utf-8 -*-
"""FFmpeg: información del video, codificadores de cualquier marca, color y audio."""
import json
import subprocess
from fractions import Fraction

import numpy as np

from .paths import find_ffmpeg

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _run(cmd, timeout=40, text=True):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                          creationflags=CREATE_NO_WINDOW, timeout=timeout, text=text)


# ============================================================================= información del video
class VideoInfo:
    def __init__(self, path, width, height, fps, frames, duration, codec, has_audio, pix_fmt=""):
        self.path, self.width, self.height = path, width, height
        self.fps, self.frames, self.duration = fps, frames, duration
        self.codec, self.has_audio, self.pix_fmt = codec, has_audio, pix_fmt

    @property
    def aspect(self):
        return self.width / self.height if self.height else 16 / 9


def probe(path):
    """Lee resolución, fps, duración y si hay audio con ffprobe (más fiable que OpenCV)."""
    ffprobe = find_ffmpeg("ffprobe")
    if not ffprobe:
        return None
    r = _run([ffprobe, "-v", "error", "-print_format", "json", "-show_streams", "-show_format", path])
    if r.returncode != 0:
        return None
    data = json.loads(r.stdout or "{}")
    video = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"
                  and not s.get("disposition", {}).get("attached_pic")), None)
    if video is None:
        return None
    w, h = int(video.get("width", 0)), int(video.get("height", 0))
    # rotación de videos de celular
    rot = 0
    for sd in video.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = abs(int(float(sd["rotation"]))) % 180
    if rot == 90:
        w, h = h, w
    fps = 30.0
    for key in ("avg_frame_rate", "r_frame_rate"):
        try:
            fr = Fraction(video.get(key, "0/1"))
            if fr > 0:
                fps = float(fr)
                break
        except (ValueError, ZeroDivisionError):
            pass
    dur = 0.0
    for src in (video.get("duration"), data.get("format", {}).get("duration")):
        try:
            dur = float(src)
            if dur > 0:
                break
        except (TypeError, ValueError):
            pass
    frames = int(video.get("nb_frames") or 0) or int(round(dur * fps))
    has_audio = any(s.get("codec_type") == "audio" for s in data.get("streams", []))
    return VideoInfo(path, w, h, fps, max(1, frames), dur, video.get("codec_name", ""), has_audio,
                     video.get("pix_fmt", ""))


def fps_to_str(fps):
    fr = Fraction(float(fps)).limit_denominator(1001 * 120)
    # 23.976 / 29.97 / 59.94 exactos
    for num in (24000, 30000, 60000, 48000, 120000):
        if abs(float(fps) - num / 1001) < 0.002:
            return f"{num}/1001"
    return str(fr.numerator) if fr.denominator == 1 else f"{fr.numerator}/{fr.denominator}"


def color_params(w, h):
    """(matriz, colorspace, primaries, trc). HD = BT.709, SD = BT.601."""
    if w >= 1280 or h >= 720:
        return "bt709", "bt709", "bt709", "bt709"
    return "bt601", "smpte170m", "smpte170m", "smpte170m"


# ============================================================================= formatos de salida
# Cada formato: contenedor, lista de codificadores a probar (el primero que funcione) y si admite audio AAC.
FORMATS = {
    "mp4_h264": {"label": "MP4 · H.264", "ext": ".mp4", "chain": ["h264_nvenc", "h264_amf", "h264_qsv", "libx264"]},
    "mp4_hevc": {"label": "MP4 · H.265 (más pequeño)", "ext": ".mp4",
                 "chain": ["hevc_nvenc", "hevc_amf", "hevc_qsv", "libx265", "libx264"]},
    "mov_prores": {"label": "MOV · ProRes 422 HQ (para editar)", "ext": ".mov", "chain": ["prores_ks"]},
}
QUALITY = {"normal": 23, "alta": 19, "maxima": 15}  # valor de calidad constante (más bajo = mejor)

ENCODER_LABELS = {
    "h264_nvenc": "H.264 · NVIDIA", "hevc_nvenc": "H.265 · NVIDIA",
    "h264_amf": "H.264 · AMD", "hevc_amf": "H.265 · AMD",
    "h264_qsv": "H.264 · Intel", "hevc_qsv": "H.265 · Intel",
    "libx264": "H.264 · procesador", "libx265": "H.265 · procesador",
    "prores_ks": "ProRes 422 HQ",
}


def encoder_args(kind, quality):
    q = QUALITY.get(quality, QUALITY["alta"])
    if kind.endswith("_nvenc"):
        a = ["-c:v", kind, "-preset", "p5", "-tune", "hq", "-rc", "vbr", "-cq", str(q), "-b:v", "0"]
        return a + (["-profile:v", "high"] if kind.startswith("h264") else ["-tag:v", "hvc1"])
    if kind.endswith("_amf"):
        a = ["-c:v", kind, "-quality", "quality", "-rc", "cqp", "-qp_i", str(q), "-qp_p", str(q + 2)]
        return a + (["-qp_b", str(q + 4)] if kind.startswith("h264") else ["-tag:v", "hvc1"])
    if kind.endswith("_qsv"):
        a = ["-c:v", kind, "-preset", "slower", "-global_quality", str(q)]
        return a + ([] if kind.startswith("h264") else ["-tag:v", "hvc1"])
    if kind == "libx264":
        return ["-c:v", "libx264", "-preset", "medium", "-crf", str(q)]
    if kind == "libx265":
        return ["-c:v", "libx265", "-preset", "medium", "-crf", str(q + 4), "-tag:v", "hvc1"]
    if kind == "prores_ks":
        return ["-c:v", "prores_ks", "-profile:v", "3", "-vendor", "apl0"]
    raise ValueError(kind)


def pix_fmt_for(kind):
    if kind == "prores_ks":
        return "yuv422p10le"
    if kind.endswith("_qsv"):
        return "nv12"
    return "yuv420p"


def test_encoder(ffmpeg, kind, quality="alta"):
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=gray:s=640x360:d=0.2:r=10",
           "-pix_fmt", pix_fmt_for(kind)] + encoder_args(kind, quality) + ["-f", "null", "-"]
    try:
        return _run(cmd, timeout=30).returncode == 0
    except Exception:
        return False


_encoder_cache = {}


def pick_encoder(ffmpeg, fmt, quality):
    chain = FORMATS.get(fmt, FORMATS["mp4_h264"])["chain"]
    for kind in chain:
        key = (ffmpeg, kind)
        if key not in _encoder_cache:
            _encoder_cache[key] = test_encoder(ffmpeg, kind, quality)
        if _encoder_cache[key]:
            return kind
    raise RuntimeError("FFmpeg no pudo iniciar ningún codificador de video para ese formato.")


def available_encoders(ffmpeg):
    out = {}
    for kind in ENCODER_LABELS:
        key = (ffmpeg, kind)
        if key not in _encoder_cache:
            _encoder_cache[key] = test_encoder(ffmpeg, kind)
        out[kind] = _encoder_cache[key]
    return out


# ============================================================================= audio (forma de onda)
class AudioPeaks:
    BIN_S = 0.01

    def __init__(self, peaks):
        self.peaks = np.asarray(peaks, dtype=np.float32)
        self.n = len(self.peaks)

    def columns(self, t0, t1, n):
        out = np.zeros(max(n, 0), dtype=np.float32)
        if self.n == 0 or n <= 0 or t1 <= t0:
            return out
        edges = np.linspace(t0 / self.BIN_S, t1 / self.BIN_S, n + 1)
        a = np.floor(edges[:-1]).astype(np.int64)
        b = np.maximum(np.ceil(edges[1:]).astype(np.int64), a + 1)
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
    per = 40
    n = len(s) // per
    if n == 0:
        return None
    pk = np.abs(s[:n * per].astype(np.int32)).reshape(n, per).max(axis=1).astype(np.float32)
    norm = max(float(np.percentile(pk, 99.5)), 200.0)
    return AudioPeaks(np.minimum(pk / norm, 1.0))


def read_frame(ffmpeg, path, t, width=None, height=None):
    """Un fotograma exacto en el segundo t (BGR). Más preciso que OpenCV con videos de fotogramas variables."""
    vf = "format=bgr24"
    if width and height:
        vf = f"scale={width}:{height}:flags=area,format=bgr24"
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-ss", f"{max(0.0, t):.4f}", "-i", path,
           "-frames:v", "1", "-an", "-sn", "-vf", vf, "-f", "rawvideo", "pipe:1"]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                       creationflags=CREATE_NO_WINDOW, timeout=30)
    return r.stdout
