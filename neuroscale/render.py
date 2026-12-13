# -*- coding: utf-8 -*-
"""Trabajo de render en hilos: FFmpeg lee -> IA -> retoques -> FFmpeg escribe.

Cada etapa trabaja a la vez que las demás (colas pequeñas entre ellas), así la
tarjeta no espera al disco ni al codificador.
"""
import os
import queue
import subprocess
import tempfile
import threading
import time
from fractions import Fraction

import numpy as np

from . import media
from .postfx import CLEAN_FILTERS, PostProcessor

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# Pausa tras cada fotograma, en proporción a lo que tardó la IA (menos calor y ruido)
POWER_PAUSE = {"eco": 0.6, "equilibrado": 0.15, "maximo": 0.0}


class JobCancelled(Exception):
    pass


def tail_of(file_obj, limit=1500):
    try:
        file_obj.flush()
        file_obj.seek(0)
        return file_obj.read().decode("utf-8", errors="replace").strip()[-limit:]
    except Exception:
        return ""


class RenderJob:
    def __init__(self, ffmpeg, info, output_path, start_f, frames, out_w, out_h, upscaler, *,
                 audio=True, clean="off", intensity=100, sharp=0, stabilize="off", grain=0,
                 fmt="mp4_h264", quality="alta", power="equilibrado", temp_limit=83, monitor=None,
                 on_progress=None, on_status=None, on_thumb=None):
        self.ffmpeg = ffmpeg
        self.info = info
        self.output_path = output_path
        self.start_f, self.frames = start_f, frames
        self.out_w, self.out_h = out_w, out_h
        self.upscaler = upscaler
        self.audio = audio and info.has_audio
        self.clean = clean
        self.post = PostProcessor(out_w, out_h, intensity, sharp, stabilize, grain)
        self.fmt, self.quality = fmt, quality
        self.power, self.temp_limit = power, temp_limit
        self.monitor = monitor
        self.on_progress = on_progress or (lambda *a: None)
        self.on_status = on_status or (lambda *a: None)
        self.on_thumb = on_thumb or (lambda *a: None)
        self.abort = threading.Event()
        self.cancelled = False
        self.sample = None
        self.encoder = ""
        self.paused_s = 0.0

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
        if mon is None or not mon.has_temperature:
            return True
        resume = self.temp_limit - 7
        paused = False
        t0 = time.time()
        while not self.abort.is_set():
            st = mon.stats
            if not st or st.get("temp") is None or time.time() - st.get("ts", 0) > 10:
                break
            t = st["temp"]
            if (not paused and t < self.temp_limit) or (paused and t <= resume):
                break
            paused = True
            self.on_status(f"Pausa de seguridad: tarjeta a {t:.0f} °C. Sigue al bajar de {resume:.0f} °C...")
            self.abort.wait(2.0)
        if paused:
            self.paused_s += time.time() - t0
            self.on_status("")
        return not self.abort.is_set()

    @staticmethod
    def _kill(procs):
        for p in procs:
            try:
                if p and p.poll() is None:
                    p.kill()
            except Exception:
                pass

    def _commands(self, kind):
        info = self.info
        fps_str = media.fps_to_str(info.fps)
        fps_val = float(Fraction(fps_str))
        start_s = self.start_f / fps_val
        dur_s = self.frames / fps_val
        in_m = media.color_params(info.width, info.height)[0]
        m, cs, prim, trc = media.color_params(self.out_w, self.out_h)
        flags = "flags=accurate_rnd+full_chroma_int+bicubic"
        vf = [f"fps={fps_str}"]
        clean = CLEAN_FILTERS.get(self.clean)
        if clean:
            vf.append(clean)
        vf.append(f"scale={info.width}:{info.height}:in_color_matrix={in_m}:in_range=auto:{flags},format=bgr24")
        dec = [self.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-ss", f"{start_s:.6f}",
               "-i", info.path, "-t", f"{dur_s:.6f}", "-an", "-sn", "-dn", "-vf", ",".join(vf),
               "-f", "rawvideo", "pipe:1"]
        enc = [self.ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-nostats",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{self.out_w}x{self.out_h}",
               "-framerate", fps_str, "-i", "pipe:0"]
        if self.audio:
            enc += ["-ss", f"{start_s:.6f}", "-t", f"{dur_s:.6f}", "-i", info.path, "-map", "0:v:0", "-map", "1:a:0?"]
        else:
            enc += ["-map", "0:v:0"]
        enc += ["-vf", f"scale=out_color_matrix={m}:out_range=tv:{flags},format={media.pix_fmt_for(kind)}"]
        enc += media.encoder_args(kind, self.quality)
        enc += ["-colorspace", cs, "-color_primaries", prim, "-color_trc", trc, "-color_range", "tv"]
        if self.audio:
            if self.fmt == "mov_prores":
                enc += ["-c:a", "pcm_s16le"]
            else:
                enc += ["-c:a", "aac", "-b:a", "256k"]
            enc += ["-shortest"]
        if self.output_path.lower().endswith((".mp4", ".mov")):
            enc += ["-movflags", "+faststart"]
        enc += [self.output_path]
        return dec, enc

    def run(self):
        kind = media.pick_encoder(self.ffmpeg, self.fmt, self.quality)
        self.encoder = media.ENCODER_LABELS.get(kind, kind)
        dec_cmd, enc_cmd = self._commands(kind)
        info = self.info
        dec_err, enc_err = tempfile.TemporaryFile(), tempfile.TemporaryFile()
        dec = enc = None
        errors = []
        counters = {"ai": 0, "written": 0}
        t_start = time.time()
        frame_bytes = info.width * info.height * 3
        q_in, q_mid, q_out = queue.Queue(maxsize=4), queue.Queue(maxsize=3), queue.Queue(maxsize=4)
        post = self.post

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
                    sample_idx = self.frames // 3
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
                        frame = np.frombuffer(buf, dtype=np.uint8).reshape(info.height, info.width, 3)
                        if not self._put(q_in, (frame, idx == sample_idx)):
                            return
                        idx += 1
                except Exception as e:  # noqa: BLE001
                    fail(e)
                finally:
                    self._put(q_in, None)

            def poster():
                try:
                    last_thumb = 0.0
                    while True:
                        try:
                            item = q_mid.get(timeout=0.2)
                        except queue.Empty:
                            if self.abort.is_set():
                                return
                            continue
                        if item is None:
                            break
                        out, src, is_sample = item
                        res = post.apply(out, src) if post.active else out
                        if is_sample:
                            self.sample = (src.copy(), res.copy())
                        now = time.time()
                        if now - last_thumb > 0.5:
                            last_thumb = now
                            self.on_thumb(res)
                        if not self._put(q_out, res):
                            return
                    self._put(q_out, None)
                except Exception as e:  # noqa: BLE001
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
                        enc.stdin.write(memoryview(np.ascontiguousarray(item)).cast("B"))
                        counters["written"] += 1
                    enc.stdin.close()
                except Exception as e:  # noqa: BLE001
                    fail(e)

            threads = [threading.Thread(target=f, daemon=True) for f in (reader, poster, writer)]
            for t in threads:
                t.start()

            last_ui = 0.0
            pause_ratio = POWER_PAUSE.get(self.power, 0.0)
            while not self.abort.is_set():
                try:
                    item = q_in.get(timeout=0.2)
                except queue.Empty:
                    continue
                if item is None:
                    break
                frame, is_sample = item
                if not self._thermal_wait():
                    break
                t0 = time.time()
                out = self.upscaler.enhance(frame, self.out_w, self.out_h)
                ai_dt = time.time() - t0
                if not self._put(q_mid, (out, frame, is_sample)):
                    break
                counters["ai"] += 1
                done = counters["ai"]
                now = time.time()
                if done == 1 or now - last_ui >= 0.25 or done == self.frames:
                    last_ui = now
                    elapsed = now - t_start
                    speed = done / max(1e-6, elapsed - self.paused_s)
                    eta = (self.frames - done) / speed if speed > 0 else 0
                    self.on_progress(done, self.frames, speed, eta, elapsed)
                if pause_ratio > 0:
                    self.abort.wait(ai_dt * pause_ratio)

            if not self.abort.is_set():
                self._put(q_mid, None)
                for t in threads[1:]:
                    t.join()
                if not self.abort.is_set():
                    try:
                        enc.wait(timeout=300)
                    except subprocess.TimeoutExpired:
                        enc.kill()
                        raise RuntimeError("FFmpeg tardó demasiado en cerrar el archivo de salida.")
            else:
                for t in threads[1:]:
                    t.join(timeout=3)

            if self.abort.is_set():
                self._kill((dec, enc))
                self._remove_output()
                if errors:
                    detail = tail_of(enc_err) or tail_of(dec_err)
                    msg = str(errors[0])
                    if detail:
                        msg += f"\n\nDetalle de FFmpeg:\n{detail}"
                    raise RuntimeError(msg) from errors[0]
                raise JobCancelled()

            if dec.poll() is None:
                dec.kill()
            if counters["ai"] == 0:
                raise RuntimeError(f"No se pudo leer ningún fotograma del video.\n{tail_of(dec_err)}")
            if enc.returncode != 0:
                raise RuntimeError(f"FFmpeg no pudo escribir el video de salida.\n{tail_of(enc_err)}")
            return {"frames": counters["written"], "elapsed": time.time() - t_start, "encoder": self.encoder,
                    "sample": self.sample, "output": self.output_path, "paused": self.paused_s}
        except BaseException:
            self.abort.set()
            self._kill((dec, enc))
            self._remove_output()
            raise
        finally:
            self.abort.set()
            self._kill((dec, enc))
            dec_err.close()
            enc_err.close()

    def _remove_output(self):
        try:
            if os.path.exists(self.output_path):
                os.remove(self.output_path)
        except Exception:
            pass
