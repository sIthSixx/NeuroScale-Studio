import os
import sys

# ----------------------------------------------------------------------------
# FIX 1 (PyInstaller --noconsole): stdout/stderr son None en el .exe.
# Cualquier librería que escriba en ellos (tqdm, prints, descargas) revienta con
# "'NoneType' object has no attribute 'write'". Esto DEBE ir antes de importar
# torch / basicsr / realesrgan.
# ----------------------------------------------------------------------------
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")

import time
import threading
import subprocess
import traceback
import multiprocessing
import cv2
import torch
from PIL import Image
import customtkinter as ctk
from tkinter import filedialog, messagebox

from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer

# Configuración visual de CustomTkinter
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")


# ----------------------------------------------------------------------------
# Utilidades para rutas (funcionan igual en PyCharm y en el .exe compilado)
# ----------------------------------------------------------------------------
def resource_path(relative_path):
    """Devuelve la ruta real de un recurso empaquetado (weights, ffmpeg, etc.)."""
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, relative_path)


def write_error_log():
    """Guarda el traceback completo en un .log (en el .exe no hay consola para verlo)."""
    try:
        log_path = os.path.join(os.path.expanduser("~"), "rtx_enhancer_error.log")
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
            f.write(traceback.format_exc())
        return log_path
    except Exception:
        return None


MODEL_FILES = {
    "General / Real": (
        "RealESRGAN_x4plus.pth",
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
    ),
    "Anime / 2D Graphics": (
        "RealESRGAN_x4plus_anime_6B.pth",
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/RealESRGAN_x4plus_anime_6B.pth",
    ),
}


class ComparisonWindow(ctk.CTkToplevel):
    """Ventana interactiva de comparación Split-Screen / Wipe (Antes vs Después)."""

    def __init__(self, parent, orig_frame, upscaled_frame):
        super().__init__(parent)
        self.title("Comparador de Calidad - Split Screen (César Ureña Studio)")
        self.geometry("900x600")
        self.minsize(700, 500)

        self.orig_frame = orig_frame
        self.upscaled_frame = upscaled_frame

        h, w = orig_frame.shape[:2]
        self.upscaled_resized = cv2.resize(upscaled_frame, (w, h), interpolation=cv2.INTER_LANCZOS4)

        self.build_ui()
        self.update_comparison(0.5)

    def build_ui(self):
        self.lbl_title = ctk.CTkLabel(
            self, text="Desliza la barra para comparar (Izquierda: Original | Derecha: IA 4K)",
            font=ctk.CTkFont(size=13, weight="bold")
        )
        self.lbl_title.pack(pady=8)

        self.canvas_frame = ctk.CTkFrame(self, fg_color="#050505")
        self.canvas_frame.pack(fill="both", expand=True, padx=15, pady=5)

        self.lbl_canvas = ctk.CTkLabel(self.canvas_frame, text="")
        self.lbl_canvas.pack(expand=True)

        self.slider_wipe = ctk.CTkSlider(self, from_=0.0, to=1.0, number_of_steps=100, command=self.on_slider_move)
        self.slider_wipe.pack(fill="x", padx=30, pady=15)
        self.slider_wipe.set(0.5)

    def on_slider_move(self, value):
        self.update_comparison(float(value))

    def update_comparison(self, split_ratio):
        h, w, c = self.orig_frame.shape
        split_x = int(w * split_ratio)

        comp_frame = self.orig_frame.copy()
        comp_frame[:, split_x:] = self.upscaled_resized[:, split_x:]

        cv2.line(comp_frame, (split_x, 0), (split_x, h), (0, 255, 200), 2)

        rgb = cv2.cvtColor(comp_frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        img.thumbnail((800, 480))
        ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=img.size)
        self.lbl_canvas.configure(image=ctk_img)


class RTXVideoUpscalerApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("RTX AI Video Enhancer Pro (Studio Suite v3.5)")
        self.geometry("1100x780")
        self.minsize(950, 680)

        # Configuración de Hardware
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.is_processing = False
        self.stop_requested = False
        self.model = None
        self.current_model_type = None

        self.input_path = ""
        self.output_dir = ""
        self.total_video_frames = 0
        self.video_fps = 30.0

        # Rango Trim In / Out (Frames)
        self.frame_in = 0
        self.frame_out = 0

        self.sample_orig_frame = None
        self.sample_upscaled_frame = None

        self.build_ui()

    def build_ui(self):
        # Header / Status GPU & Créditos
        self.top_frame = ctk.CTkFrame(self, height=45, corner_radius=0)
        self.top_frame.pack(fill="x", side="top", padx=10, pady=5)

        title_label = ctk.CTkLabel(
            self.top_frame, text="RTX AI VIDEO ENHANCER PRO", font=ctk.CTkFont(size=17, weight="bold")
        )
        title_label.pack(side="left", padx=15)

        btn_about = ctk.CTkButton(
            self.top_frame, text="Acerca de", width=75, fg_color="#333333", hover_color="#444444",
            command=self.show_about
        )
        btn_about.pack(side="left", padx=10)

        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No CUDA Detectado"
        self.gpu_label = ctk.CTkLabel(
            self.top_frame,
            text=f"GPU: {gpu_name} (FP16)",
            text_color="#2AA198" if torch.cuda.is_available() else "#DC322F"
        )
        self.gpu_label.pack(side="right", padx=15)

        # CONTENEDOR DE PESTAÑAS
        self.tabview = ctk.CTkTabview(self)
        self.tabview.pack(fill="both", expand=True, padx=15, pady=5)

        self.tab_render = self.tabview.add(" Principal / Render ")
        self.tab_timeline = self.tabview.add(" Timeline & Recorte ")

        self.build_tab_render()
        self.build_tab_timeline()

        # PANEL INFERIOR: CONTROLES & BOTÓN DINÁMICO
        self.bottom_panel = ctk.CTkFrame(self, height=100)
        self.bottom_panel.pack(fill="x", side="bottom", padx=15, pady=10)

        self.progress_bar = ctk.CTkProgressBar(self.bottom_panel)
        self.progress_bar.pack(fill="x", padx=20, pady=(12, 4))
        self.progress_bar.set(0)

        self.lbl_status = ctk.CTkLabel(self.bottom_panel, text="Estado: En espera", font=ctk.CTkFont(size=12))
        self.lbl_status.pack(pady=2)

        self.btn_process = ctk.CTkButton(
            self.bottom_panel,
            text="REESCALAR Y MEJORAR VIDEO CON RTX",
            fg_color="#107C41",
            hover_color="#0F6C38",
            font=ctk.CTkFont(size=14, weight="bold"),
            height=38,
            command=self.toggle_processing
        )
        self.btn_process.pack(fill="x", padx=20, pady=8)

    def build_tab_render(self):
        main_container = ctk.CTkFrame(self.tab_render, fg_color="transparent")
        main_container.pack(fill="both", expand=True, padx=5, pady=5)

        main_container.grid_columnconfigure(0, weight=1)
        main_container.grid_columnconfigure(1, weight=1)
        main_container.grid_rowconfigure(0, weight=1)

        # LADO IZQUIERDO: INPUT
        left_panel = ctk.CTkFrame(main_container)
        left_panel.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)

        ctk.CTkLabel(left_panel, text="Video Original (Entrada)", font=ctk.CTkFont(size=13, weight="bold")).pack(pady=6)

        self.preview_in_frame = ctk.CTkFrame(left_panel, fg_color="#101010")
        self.preview_in_frame.pack(fill="both", expand=True, padx=10, pady=5)

        self.lbl_preview_in = ctk.CTkLabel(self.preview_in_frame, text="Carga un video para comenzar")
        self.lbl_preview_in.pack(expand=True)

        self.btn_select_video = ctk.CTkButton(left_panel, text="Seleccionar Video Source", command=self.select_video)
        self.btn_select_video.pack(pady=6, padx=10)

        self.lbl_file_info = ctk.CTkLabel(left_panel, text="Sin archivo seleccionado", text_color="gray",
                                          font=ctk.CTkFont(size=11))
        self.lbl_file_info.pack(pady=2)

        # LADO DERECHO: OUTPUT
        right_panel = ctk.CTkFrame(main_container)
        right_panel.grid(row=0, column=1, sticky="nsew", padx=5, pady=5)

        ctk.CTkLabel(right_panel, text="Resultado Reescalado (Salida)", font=ctk.CTkFont(size=13, weight="bold")).pack(
            pady=6)

        self.preview_out_frame = ctk.CTkFrame(right_panel, fg_color="#101010")
        self.preview_out_frame.pack(fill="both", expand=True, padx=10, pady=5)

        self.lbl_preview_out = ctk.CTkLabel(self.preview_out_frame, text="Esperando render...")
        self.lbl_preview_out.pack(expand=True)

        self.btn_select_dest = ctk.CTkButton(right_panel, text="Elegir Carpeta de Exportación", fg_color="#333333",
                                             hover_color="#444444", command=self.select_export_dir)
        self.btn_select_dest.pack(pady=6, padx=10)

        self.lbl_dest_info = ctk.CTkLabel(right_panel, text="Destino: Misma carpeta de origen", text_color="gray",
                                          font=ctk.CTkFont(size=11))
        self.lbl_dest_info.pack(pady=2)

        # PANEL DE OPCIONES GENERALES
        options_frame = ctk.CTkFrame(self.tab_render)
        options_frame.pack(fill="x", padx=5, pady=5)

        opt_row = ctk.CTkFrame(options_frame, fg_color="transparent")
        opt_row.pack(fill="x", padx=10, pady=8)

        ctk.CTkLabel(opt_row, text="Escala:", font=ctk.CTkFont(size=12, weight="bold")).pack(side="left", padx=(5, 5))
        self.scale_var = ctk.StringVar(value="4")
        ctk.CTkRadioButton(opt_row, text="4x", variable=self.scale_var, value="4", width=45).pack(side="left", padx=3)
        ctk.CTkRadioButton(opt_row, text="2x", variable=self.scale_var, value="2", width=45).pack(side="left", padx=3)

        ctk.CTkLabel(opt_row, text="Perfil AI:", font=ctk.CTkFont(size=12, weight="bold")).pack(side="left",
                                                                                                padx=(12, 5))
        self.model_var = ctk.StringVar(value="General / Real")
        self.om_model = ctk.CTkOptionMenu(opt_row, values=["General / Real", "Anime / 2D Graphics"],
                                          variable=self.model_var, width=140)
        self.om_model.pack(side="left", padx=3)

        self.denoise_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(opt_row, text="Pre-Denoise", variable=self.denoise_var).pack(side="left", padx=8)

        self.audio_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(opt_row, text="Incluir Audio", variable=self.audio_var).pack(side="left", padx=8)

        self.test_mode_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(opt_row, text="Modo Prueba (5s)", variable=self.test_mode_var).pack(side="left", padx=8)

        self.btn_compare = ctk.CTkButton(
            opt_row, text="Ver Comparación (Split)", fg_color="#2B5B84", hover_color="#1F4362",
            state="disabled", command=self.open_comparison_window
        )
        self.btn_compare.pack(side="right", padx=5)

    def build_tab_timeline(self):
        self.preview_timeline_frame = ctk.CTkFrame(self.tab_timeline, fg_color="#0A0A0A")
        self.preview_timeline_frame.pack(fill="both", expand=True, padx=10, pady=5)

        self.lbl_preview_timeline = ctk.CTkLabel(self.preview_timeline_frame,
                                                 text="Carga un video para usar el reproductor")
        self.lbl_preview_timeline.pack(expand=True)

        scrubber_frame = ctk.CTkFrame(self.tab_timeline)
        scrubber_frame.pack(fill="x", padx=10, pady=5)

        self.slider_scrubber = ctk.CTkSlider(scrubber_frame, from_=0, to=100, command=self.on_scrubber_move)
        self.slider_scrubber.pack(fill="x", padx=15, pady=8)
        self.slider_scrubber.set(0)

        ctrl_frame = ctk.CTkFrame(self.tab_timeline)
        ctrl_frame.pack(fill="x", padx=10, pady=5)

        self.btn_set_in = ctk.CTkButton(ctrl_frame, text="Mark IN ([)", width=110, command=self.set_mark_in)
        self.btn_set_in.pack(side="left", padx=10, pady=8)

        self.btn_set_out = ctk.CTkButton(ctrl_frame, text="Mark OUT (])", width=110, command=self.set_mark_out)
        self.btn_set_out.pack(side="left", padx=10, pady=8)

        self.lbl_trim_summary = ctk.CTkLabel(ctrl_frame, text="Rango: Sin definir (Completo)",
                                             font=ctk.CTkFont(size=12, weight="bold"))
        self.lbl_trim_summary.pack(side="left", padx=20)

        self.btn_apply_trim = ctk.CTkButton(
            ctrl_frame, text="Aplicar Recorte y Volver al Render", fg_color="#107C41", hover_color="#0F6C38",
            command=self.apply_trim_and_switch
        )
        self.btn_apply_trim.pack(side="right", padx=10, pady=8)

    def show_about(self):
        messagebox.showinfo(
            "Acerca de RTX AI Video Enhancer",
            "RTX AI Video Enhancer Pro\n"
            "Versión 3.5 Studio Suite (DLSS-SR / Real-ESRGAN)\n\n"
            "Desarrollado y optimizado por:\n"
            "César Ureña - Video Editor & VFX Artist\n\n"
            "Acelerado por hardware local mediante núcleos Tensor/CUDA en GPUs NVIDIA RTX."
        )

    def select_video(self):
        file_path = filedialog.askopenfilename(
            title="Selecciona el video",
            filetypes=[("Video Files", "*.mp4 *.mkv *.avi *.mov")]
        )
        if file_path:
            self.input_path = file_path
            filename = os.path.basename(file_path)

            cap = cv2.VideoCapture(file_path)
            ret, frame = cap.read()
            self.total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.video_fps = cap.get(cv2.CAP_PROP_FPS)
            if self.video_fps <= 0:
                self.video_fps = 30.0

            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()

            if ret:
                self.sample_orig_frame = frame.copy()
                self.show_preview(frame, self.lbl_preview_in)
                self.show_preview(frame, self.lbl_preview_timeline)

            self.lbl_file_info.configure(text=f"Archivo: {filename} ({w}x{h} @ {self.video_fps:.1f} fps)")

            self.frame_in = 0
            self.frame_out = self.total_video_frames
            self.slider_scrubber.configure(to=max(1, self.total_video_frames - 1))
            self.slider_scrubber.set(0)
            self.update_trim_text()

            if not self.output_dir:
                self.output_dir = os.path.dirname(file_path)
                self.lbl_dest_info.configure(text=f"Destino: {self.output_dir}")

    def on_scrubber_move(self, value):
        if not self.input_path or self.total_video_frames == 0:
            return

        target_frame = int(value)
        cap = cv2.VideoCapture(self.input_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        ret, frame = cap.read()
        cap.release()

        if ret:
            self.show_preview(frame, self.lbl_preview_timeline)

    def set_mark_in(self):
        curr = int(self.slider_scrubber.get())
        if curr < self.frame_out:
            self.frame_in = curr
            self.update_trim_text()

    def set_mark_out(self):
        curr = int(self.slider_scrubber.get())
        if curr > self.frame_in:
            self.frame_out = curr
            self.update_trim_text()

    def update_trim_text(self):
        if self.total_video_frames > 0:
            in_sec = self.frame_in / self.video_fps
            out_sec = self.frame_out / self.video_fps
            dur_sec = out_sec - in_sec
            self.lbl_trim_summary.configure(
                text=f"IN: {in_sec:.1f}s | OUT: {out_sec:.1f}s | Duración: {dur_sec:.1f}s ({self.frame_out - self.frame_in} frames)"
            )

    def apply_trim_and_switch(self):
        self.update_trim_text()
        self.tabview.set(" Principal / Render ")

    def select_export_dir(self):
        folder = filedialog.askdirectory(title="Selecciona la carpeta de destino")
        if folder:
            self.output_dir = folder
            self.lbl_dest_info.configure(text=f"Destino: {folder}")

    def show_preview(self, cv2_frame, label_widget):
        rgb_frame = cv2.cvtColor(cv2_frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb_frame)
        img.thumbnail((380, 210))
        ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=img.size)
        label_widget.configure(image=ctk_img, text="")

    def init_model(self, model_type):
        if self.model is None or self.current_model_type != model_type:
            self.after(0, lambda: self.lbl_status.configure(text=f"Cargando perfil AI ({model_type}) en VRAM..."))

            file_name, url = MODEL_FILES[model_type]
            local_path = resource_path(os.path.join("weights", file_name))

            # FIX 2: usar el modelo local empaquetado. Solo se descarga en modo desarrollo (PyCharm).
            if os.path.exists(local_path):
                model_path = local_path
            elif getattr(sys, "frozen", False):
                raise FileNotFoundError(
                    f"No se encontró el modelo empaquetado:\n{local_path}\n\n"
                    "Vuelve a compilar incluyendo la carpeta 'weights' (ver build.bat)."
                )
            else:
                model_path = url

            model_arch = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)

            self.model = RealESRGANer(
                scale=4,
                model_path=model_path,
                model=model_arch,
                tile=300,
                tile_pad=10,
                pre_pad=0,
                half=torch.cuda.is_available(),
                device=self.device
            )
            self.current_model_type = model_type

    def open_comparison_window(self):
        if self.sample_orig_frame is not None and self.sample_upscaled_frame is not None:
            ComparisonWindow(self, self.sample_orig_frame, self.sample_upscaled_frame)

    def toggle_processing(self):
        if self.is_processing:
            self.stop_requested = True
            self.lbl_status.configure(text="Deteniendo renderizado...")
            return

        if not self.input_path:
            messagebox.showwarning("Atención", "Por favor selecciona un video de entrada.")
            return

        scale_val = int(self.scale_var.get())
        model_type_val = self.model_var.get()
        is_test_mode = self.test_mode_var.get()
        use_denoise = self.denoise_var.get()
        include_audio = self.audio_var.get()

        self.is_processing = True
        self.stop_requested = False

        # Cambiar a la pestaña de Render y bloquear controles de Timeline
        self.tabview.set(" Principal / Render ")
        self.slider_scrubber.configure(state="disabled")
        self.btn_set_in.configure(state="disabled")
        self.btn_set_out.configure(state="disabled")
        self.btn_apply_trim.configure(state="disabled")

        self.btn_process.configure(text="DETENER RENDERIZADO", fg_color="#C0392B", hover_color="#962D22")
        self.btn_select_video.configure(state="disabled")
        self.btn_select_dest.configure(state="disabled")
        self.btn_compare.configure(state="disabled")

        threading.Thread(
            target=self.process_video,
            args=(scale_val, model_type_val, is_test_mode, use_denoise, include_audio),
            daemon=True
        ).start()

    def process_video(self, scale_factor, model_type, is_test_mode, use_denoise, include_audio):
        temp_upscaled = ""
        out = None
        try:
            self.init_model(model_type)

            base_name = os.path.splitext(os.path.basename(self.input_path))[0]
            suffix = "_TEST_5S" if is_test_mode else f"_{scale_factor}X"
            temp_upscaled = os.path.join(self.output_dir, f"{base_name}_temp_render.mp4")
            final_output = os.path.join(self.output_dir, f"{base_name}_RTX{suffix}.mp4")

            cap = cv2.VideoCapture(self.input_path)
            if not cap.isOpened():
                raise RuntimeError(f"No se pudo abrir el video de entrada: {self.input_path}")

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps <= 0:
                fps = 30.0

            start_f = self.frame_in
            end_f = self.frame_out if self.frame_out > 0 else total_frames

            if is_test_mode:
                end_f = min(end_f, start_f + int(fps * 5))

            frames_to_process = max(1, end_f - start_f)

            # Forzar dimensiones estrictamente como enteros (int) para prevenir NoneType en VideoWriter
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            out_w = int(width * scale_factor)
            out_h = int(height * scale_factor)

            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(temp_upscaled, fourcc, fps, (out_w, out_h))

            # Validación antes de comenzar a procesar fotogramas.
            if out is None:
                raise RuntimeError(
                    "OpenCV devolvió None al crear VideoWriter. "
                    "No se puede escribir el video temporal."
                )
            if not out.isOpened():
                out.release()
                out = None
                raise RuntimeError(
                    "OpenCV no pudo abrir el codificador MP4 (mp4v). "
                    "Prueba guardar en una carpeta local con espacio libre "
                    "y comprueba que OpenCV pueda escribir archivos MP4."
                )

            cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

            count = 0
            start_time = time.time()

            while cap.isOpened() and count < frames_to_process:
                if self.stop_requested:
                    break

                ret, frame = cap.read()
                if not ret:
                    break

                if use_denoise:
                    frame = cv2.fastNlMeansDenoisingColored(frame, None, 3, 3, 7, 21)

                output_frame, _ = self.model.enhance(frame, outscale=scale_factor)

                if out is None:
                    raise RuntimeError(
                        "El codificador de video no está inicializado "
                        "antes de escribir el fotograma."
                    )
                if output_frame is None:
                    raise RuntimeError(
                        f"Real-ESRGAN no generó el fotograma {count + 1}."
                    )

                # VideoWriter requiere que todos los fotogramas tengan
                # exactamente el tamaño configurado al abrirlo.
                if output_frame.shape[1] != out_w or output_frame.shape[0] != out_h:
                    output_frame = cv2.resize(
                        output_frame, (out_w, out_h),
                        interpolation=cv2.INTER_LANCZOS4
                    )

                out.write(output_frame)

                if count == 0:
                    self.sample_orig_frame = frame.copy()
                    self.sample_upscaled_frame = output_frame.copy()

                count += 1
                progress = count / frames_to_process

                elapsed_time = time.time() - start_time
                current_fps = count / elapsed_time if elapsed_time > 0 else 0
                remaining_time = (frames_to_process - count) / current_fps if current_fps > 0 else 0

                # Actualizaciones fluidas en UI
                self.after(0, lambda p=progress,
                                     s=f"Frame {count}/{frames_to_process} ({(progress * 100):.1f}%) | Speed: {current_fps:.1f} fps | ETA: {int(remaining_time)}s": (
                    self.progress_bar.set(p),
                    self.lbl_status.configure(text=s)
                ))

                # Actualizar previsualización cada 10 frames para mayor fluidez
                if count % 10 == 0:
                    preview_copy = output_frame.copy()
                    self.after(0, lambda f=preview_copy: self.show_preview(f, self.lbl_preview_out))

            cap.release()
            if out:
                out.release()

            if self.stop_requested:
                self.after(0, lambda: self.lbl_status.configure(text="Renderizado cancelado por el usuario."))
                if os.path.exists(temp_upscaled):
                    os.remove(temp_upscaled)
                return

            # MANEJO Y PROCESAMIENTO DE AUDIO CON FFMPEG (ROBUSTO PARA PYINSTALLER)
            if include_audio:
                self.after(0, lambda: self.lbl_status.configure(text="Sincronizando pistas de audio con FFmpeg..."))

                # Detección automática del binario FFmpeg empaquetado o local
                ffmpeg_binary = resource_path('ffmpeg.exe')
                if not os.path.exists(ffmpeg_binary):
                    ffmpeg_binary = 'ffmpeg'

                start_sec = start_f / fps
                duration_sec = frames_to_process / fps

                ffmpeg_args = [
                    ffmpeg_binary, '-y',
                    '-ss', str(start_sec),
                    '-i', self.input_path,
                    '-i', temp_upscaled,
                    '-t', str(duration_sec),
                    '-c:v', 'copy',
                    '-c:a', 'aac',
                    '-map', '1:v:0',
                    '-map', '0:a:0?',
                    final_output
                ]

                try:
                    # FIX 3: sin consola, stdin inválido rompe subprocess y se abre una ventana negra.
                    subprocess.run(
                        ffmpeg_args,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        stdin=subprocess.DEVNULL,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                        check=True
                    )
                    if os.path.exists(temp_upscaled):
                        os.remove(temp_upscaled)
                except (FileNotFoundError, subprocess.CalledProcessError, OSError):
                    # Fallback de seguridad: Si FFmpeg falla, exporta el video mudo sin romper
                    if os.path.exists(final_output):
                        os.remove(final_output)
                    os.rename(temp_upscaled, final_output)
            else:
                # Exportar directo el video mudo
                if os.path.exists(final_output):
                    os.remove(final_output)
                os.rename(temp_upscaled, final_output)

            self.after(0, lambda: [
                self.lbl_status.configure(text="¡Proceso completado con éxito!"),
                self.btn_compare.configure(state="normal"),
                messagebox.showinfo("Éxito", f"Video reescalado guardado en:\n{final_output}")
            ])

        except Exception as e:
            if out:
                try:
                    out.release()
                except Exception:
                    pass

            # FIX 4: capturar el mensaje ahora (la variable 'e' se borra al salir del except,
            # y el lambda corre después en el hilo de la UI).
            err_text = str(e)
            log_path = write_error_log()
            log_info = f"\n\nDetalle técnico guardado en:\n{log_path}" if log_path else ""

            self.after(0, lambda msg=err_text, extra=log_info: messagebox.showerror(
                "Error", f"Ocurrió un error durante el render:\n{msg}{extra}"))
            self.after(0, lambda: self.lbl_status.configure(text="Error durante el render"))

        finally:
            self.is_processing = False
            self.stop_requested = False
            # Reactivar controles de UI y Timeline al finalizar
            self.after(0, lambda: [
                self.slider_scrubber.configure(state="normal"),
                self.btn_set_in.configure(state="normal"),
                self.btn_set_out.configure(state="normal"),
                self.btn_apply_trim.configure(state="normal"),
                self.btn_process.configure(text="REESCALAR Y MEJORAR VIDEO CON RTX", fg_color="#107C41",
                                           hover_color="#0F6C38"),
                self.btn_select_video.configure(state="normal"),
                self.btn_select_dest.configure(state="normal")
            ])


if __name__ == "__main__":
    multiprocessing.freeze_support()
    app = RTXVideoUpscalerApp()
    app.mainloop()