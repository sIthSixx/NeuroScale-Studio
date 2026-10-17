import os
import sys
import time
import threading
import subprocess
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


class RTXVideoUpscalerApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("RTX AI Video Enhancer")
        self.geometry("1000x700")
        self.minsize(900, 600)

        # Configuración de Hardware
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.is_processing = False
        self.model = None

        self.input_path = ""
        self.output_dir = ""

        self.build_ui()

    def build_ui(self):
        # Header / Status GPU
        self.top_frame = ctk.CTkFrame(self, height=50, corner_radius=0)
        self.top_frame.pack(fill="x", side="top", padx=10, pady=5)

        title_label = ctk.CTkLabel(
            self.top_frame, text="RTX AI VIDEO ENHANCER", font=ctk.CTkFont(size=18, weight="bold")
        )
        title_label.pack(side="left", padx=15)

        btn_about = ctk.CTkButton(
            self.top_frame, text="Acerca de", width=80, fg_color="#333333", hover_color="#444444",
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

        # Panel Principal (Split View)
        self.main_container = ctk.CTkFrame(self, fg_color="transparent")
        self.main_container.pack(fill="both", expand=True, padx=15, pady=10)

        self.main_container.grid_columnconfigure(0, weight=1)
        self.main_container.grid_columnconfigure(1, weight=1)
        self.main_container.grid_rowconfigure(0, weight=1)

        # LADO IZQUIERDO: INPUT / PREVIEW
        self.left_panel = ctk.CTkFrame(self.main_container)
        self.left_panel.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)

        self.lbl_input_header = ctk.CTkLabel(self.left_panel, text="Video Original (Entrada)",
                                             font=ctk.CTkFont(size=14, weight="bold"))
        self.lbl_input_header.pack(pady=10)

        self.preview_in_frame = ctk.CTkFrame(self.left_panel, fg_color="#101010", height=280)
        self.preview_in_frame.pack(fill="both", expand=True, padx=10, pady=5)

        self.lbl_preview_in = ctk.CTkLabel(self.preview_in_frame, text="Carga un video para comenzar")
        self.lbl_preview_in.pack(expand=True)

        self.btn_select_video = ctk.CTkButton(
            self.left_panel, text="Seleccionar Video Source", command=self.select_video
        )
        self.btn_select_video.pack(pady=10, padx=10)

        self.lbl_file_info = ctk.CTkLabel(self.left_panel, text="Sin archivo seleccionado", text_color="gray",
                                          font=ctk.CTkFont(size=11))
        self.lbl_file_info.pack(pady=2)

        # LADO DERECHO: OUTPUT / RESULT
        self.right_panel = ctk.CTkFrame(self.main_container)
        self.right_panel.grid(row=0, column=1, sticky="nsew", padx=5, pady=5)

        self.lbl_output_header = ctk.CTkLabel(self.right_panel, text="Resultado Reescalado",
                                              font=ctk.CTkFont(size=14, weight="bold"))
        self.lbl_output_header.pack(pady=10)

        self.preview_out_frame = ctk.CTkFrame(self.right_panel, fg_color="#101010", height=280)
        self.preview_out_frame.pack(fill="both", expand=True, padx=10, pady=5)

        self.lbl_preview_out = ctk.CTkLabel(self.preview_out_frame, text="Esperando render...")
        self.lbl_preview_out.pack(expand=True)

        self.btn_select_dest = ctk.CTkButton(
            self.right_panel, text="Elegir Carpeta de Exportación", fg_color="#333333", hover_color="#444444",
            command=self.select_export_dir
        )
        self.btn_select_dest.pack(pady=10, padx=10)

        self.lbl_dest_info = ctk.CTkLabel(self.right_panel, text="Destino: Misma carpeta de origen", text_color="gray",
                                          font=ctk.CTkFont(size=11))
        self.lbl_dest_info.pack(pady=2)

        # PANEL INFERIOR: CONTROLES & RENDER
        self.bottom_panel = ctk.CTkFrame(self, height=120)
        self.bottom_panel.pack(fill="x", side="bottom", padx=15, pady=10)

        self.progress_bar = ctk.CTkProgressBar(self.bottom_panel)
        self.progress_bar.pack(fill="x", padx=20, pady=(15, 5))
        self.progress_bar.set(0)

        self.lbl_status = ctk.CTkLabel(self.bottom_panel, text="Estado: En espera", font=ctk.CTkFont(size=12))
        self.lbl_status.pack(pady=2)

        self.btn_process = ctk.CTkButton(
            self.bottom_panel,
            text="REESCALAR Y MEJORAR VIDEO CON RTX",
            fg_color="#107C41",
            hover_color="#0F6C38",
            font=ctk.CTkFont(size=14, weight="bold"),
            height=40,
            command=self.start_processing_thread
        )
        self.btn_process.pack(fill="x", padx=20, pady=10)

    def show_about(self):
        messagebox.showinfo(
            "Acerca de RTX AI Video Enhancer",
            "RTX AI Video Enhancer\n"
            "Versión 1.0 (DLSS-SR / Real-ESRGAN)\n\n"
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
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            cap.release()

            if ret:
                self.show_preview(frame, self.lbl_preview_in)

            self.lbl_file_info.configure(text=f"Archivo: {filename} ({w}x{h} @ {fps:.1f} fps)")

            if not self.output_dir:
                self.output_dir = os.path.dirname(file_path)
                self.lbl_dest_info.configure(text=f"Destino: {self.output_dir}")

    def select_export_dir(self):
        folder = filedialog.askdirectory(title="Selecciona la carpeta de destino")
        if folder:
            self.output_dir = folder
            self.lbl_dest_info.configure(text=f"Destino: {folder}")

    def show_preview(self, cv2_frame, label_widget):
        rgb_frame = cv2.cvtColor(cv2_frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb_frame)
        img.thumbnail((400, 250))
        ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=img.size)
        label_widget.configure(image=ctk_img, text="")

    def init_model(self):
        if self.model is None:
            self.lbl_status.configure(text="Cargando modelo AI (Real-ESRGAN x4) en VRAM...")
            model_path = 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth'
            model_arch = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)

            self.model = RealESRGANer(
                scale=4,
                model_path=model_path,
                model=model_arch,
                tile=300,
                tile_pad=10,
                pre_pad=0,
                half=True,
                device=self.device
            )

    def start_processing_thread(self):
        if not self.input_path:
            messagebox.showwarning("Atención", "Por favor selecciona un video de entrada.")
            return

        if self.is_processing:
            return

        self.is_processing = True
        self.btn_process.configure(state="disabled", fg_color="#555555")
        self.btn_select_video.configure(state="disabled")
        self.btn_select_dest.configure(state="disabled")

        threading.Thread(target=self.process_video, daemon=True).start()

    def process_video(self):
        try:
            self.init_model()

            base_name = os.path.splitext(os.path.basename(self.input_path))[0]
            temp_upscaled = os.path.join(self.output_dir, f"{base_name}_temp_render.mp4")
            final_output = os.path.join(self.output_dir, f"{base_name}_RTX_4K.mp4")

            cap = cv2.VideoCapture(self.input_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            out_w, out_h = width * 4, height * 4

            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(temp_upscaled, fourcc, fps, (out_w, out_h))

            count = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                output_frame, _ = self.model.enhance(frame, outscale=4)
                out.write(output_frame)

                count += 1
                progress = count / total_frames
                self.progress_bar.set(progress)
                self.lbl_status.configure(text=f"Procesando frame {count} de {total_frames} ({(progress * 100):.1f}%)")

                if count % 15 == 0:
                    self.show_preview(output_frame, self.lbl_preview_out)

            cap.release()
            out.release()

            self.lbl_status.configure(text="Sincronizando audio con FFmpeg...")
            ffmpeg_cmd = [
                'ffmpeg', '-y',
                '-i', temp_upscaled,
                '-i', self.input_path,
                '-c:v', 'copy',
                '-c:a', 'aac',
                '-map', '0:v:0',
                '-map', '1:a:0?',
                final_output
            ]
            subprocess.run(ffmpeg_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

            if os.path.exists(temp_upscaled):
                os.remove(temp_upscaled)

            self.lbl_status.configure(text="¡Proceso completado con éxito!")
            messagebox.showinfo("Éxito", f"Video reescalado a 4K guardado en:\n{final_output}")

        except Exception as e:
            messagebox.showerror("Error", f"Ocurrió un error:\n{str(e)}")
            self.lbl_status.configure(text="Error durante el render")

        finally:
            self.is_processing = False
            self.btn_process.configure(state="normal", fg_color="#107C41")
            self.btn_select_video.configure(state="normal")
            self.btn_select_dest.configure(state="normal")


if __name__ == "__main__":
    app = RTXVideoUpscalerApp()
    app.mainloop()