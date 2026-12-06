<div align="center">

# NeuroScale Studio

**Reescalado de video con IA en tu GPU NVIDIA: lleva tus clips a 1080p, 2K o 4K desde una interfaz de escritorio.**

![Licencia: GPL v3](https://img.shields.io/badge/licencia-GPLv3-blue.svg)
![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)
![Windows](https://img.shields.io/badge/plataforma-Windows-0078D6?logo=windows&logoColor=white)
![NVIDIA CUDA](https://img.shields.io/badge/GPU-NVIDIA%20CUDA-76B900?logo=nvidia&logoColor=white)
![Real-ESRGAN](https://img.shields.io/badge/motor-Real--ESRGAN-14b8a6)

**Español** · [English](README.en.md)

</div>

---

NeuroScale Studio es una aplicación de escritorio para **editores de video** que necesitan rescatar material en baja resolución. Usa los modelos **Real-ESRGAN** sobre la GPU (PyTorch + CUDA) para reconstruir detalle fotograma a fotograma y codifica el resultado con **FFmpeg NVENC**, conservando el audio y el color correcto.
Creado por **César Neftalí Ureña** — © 2026, software libre bajo GPL v3. Sello: Kimera Studio.

> Nació como *RTX AI Video Enhancer Pro*; algunas ventanas del programa todavía muestran ese nombre.

## Características

**Reescalado con IA**
- Salida por objetivo: **1080p, 2K o 4K**, conservando la proporción original.
- Cuatro perfiles de modelo:
  | Perfil | Ideal para |
  |---|---|
  | General / Real | Video real, juegos y grabaciones de pantalla. Máxima calidad. |
  | General rápido | Mucho más rápido, buena calidad con menos carga de GPU. |
  | Anime / 2D Graphics | Líneas limpias y colores planos. Máxima calidad. |
  | Anime video (rápido) | Anime en movimiento, más consistencia entre fotogramas. |
- Preajustes **Fiel / Balance / Detalle**.

**Cadena de calidad de imagen**
- Limpieza de ruido previa, intensidad de la IA, nitidez, estabilizador de parpadeo y grano/textura.

**Codificación profesional**
- Decodifica y codifica con FFmpeg: **NVENC H.264 / HEVC** (con respaldo por software).
- Color **BT.709** correcto y audio mezclado en una sola pasada.

**Seguridad de la GPU**
- Tamaño de *tile* automático según la VRAM libre.
- Recuperación automática si se agota la memoria de video.
- Límite de temperatura y monitor de GPU en vivo (vía `nvidia-smi`).
- Modos de potencia y opción para evitar que Windows se suspenda durante renders largos.

**Timeline de edición**
- Forma de onda de audio, tira de miniaturas, zoom.
- Marcadores **IN / OUT** para procesar solo un tramo.
- **Modo prueba** de 5 segundos para validar ajustes antes del render completo.

## Requisitos

| | Mínimo |
|---|---|
| Sistema | Windows 10 / 11 de 64 bits |
| GPU | NVIDIA con CUDA (serie GTX 10 o superior; recomendado RTX con 6 GB+ de VRAM) |
| Drivers | NVIDIA recientes (compatibles con CUDA 11.8) |
| Disco | ~6 GB para el programa, más espacio para los videos de salida |

## Descargar y usar (versión compilada)

1. Ve a [**Releases**](../../releases) y descarga `NeuroScale_Studio_v4.5.7z` (~1.7 GB; descomprimido ocupa ~5 GB por las librerías de CUDA).
2. Descomprímelo con [7-Zip](https://www.7-zip.org/).
3. Abre la carpeta extraída y ejecuta el `.exe` (`NeuroScale_Studio.exe`; en la v4.5 se llama `RTX_AI_Video_Enhancer.exe`).

> Mueve o comparte siempre la **carpeta completa**: el `.exe` necesita la subcarpeta `_internal` (librerías, modelos y FFmpeg).

## Ejecutar desde el código

```powershell
git clone https://github.com/sIthSixx/NeuroScale-Studio.git
cd NeuroScale-Studio
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
.\tools\install_deps.ps1
python neuroscale_studio.py
```

`install_deps.ps1` instala PyTorch con CUDA y corrige `basicsr` (su instalador no funciona tal cual en Python 3.13).

- **FFmpeg:** coloca `ffmpeg.exe` junto a `neuroscale_studio.py` o tenlo en el `PATH`.
- **Modelos:** en modo desarrollo se descargan solos la primera vez desde las releases oficiales de Real-ESRGAN.

## Compilar el ejecutable

1. Crea la carpeta `weights` y descarga los modelos:
   ```powershell
   mkdir weights
   curl.exe -L --ssl-no-revoke -o "weights\RealESRGAN_x4plus.pth" "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
   curl.exe -L --ssl-no-revoke -o "weights\RealESRGAN_x4plus_anime_6B.pth" "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth"
   ```
   Tamaños esperados: 67,040,989 y 17,938,799 bytes. Un archivo de pocos bytes significa que la descarga falló.
2. Copia `ffmpeg.exe` a la carpeta del repositorio.
3. Con el entorno virtual activo: `.\tools\install_deps.ps1 -Build` (añade PyInstaller) y luego `.\build.ps1`.

El resultado queda en `dist\NeuroScale_Studio\`.

### Compilación automática en GitHub

Al subir una etiqueta de versión, GitHub Actions compila el programa en Windows y publica `NeuroScale_Studio_vX.Y.7z` en Releases (descarga PyTorch, los modelos y FFmpeg por su cuenta):

```powershell
git tag v4.6
git push origin v4.6
```

Desde la pestaña **Actions → Compilar y publicar → Run workflow** se puede compilar de prueba sin publicar nada. La documentación técnica de compilación (problemas encontrados y sus soluciones) está en [`docs/`](docs/).

## Solución de problemas

| Síntoma | Qué revisar |
|---|---|
| Error durante el render | El detalle completo se guarda en `%USERPROFILE%\rtx_enhancer_error.log`. |
| "Falta el modelo … en la carpeta weights" | Copia el `.pth` a `weights\` junto al `.exe` o dentro de `_internal\weights`. |
| Video sin audio | Comprueba que `ffmpeg.exe` esté disponible y que el original tenga pista de audio. |
| El `.exe` se cierra al abrir | Compila una vez sin `--windowed` para ver el error en consola. |
| Monitor de GPU no disponible | `nvidia-smi` no se encontró; reinstala los drivers de NVIDIA. |

## Historial de versiones

| Versión | Hitos |
|---|---|
| 0.1 Alfa | Primer prototipo: Real-ESRGAN + interfaz CustomTkinter. |
| 3.5 Stable | Versión compilada estable: arreglos para PyInstaller, modelos empaquetados, comparador antes/después, recorte IN/OUT. |
| 4.0 Studio Suite | Rediseño completo: salida por objetivo (1080p/2K/4K), FFmpeg NVENC, cadena de calidad, seguridad de GPU, timeline con forma de onda. |
| 4.5 | Compilación final publicada en Releases. |

Cada versión del código tiene su etiqueta (`v0.1-alfa`, `v3.5`, `v4.0-demo`, `v4.0`): en GitHub, abre el selector de rama, elige la pestaña **Tags** y verás el código tal como era en esa versión. La compilación lista para usar está en [Releases](../../releases).

## Colaborar

Los *issues* y *pull requests* son bienvenidos, en español o en inglés. Si reportas un error, indica tu GPU, la versión del driver y los pasos para reproducirlo, y adjunta `rtx_enhancer_error.log` si existe.

## Créditos

- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) y [BasicSR](https://github.com/XPixelGroup/BasicSR) de Xintao Wang et al. (BSD-3-Clause): motor y modelos de reescalado.
- [PyTorch](https://pytorch.org/): inferencia en GPU.
- [FFmpeg](https://ffmpeg.org/): decodificación y codificación de video ([código fuente](https://ffmpeg.org/download.html#get-sources)).
- [CustomTkinter](https://github.com/TomSchimansky/CustomTkinter): interfaz gráfica.
- [OpenCV](https://opencv.org/) y [NumPy](https://numpy.org/).

NVIDIA, RTX y CUDA son marcas de NVIDIA Corporation. Este proyecto no está afiliado a NVIDIA.

## Licencia

Distribuido bajo la **GNU General Public License v3.0**. Puedes usarlo, estudiarlo, modificarlo y redistribuirlo, siempre que las versiones derivadas mantengan la misma licencia y su código abierto. Consulta [`LICENSE`](LICENSE).

## Autor

**César Neftalí Ureña**, editor de video y artista VFX · Kimera Studio · [@sIthSixx](https://github.com/sIthSixx)

Copyright © 2026 César Neftalí Ureña.
