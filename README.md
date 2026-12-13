<div align="center">

# NeuroScale Studio

**Reescalado de video con IA para editores: lleva tus clips a 1080p, 2K o 4K con cualquier tarjeta gráfica.**

![Licencia: GPL v3](https://img.shields.io/badge/licencia-GPLv3-blue.svg)
![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)
![Windows](https://img.shields.io/badge/plataforma-Windows%2010%20%2F%2011-0078D6?logo=windows&logoColor=white)
![GPU](https://img.shields.io/badge/GPU-NVIDIA%20%C2%B7%20AMD%20%C2%B7%20Intel-14b8a6)
![Real-ESRGAN](https://img.shields.io/badge/modelos-Real--ESRGAN-14b8a6)

**Español** · [English](README.en.md)

</div>

---

NeuroScale Studio es una aplicación de escritorio para **editores de video** que necesitan rescatar material en baja resolución. Reconstruye el detalle fotograma a fotograma con los modelos **Real-ESRGAN** y guarda el resultado con **FFmpeg**, conservando el audio y el color correcto.

Desde la versión 5.0 la IA funciona con **ONNX Runtime + DirectML**: usa la tarjeta gráfica que tengas (NVIDIA, AMD o Intel) y, si no hay ninguna compatible, el procesador.

Creado por **César Neftalí Ureña** — © 2026, software libre bajo GPL v3. Sello: Kimera Studio.

## Características

**Reescalado con IA**
- Salida por objetivo: **1080p, 2K o 4K**, conservando la proporción original.
- Cuatro modelos:
  | Modelo | Ideal para |
  |---|---|
  | General | Video real, juegos y grabaciones de pantalla. Máxima calidad. |
  | General rápido | Mucho más rápido, buena calidad con menos carga. |
  | Anime | Líneas limpias y colores planos. Máxima calidad. |
  | Anime video | Anime en movimiento, muy rápido y estable entre fotogramas. |
- Si basta con duplicar el tamaño, se usa el modelo ×2 (más fiel y más rápido).
- Preajustes **Fiel / Balance / Detalle**.

**Calidad de imagen**
- Limpieza de bloques y ruido antes de la IA, intensidad de la IA, nitidez, estabilizador de parpadeo y grano.
- Vista previa de la IA en el fotograma actual, con vista **Original / Dividido / IA** y zoom al 100 %.

**Exportar**
- **MP4 H.264**, **MP4 HEVC** o **MOV ProRes 422 HQ** (para seguir editando).
- Codificador por hardware de tu tarjeta (NVIDIA NVENC, AMD AMF, Intel Quick Sync) o por software si no hay.
- Color **BT.709** correcto y audio en una sola pasada.

**Trabajo cómodo**
- Lista de clips: añade varios videos y reescálalos todos seguidos.
- Timeline con miniaturas y forma de onda, marcas **IN / OUT** para procesar solo un tramo.
- **Probar 5 s** para comprobar los ajustes antes del render completo.
- Botón de actualización en la barra superior: descarga e instala la versión nueva sin salir del programa.

**Cuida tu equipo**
- Tamaño de bloque automático según la memoria de la tarjeta, y recuperación si se agota.
- Modos de potencia **Eco / Equilibrado / Máximo**, límite de temperatura (NVIDIA) y monitor en vivo.
- Opción para que Windows no se suspenda durante renders largos.

## Velocidad medida

Portátil con RTX 3060 (6 GB), clip de 856×480 a 1080p:

| Modelo | v4.5 | v5.0 |
|---|---|---|
| General | 0,44 fps · 4,2 GB · 77 °C | **0,80 fps · 2,2 GB · 64 °C** |
| General rápido | 4,5 fps | **11 fps** |

La imagen es prácticamente idéntica a la de los modelos originales (49 dB PSNR frente a PyTorch: la diferencia no se ve). También se probó en una gráfica integrada Intel UHD.

## Requisitos

| | Mínimo |
|---|---|
| Sistema | Windows 10 / 11 de 64 bits |
| Tarjeta gráfica | Cualquiera compatible con DirectX 12 (NVIDIA, AMD o Intel). Sin ella funciona con el procesador, mucho más lento. Recomendado: 4 GB de memoria de video o más. |
| Disco | ~700 MB para el programa, más espacio para los videos de salida |

## Descargar

En [**Releases**](../../releases) hay dos opciones:

- **`NeuroScale_Studio_vX.Y_installer.exe`** (recomendado): instala el programa, crea los accesos directos y permite actualizar desde el botón del programa.
- **`NeuroScale_Studio_vX.Y_Portable.zip`**: descomprime y ejecuta `NeuroScale Studio.exe`. Mueve siempre la carpeta completa.

Todo va incluido: modelos de IA y FFmpeg. No hace falta instalar nada más.

## Ejecutar desde el código

```powershell
git clone https://github.com/sIthSixx/NeuroScale-Studio.git
cd NeuroScale-Studio
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
.\tools\install_deps.ps1 -Build
.\tools\get_models.ps1
.\tools\get_ffmpeg.ps1
python neuroscale_studio.py
```

- `get_models.ps1` descarga los pesos oficiales de Real-ESRGAN y los convierte a ONNX en `models\` (necesita PyTorch, que solo se usa para esta conversión).
- `get_ffmpeg.ps1` deja FFmpeg en `ffmpeg\`. Si ya tienes FFmpeg en el `PATH`, también sirve.

### Estructura

| Archivo | Qué hace |
|---|---|
| `neuroscale_studio.py` | Punto de arranque. |
| `neuroscale/engine.py` | Motor de IA (ONNX Runtime: DirectML o procesador). |
| `neuroscale/render.py` | Render en hilos: FFmpeg → IA → retoques → FFmpeg. |
| `neuroscale/media.py` | Información de video, codificadores y audio. |
| `neuroscale/gpu.py` | Tarjetas gráficas y monitor de temperatura. |
| `neuroscale/updater.py` | Actualizaciones desde GitHub Releases. |
| `neuroscale/selftest.py` | Prueba automática del ejecutable. |
| `neuroscale/ui/` | Interfaz (CustomTkinter). |
| `tools/export_onnx.py` | Conversión de los modelos a ONNX. |

## Compilar

Con el entorno anterior listo:

```powershell
.\build.ps1
iscc installer.iss
```

`build.ps1` deja el programa en `dist\NeuroScale Studio\`; Inno Setup crea el instalador en `Output\`. Para comprobar un ejecutable sin abrir la ventana: `"NeuroScale Studio.exe" --selftest` (escribe `selftest.log` en `%APPDATA%\NeuroScale Studio`).

### Compilación automática en GitHub

Al subir una etiqueta de versión, GitHub Actions compila, prueba el ejecutable y publica el instalador y el zip portable en Releases:

```powershell
git tag v5.0
git push origin v5.0
```

La etiqueta debe coincidir con `APP_VERSION` de `neuroscale/paths.py`. Desde **Actions → Compilar y publicar → Run workflow** se puede compilar de prueba sin publicar nada.

## Solución de problemas

| Síntoma | Qué revisar |
|---|---|
| Error durante el render | El detalle se guarda en `%APPDATA%\NeuroScale Studio\errores.log` (menú ☰ → Abrir carpeta de registros). |
| Va muy lento | Mira en la barra superior qué dispositivo usa. Si dice «Procesador», actualiza los drivers de la tarjeta o elígela en Ajustes. |
| La imagen sale rara con una tarjeta concreta | El programa cambia solo a precisión completa si detecta resultados rotos; si persiste, elige «Procesador» en Ajustes y abre un *issue*. |
| No aparece la temperatura | Solo las tarjetas NVIDIA la informan; en AMD e Intel se muestran uso y memoria. |

## Historial de versiones

| Versión | Hitos |
|---|---|
| 0.1 Alfa | Primer prototipo: Real-ESRGAN + interfaz CustomTkinter. |
| 3.5 Stable | Versión compilada estable: modelos empaquetados, comparador antes/después, recorte IN/OUT. |
| 4.0 Studio Suite | Salida por objetivo (1080p/2K/4K), FFmpeg NVENC, cadena de calidad, timeline con forma de onda. |
| 4.5 | Compilación final con PyTorch + CUDA. |
| 5.0 | Motor nuevo para cualquier tarjeta (ONNX Runtime + DirectML), interfaz nueva, lista de clips, ProRes, instalador y actualizaciones desde el programa. |

Cada versión del código tiene su etiqueta: en GitHub, abre el selector de rama, pestaña **Tags**.

## Colaborar

Los *issues* y *pull requests* son bienvenidos, en español o en inglés. Si reportas un error, indica tu tarjeta gráfica, la versión del driver y los pasos para reproducirlo, y adjunta `errores.log` si existe. El menú ☰ → Copiar informe del sistema también ayuda.

## Créditos

- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) y [BasicSR](https://github.com/XPixelGroup/BasicSR) de Xintao Wang et al. (BSD-3-Clause): modelos y arquitectura de reescalado.
- [ONNX Runtime](https://onnxruntime.ai/) con DirectML, de Microsoft (MIT): ejecución de la IA.
- [FFmpeg](https://ffmpeg.org/) (GPL), compilación de [BtbN](https://github.com/BtbN/FFmpeg-Builds): decodificación y codificación de video ([código fuente](https://ffmpeg.org/download.html#get-sources)).
- [CustomTkinter](https://github.com/TomSchimansky/CustomTkinter) (MIT): interfaz gráfica.
- [OpenCV](https://opencv.org/) (Apache 2.0), [NumPy](https://numpy.org/) (BSD) y [Pillow](https://python-pillow.org/) (MIT-CMU).

## Licencia

Distribuido bajo la **GNU General Public License v3.0**. Puedes usarlo, estudiarlo, modificarlo y redistribuirlo, siempre que las versiones derivadas mantengan la misma licencia y su código abierto. Consulta [`LICENSE`](LICENSE).

## Autor

**César Neftalí Ureña**, editor de video y artista VFX · Kimera Studio · [@sIthSixx](https://github.com/sIthSixx)

Copyright © 2026 César Neftalí Ureña.
