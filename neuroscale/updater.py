# -*- coding: utf-8 -*-
"""Actualización desde GitHub Releases, dentro de la interfaz (botón en la barra superior).

- check() consulta la última versión publicada (sin cuenta ni servidor propio).
- download() baja el instalador y comprueba su tamaño y su huella SHA-256.
- launch_installer() lo ejecuta en silencio: el instalador cierra NeuroScale,
  lo actualiza en su sitio y lo vuelve a abrir.
En la versión portable el botón abre la página de descarga.
"""
import hashlib
import json
import os
import re
import sys
import tempfile
import urllib.request

from .paths import APP_NAME, APP_VERSION, REPO

USER_AGENT = f"NeuroScaleStudio/{APP_VERSION}"


def version_tuple(text):
    return tuple(int(n) for n in re.findall(r"\d+", text or "")[:4])


def is_newer(remote, local):
    a, b = version_tuple(remote), version_tuple(local)
    if not a or not b:
        return False
    n = max(len(a), len(b))
    return a + (0,) * (n - len(a)) > b + (0,) * (n - len(b))


def install_dir():
    """Carpeta del programa si se instaló con el instalador; None si es portable o desarrollo."""
    if not getattr(sys, "frozen", False):
        return None
    folder = os.path.dirname(sys.executable)
    return folder if os.path.exists(os.path.join(folder, "unins000.exe")) else None


def _open(url, timeout):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"})
    return urllib.request.urlopen(req, timeout=timeout)


def check(timeout=15):
    """Devuelve un dict con la versión nueva, o None si ya es la última. Lanza excepción si falla."""
    with _open(f"https://api.github.com/repos/{REPO}/releases/latest", timeout) as r:
        data = json.loads(r.read().decode("utf-8"))
    tag = data.get("tag_name", "")
    if not is_newer(tag, APP_VERSION):
        return None
    info = {"version": ".".join(str(n) for n in version_tuple(tag)), "tag": tag,
            "page": data.get("html_url") or f"https://github.com/{REPO}/releases/latest",
            "notes": data.get("body") or "", "installer": None}
    for asset in data.get("assets", []):
        name = asset.get("name", "")
        digest = asset.get("digest") or ""
        if name.lower().endswith("_installer.exe"):
            info["installer"] = {"name": name, "url": asset.get("browser_download_url"),
                                 "size": int(asset.get("size") or 0),
                                 "sha256": digest[7:].lower() if digest.startswith("sha256:") else ""}
    return info


def download(asset, progress=None, cancelled=None):
    """Descarga el instalador a la carpeta temporal y devuelve su ruta verificada."""
    dest = os.path.join(tempfile.gettempdir(), APP_NAME.replace(" ", ""))
    os.makedirs(dest, exist_ok=True)
    final = os.path.join(dest, asset["name"])
    part = final + ".part"
    sha = hashlib.sha256()
    got = 0
    try:
        with _open(asset["url"], 60) as r, open(part, "wb") as fh:
            total = asset.get("size") or int(r.headers.get("Content-Length") or 0)
            while True:
                if cancelled and cancelled():
                    raise RuntimeError("Descarga cancelada.")
                chunk = r.read(1 << 18)
                if not chunk:
                    break
                fh.write(chunk)
                sha.update(chunk)
                got += len(chunk)
                if progress:
                    progress(got, total)
        if asset.get("size") and got != asset["size"]:
            raise RuntimeError(f"Descarga incompleta ({got} de {asset['size']} bytes).")
        if asset.get("sha256") and sha.hexdigest() != asset["sha256"]:
            raise RuntimeError("El archivo descargado no coincide con el publicado (SHA-256).")
        os.replace(part, final)
        return final
    except BaseException:
        try:
            os.remove(part)
        except OSError:
            pass
        raise


def launch_installer(path):
    """Ejecuta el instalador en silencio. Lanza OSError si el usuario cancela el aviso de Windows."""
    args = "/SILENT /SUPPRESSMSGBOXES /NORESTART /CLOSEAPPLICATIONS"
    cur = install_dir()
    program_files = [os.environ.get(k, "").lower() for k in ("ProgramFiles", "ProgramFiles(x86)")]
    if cur and not any(pf and cur.lower().startswith(pf) for pf in program_files):
        args += " /CURRENTUSER"
    os.startfile(path, "open", args)
