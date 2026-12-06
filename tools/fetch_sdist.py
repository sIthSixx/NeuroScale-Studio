"""Descarga y descomprime el codigo fuente (sdist) de un paquete de PyPI sin ejecutar su setup.py.

Uso: python fetch_sdist.py <paquete> <version> <carpeta_destino>
"""
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

name, version, dest = sys.argv[1], sys.argv[2], Path(sys.argv[3])
dest.mkdir(parents=True, exist_ok=True)

with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/{version}/json") as r:
    info = json.load(r)
url = next(u["url"] for u in info["urls"] if u["packagetype"] == "sdist")

archive = dest / url.rsplit("/", 1)[-1]
urllib.request.urlretrieve(url, archive)
with tarfile.open(archive) as tar:
    tar.extractall(dest, filter="data")
print(f"Descargado y descomprimido: {archive.name}")
