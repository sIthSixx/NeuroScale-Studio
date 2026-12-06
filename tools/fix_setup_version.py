"""Corrige el get_version() de los setup.py de xinntao (basicsr, realesrgan...) para Python 3.13.

En Python 3.13, exec() ya no escribe en locals() de la funcion, asi que
`return locals()['__version__']` falla con KeyError. Se usa un diccionario propio.
"""
import re
import sys
from pathlib import Path

path = Path(sys.argv[1])
text = path.read_text(encoding="utf-8")
pattern = re.compile(
    r"exec\(compile\(f\.read\(\), version_file, 'exec'\)\)\s*\n(\s*)return locals\(\)\['__version__'\]"
)
fixed, n = pattern.subn(
    lambda m: "ns = {}\n" + m.group(1) + "    exec(compile(f.read(), version_file, 'exec'), ns)\n"
    + m.group(1) + "return ns['__version__']",
    text,
)
if n == 0:
    if "ns['__version__']" in text:
        print(f"Ya estaba corregido: {path}")
        sys.exit(0)
    sys.exit(f"No encontre get_version() a corregir en {path}")
path.write_text(fixed, encoding="utf-8")
print(f"Corregido: {path}")
