"""Arregla basicsr 1.4.2 para torchvision moderno.

basicsr importa `torchvision.transforms.functional_tensor`, que ya no existe en
torchvision 0.17+. La funcion que usa (rgb_to_grayscale) esta en
`torchvision.transforms.functional`. Es el mismo cambio que lleva la build v4.5.
"""
import importlib.util
import pathlib
import sys

spec = importlib.util.find_spec("basicsr")
if spec is None or not spec.submodule_search_locations:
    sys.exit("basicsr no esta instalado")

target = pathlib.Path(list(spec.submodule_search_locations)[0]) / "data" / "degradations.py"
text = target.read_text(encoding="utf-8")
old = "torchvision.transforms.functional_tensor import"
new = "torchvision.transforms.functional import"
if old in text:
    target.write_text(text.replace(old, new), encoding="utf-8")
    print(f"Parcheado: {target}")
elif new in text:
    print(f"Ya estaba parcheado: {target}")
else:
    sys.exit(f"No encontre la linea a parchear en {target}")
