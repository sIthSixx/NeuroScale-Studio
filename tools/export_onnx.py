# -*- coding: utf-8 -*-
"""Convierte los modelos Real-ESRGAN (.pth) a ONNX para el motor de NeuroScale Studio.

Uso (con PyTorch instalado, basta la versión CPU):
    python tools/export_onnx.py weights models

Crea, por cada modelo, <nombre>_fp32.onnx y <nombre>_fp16.onnx con entrada
"input" [1, alto, ancho, 3] y salida "output" [1, alto*escala, ancho*escala, 3],
ambas en BGR de 8 bits, igual que los fotogramas de FFmpeg/OpenCV: la conversión
de color y de números se hace dentro de la tarjeta.

Las arquitecturas RRDBNet y SRVGGNetCompact se copian aquí de BasicSR y
Real-ESRGAN (Xintao Wang et al., licencia BSD-3-Clause) para no depender de
esos paquetes. Los pesos son los publicados en
https://github.com/xinntao/Real-ESRGAN/releases (BSD-3-Clause).
"""
import os
import sys

import torch
from torch import nn
from torch.nn import functional as F


# --------------------------------------------------------------------------- RRDBNet (BasicSR)
class ResidualDenseBlock(nn.Module):
    def __init__(self, num_feat=64, num_grow_ch=32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, num_feat, num_grow_ch=32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x):
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


def pixel_unshuffle(x, scale):
    b, c, hh, hw = x.size()
    h, w = hh // scale, hw // scale
    x_view = x.view(b, c, h, scale, w, scale)
    return x_view.permute(0, 1, 3, 5, 2, 4).reshape(b, c * scale * scale, h, w)


class RRDBNet(nn.Module):
    def __init__(self, num_in_ch=3, num_out_ch=3, scale=4, num_feat=64, num_block=23, num_grow_ch=32):
        super().__init__()
        self.scale = scale
        if scale == 2:
            num_in_ch = num_in_ch * 4
        elif scale == 1:
            num_in_ch = num_in_ch * 16
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        if self.scale == 2:
            feat = pixel_unshuffle(x, scale=2)
        elif self.scale == 1:
            feat = pixel_unshuffle(x, scale=4)
        else:
            feat = x
        feat = self.conv_first(feat)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


# --------------------------------------------------------------------------- SRVGGNetCompact (Real-ESRGAN)
class SRVGGNetCompact(nn.Module):
    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=16, upscale=4):
        super().__init__()
        self.upscale = upscale
        self.body = nn.ModuleList()
        self.body.append(nn.Conv2d(num_in_ch, num_feat, 3, 1, 1))
        self.body.append(nn.PReLU(num_parameters=num_feat))
        for _ in range(num_conv):
            self.body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
            self.body.append(nn.PReLU(num_parameters=num_feat))
        self.body.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, x):
        out = x
        for layer in self.body:
            out = layer(out)
        out = self.upsampler(out)
        base = F.interpolate(x, scale_factor=self.upscale, mode="nearest")
        return out + base


# --------------------------------------------------------------------------- modelos
MODELS = {
    "RealESRGAN_x4plus": lambda: RRDBNet(scale=4, num_block=23),
    "RealESRGAN_x2plus": lambda: RRDBNet(scale=2, num_block=23),
    "RealESRGAN_x4plus_anime_6B": lambda: RRDBNet(scale=4, num_block=6),
    "realesr-general-x4v3": lambda: SRVGGNetCompact(num_conv=32, upscale=4),
    "realesr-general-wdn-x4v3": lambda: SRVGGNetCompact(num_conv=32, upscale=4),
    "realesr-animevideov3": lambda: SRVGGNetCompact(num_conv=16, upscale=4),
}


def load(name, weights_dir):
    net = MODELS[name]()
    state = torch.load(os.path.join(weights_dir, name + ".pth"), map_location="cpu", weights_only=True)
    state = state.get("params_ema", state.get("params", state))
    net.load_state_dict(state, strict=True)
    return net.eval()


class Wrapped(nn.Module):
    """BGR uint8 (1, H, W, 3) -> red -> BGR uint8 (1, H*s, W*s, 3)."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        x = x.permute(0, 3, 1, 2).flip(1).float() * (1.0 / 255.0)
        y = self.net(x).clamp(0.0, 1.0) * 255.0 + 0.5
        return y.flip(1).permute(0, 2, 3, 1).to(torch.uint8)


def export(name, weights_dir, out_dir):
    import onnx
    from onnx import numpy_helper  # noqa: F401  (comprueba que onnx esté completo)
    net = Wrapped(load(name, weights_dir)).eval()
    dummy = torch.randint(0, 255, (1, 64, 64, 3), dtype=torch.uint8)
    axes = {"input": {0: "batch", 1: "height", 2: "width"}, "output": {0: "batch", 1: "oheight", 2: "owidth"}}
    p32 = os.path.join(out_dir, f"{name}_fp32.onnx")
    torch.onnx.export(net, dummy, p32, input_names=["input"], output_names=["output"],
                      dynamic_axes=axes, opset_version=17, dynamo=False)
    # FP16: misma red en media precisión (entrada y salida también en float16)
    p16 = os.path.join(out_dir, f"{name}_fp16.onnx")
    _to_fp16(p32, p16)
    for p in (p32, p16):
        onnx.checker.check_model(p)
        print(f"  {os.path.basename(p)}  {os.path.getsize(p) / 1e6:.1f} MB")


def _to_fp16(src, dst):
    """Convierte pesos y cálculo a float16 manteniendo el grafo (entrada/salida float16)."""
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper, TensorProto
    m = onnx.load(src)
    g = m.graph
    for init in g.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init).astype(np.float16)
            init.CopyFrom(numpy_helper.from_array(arr, init.name))
    for node in g.node:
        if node.op_type == "Constant":
            for a in node.attribute:
                if a.name == "value" and a.t.data_type == TensorProto.FLOAT:
                    arr = numpy_helper.to_array(a.t).astype(np.float16)
                    a.t.CopyFrom(numpy_helper.from_array(arr))
        if node.op_type == "Cast":
            for a in node.attribute:
                if a.name == "to" and a.i == TensorProto.FLOAT:
                    a.i = TensorProto.FLOAT16
    # Resize usa "scales" en float32 por norma: se dejan en float32
    keep32 = set()
    for node in g.node:
        if node.op_type == "Resize" and len(node.input) >= 3 and node.input[2]:
            keep32.add(node.input[2])
    for init in g.initializer:
        if init.name in keep32 and init.data_type == TensorProto.FLOAT16:
            init.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float32), init.name))
    for node in g.node:
        if node.op_type == "Constant" and node.output[0] in keep32:
            for a in node.attribute:
                if a.name == "value" and a.t.data_type == TensorProto.FLOAT16:
                    a.t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(a.t).astype(np.float32)))
    for vi in list(g.input) + list(g.output):
        if vi.type.tensor_type.elem_type == TensorProto.FLOAT:
            vi.type.tensor_type.elem_type = TensorProto.FLOAT16
    del g.value_info[:]
    onnx.save(m, dst)


if __name__ == "__main__":
    wdir = sys.argv[1] if len(sys.argv) > 1 else "weights"
    odir = sys.argv[2] if len(sys.argv) > 2 else "models"
    names = sys.argv[3:] or [n for n in MODELS if os.path.exists(os.path.join(wdir, n + ".pth"))]
    os.makedirs(odir, exist_ok=True)
    for n in names:
        print(n)
        export(n, wdir, odir)
