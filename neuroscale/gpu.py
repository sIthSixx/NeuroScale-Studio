# -*- coding: utf-8 -*-
"""Detección de tarjetas gráficas (cualquier marca) y monitor de temperatura/uso.

- Las tarjetas se listan con DXGI, el mismo sistema que usa DirectML, así que el
  índice de cada una es el que necesita el motor de IA.
- El monitor usa nvidia-smi en NVIDIA (temperatura, consumo, memoria y uso).
  En AMD e Intel usa los contadores de rendimiento de Windows (uso y memoria);
  Windows no da la temperatura de esas tarjetas, así que ahí el control de calor
  se hace con el modo de potencia.
"""
import ctypes
import os
import shutil
import subprocess
import threading
import time
from ctypes import wintypes

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
VENDORS = {0x10DE: "NVIDIA", 0x1002: "AMD", 0x1022: "AMD", 0x8086: "Intel", 0x1414: "Microsoft"}


class _LUID(ctypes.Structure):
    _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]


class _DXGI_ADAPTER_DESC1(ctypes.Structure):
    _fields_ = [("Description", wintypes.WCHAR * 128), ("VendorId", wintypes.UINT),
                ("DeviceId", wintypes.UINT), ("SubSysId", wintypes.UINT), ("Revision", wintypes.UINT),
                ("DedicatedVideoMemory", ctypes.c_size_t), ("DedicatedSystemMemory", ctypes.c_size_t),
                ("SharedSystemMemory", ctypes.c_size_t), ("AdapterLuid", _LUID), ("Flags", wintypes.UINT)]


class _GUID(ctypes.Structure):
    _fields_ = [("Data1", wintypes.DWORD), ("Data2", wintypes.WORD), ("Data3", wintypes.WORD),
                ("Data4", ctypes.c_ubyte * 8)]


def _guid(s):
    import uuid
    u = uuid.UUID(s)
    g = _GUID()
    g.Data1, g.Data2, g.Data3 = u.fields[0], u.fields[1], u.fields[2]
    for i, b in enumerate(u.bytes[8:]):
        g.Data4[i] = b
    return g


def _vcall(obj, index, restype, *argtypes):
    """Llama al método 'index' de la tabla virtual de un objeto COM."""
    vtbl = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(vtbl[index])


class Adapter:
    def __init__(self, index, name, vendor_id, vram, luid):
        self.index = index            # device_id para DirectML
        self.name = name
        self.vendor_id = vendor_id
        self.vendor = VENDORS.get(vendor_id, "Otra")
        self.vram = vram              # bytes de memoria dedicada
        self.luid = luid

    @property
    def vram_gb(self):
        return self.vram / 1024 ** 3

    def __repr__(self):
        return f"Adapter({self.index}, {self.name!r}, {self.vendor}, {self.vram_gb:.1f} GB)"


def list_adapters():
    """Tarjetas gráficas reales (sin el adaptador de software de Microsoft), en orden DXGI."""
    out = []
    try:
        dxgi = ctypes.WinDLL("dxgi")
        factory = ctypes.c_void_p()
        iid = _guid("770aae78-f26f-4dba-a829-253c83d1b387")  # IDXGIFactory1
        if dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(factory)) != 0:
            return out
        enum1 = _vcall(factory, 12, ctypes.HRESULT, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p))
        i = 0
        while True:
            ad = ctypes.c_void_p()
            try:
                enum1(factory, i, ctypes.byref(ad))
            except OSError:
                break
            desc = _DXGI_ADAPTER_DESC1()
            _vcall(ad, 10, ctypes.HRESULT, ctypes.POINTER(_DXGI_ADAPTER_DESC1))(ad, ctypes.byref(desc))
            _vcall(ad, 2, wintypes.ULONG)(ad)  # Release
            software = bool(desc.Flags & 2) or desc.VendorId == 0x1414
            if not software:
                luid = (desc.AdapterLuid.HighPart << 32) | desc.AdapterLuid.LowPart
                out.append(Adapter(i, desc.Description.strip(), desc.VendorId, desc.DedicatedVideoMemory, luid))
            i += 1
        _vcall(factory, 2, wintypes.ULONG)(factory)
    except Exception:
        pass
    return out


def best_adapter(adapters):
    """La tarjeta con más memoria dedicada (normalmente la dedicada y no la integrada)."""
    return max(adapters, key=lambda a: a.vram) if adapters else None


# ============================================================================= monitor
def find_nvidia_smi():
    p = shutil.which("nvidia-smi")
    if p:
        return p
    for c in (r"C:\Windows\System32\nvidia-smi.exe", r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"):
        if os.path.isfile(c):
            return c
    return None


class GpuMonitor:
    """Lee el estado de la tarjeta cada pocos segundos en un hilo aparte.

    stats = {"name", "temp", "util", "mem_used", "mem_total", "power", "power_limit", "ts"}
    (MB, °C, %, W). Los campos que la tarjeta no informa quedan en None.
    """
    FIELDS = "name,temperature.gpu,power.draw,power.limit,memory.used,memory.total,utilization.gpu,driver_version"

    def __init__(self, adapter=None):
        self.adapter = adapter
        self.smi = find_nvidia_smi() if (adapter is None or adapter.vendor == "NVIDIA") else None
        self.stats = None
        self.interval = 3.0
        self._stop = threading.Event()
        self._stop.set()
        self._lock = threading.Lock()
        self._callbacks = []

    @property
    def has_temperature(self):
        return self.smi is not None

    @staticmethod
    def _num(s):
        try:
            return float(s)
        except Exception:
            return None

    def _query_nvidia(self):
        r = subprocess.run([self.smi, f"--query-gpu={self.FIELDS}", "--format=csv,noheader,nounits"],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                           creationflags=CREATE_NO_WINDOW, timeout=6, text=True)
        rows = [[p.strip() for p in line.split(",")] for line in r.stdout.strip().splitlines()]
        rows = [r for r in rows if len(r) >= 8]
        if not rows:
            return None
        row = rows[0]
        hint = (self.adapter.name.lower() if self.adapter else "")
        for p in rows:
            if hint and (hint in p[0].lower() or p[0].lower() in hint):
                row = p
                break
        n = self._num
        return {"name": row[0], "temp": n(row[1]), "power": n(row[2]), "power_limit": n(row[3]),
                "mem_used": n(row[4]), "mem_total": n(row[5]), "util": n(row[6]), "driver": row[7]}

    def _query_counters(self):
        """Uso y memoria por contadores de Windows (sirve para AMD, Intel y NVIDIA)."""
        if self.adapter is None:
            return None
        luid = f"luid_0x{(self.adapter.luid >> 32) & 0xFFFFFFFF:08x}_0x{self.adapter.luid & 0xFFFFFFFF:08x}"
        ps = ("$ErrorActionPreference='SilentlyContinue';"
              "$u=(Get-Counter '\\GPU Engine(*engtype_3D)\\Utilization Percentage').CounterSamples|"
              f"Where-Object {{$_.InstanceName -like '*{luid}*'}}|Measure-Object CookedValue -Sum;"
              "$m=(Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage').CounterSamples|"
              f"Where-Object {{$_.InstanceName -like '*{luid}*'}}|Measure-Object CookedValue -Sum;"
              "Write-Output ('{0};{1}' -f $u.Sum,$m.Sum)")
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                           creationflags=CREATE_NO_WINDOW, timeout=15, text=True)
        parts = r.stdout.strip().split(";")
        if len(parts) != 2:
            return None
        util = self._num(parts[0].replace(",", "."))
        mem = self._num(parts[1].replace(",", "."))
        return {"name": self.adapter.name, "temp": None, "power": None, "power_limit": None,
                "mem_used": mem / 1024 ** 2 if mem is not None else None,
                "mem_total": self.adapter.vram / 1024 ** 2 if self.adapter.vram else None,
                "util": min(100.0, util) if util is not None else None, "driver": ""}

    def query(self):
        try:
            st = self._query_nvidia() if self.smi else self._query_counters()
        except Exception:
            st = None
        if st:
            st["ts"] = time.time()
        return st

    @property
    def running(self):
        return not self._stop.is_set()

    def subscribe(self, cb):
        with self._lock:
            if cb not in self._callbacks:
                self._callbacks.append(cb)

    def start(self):
        if self.running:
            return
        self._stop = threading.Event()

        def loop(stop_evt):
            while not stop_evt.is_set():
                st = self.query()
                self.stats = st
                with self._lock:
                    cbs = list(self._callbacks)
                for cb in cbs:
                    if st:
                        try:
                            cb(st)
                        except Exception:
                            pass
                stop_evt.wait(self.interval)

        threading.Thread(target=loop, args=(self._stop,), daemon=True).start()

    def stop(self):
        self._stop.set()
        self.stats = None
