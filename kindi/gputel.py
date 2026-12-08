"""Card telemetry for /health: the name, use, memory, temperature and power of the card a server runs on.

A monitor on another PC cannot ask that PC's driver, so the server reports its own card. The card is found by its
PCI bus id (or UUID), which the server already knows from CuPy or PyTorch; CUDA_VISIBLE_DEVICES renumbers the
cards, the bus id does not. Sources, in order:

- NVIDIA: NVML, loaded with ctypes (libnvidia-ml.so.1 or nvml.dll). The driver installs it; pynvml is not needed.
- AMD on Linux: the amdgpu sysfs files of the same PCI device (what rocm-smi reads).
- Anything else (Intel Level Zero, Apple, a CPU server): no fields.

A field that the source cannot give is left out, never sent as 0. Each read is cached for `min_interval` seconds,
so a monitor that polls /health twice a second does not turn into a driver call each time.

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import ctypes
import os
import sys
import threading
import time

FIELDS = ("gpu_name", "gpu_util_pct", "gpu_mem_used_mib", "gpu_mem_total_mib", "gpu_temp_c", "gpu_power_w",
          "gpu_power_limit_w", "gpu_telemetry")
SYSFS = "/sys/bus/pci/devices"


def bus_key(pci):
    """'00000000:02:00.0', '0000:02:00.0' and '02:00.0' are the same card: compare bus:device.function"""
    s = str(pci or "").strip().lower()
    return s[-7:] if len(s) >= 7 else ""


class _NvMem(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class _NvUtil(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class _NvPci(ctypes.Structure):
    _fields_ = [("busIdLegacy", ctypes.c_char * 16), ("domain", ctypes.c_uint), ("bus", ctypes.c_uint),
                ("device", ctypes.c_uint), ("pciDeviceId", ctypes.c_uint), ("pciSubSystemId", ctypes.c_uint),
                ("busId", ctypes.c_char * 32)]


class Nvml:
    """the few NVML calls the telemetry needs, over ctypes; every method returns None when the call fails"""

    def __init__(self, lib=None):
        self.lib = lib if lib is not None else self._load()
        if self.lib is None or self.lib.nvmlInit_v2() != 0:
            raise OSError("NVML is not available")

    @staticmethod
    def _load():
        names = ["nvml.dll"] if sys.platform == "win32" else ["libnvidia-ml.so.1", "libnvidia-ml.so"]
        if sys.platform == "win32":
            names.append(os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"),
                                      "NVIDIA Corporation", "NVSMI", "nvml.dll"))
        for n in names:
            try:
                return ctypes.CDLL(n)
            except OSError:
                continue
        return None

    def handle(self, pci=None, uuid=None):
        """the NVML handle of the card with this bus id or UUID (NVML numbers every card, whatever CUDA sees)"""
        n = ctypes.c_uint(0)
        if self.lib.nvmlDeviceGetCount_v2(ctypes.byref(n)) != 0:
            return None
        want = bus_key(pci)
        for i in range(n.value):
            h = ctypes.c_void_p()
            if self.lib.nvmlDeviceGetHandleByIndex_v2(i, ctypes.byref(h)) != 0:
                continue
            if want:
                p = _NvPci()
                if self.lib.nvmlDeviceGetPciInfo_v3(h, ctypes.byref(p)) == 0 and bus_key(p.busId.decode()) == want:
                    return h
            if uuid:
                buf = ctypes.create_string_buffer(96)
                if self.lib.nvmlDeviceGetUUID(h, buf, 96) == 0 and buf.value.decode().lower() == str(uuid).lower():
                    return h
        return None

    def read(self, h):
        out = {}
        buf = ctypes.create_string_buffer(96)
        if self.lib.nvmlDeviceGetName(h, buf, 96) == 0:
            out["gpu_name"] = buf.value.decode("utf-8", "replace")
        u = _NvUtil()
        if self.lib.nvmlDeviceGetUtilizationRates(h, ctypes.byref(u)) == 0:
            out["gpu_util_pct"] = int(u.gpu)
        m = _NvMem()
        if self.lib.nvmlDeviceGetMemoryInfo(h, ctypes.byref(m)) == 0 and m.total:
            out["gpu_mem_used_mib"] = round(m.used / 1048576.0)
            out["gpu_mem_total_mib"] = round(m.total / 1048576.0)
        v = ctypes.c_uint(0)
        if self.lib.nvmlDeviceGetTemperature(h, 0, ctypes.byref(v)) == 0:   # 0 = NVML_TEMPERATURE_GPU
            out["gpu_temp_c"] = int(v.value)
        if self.lib.nvmlDeviceGetPowerUsage(h, ctypes.byref(v)) == 0:       # milliwatts
            out["gpu_power_w"] = round(v.value / 1000.0, 1)
        if self.lib.nvmlDeviceGetEnforcedPowerLimit(h, ctypes.byref(v)) == 0 and v.value:
            out["gpu_power_limit_w"] = round(v.value / 1000.0, 1)
        if out:
            out["gpu_telemetry"] = "nvml"
        return out


def _read_text(path):
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return None


def _read_int(path):
    t = _read_text(path)
    try:
        return int(t) if t is not None else None
    except ValueError:
        return None


def amd_sysfs(pci, root=SYSFS):
    """amdgpu's sysfs files for this PCI device (Linux, ROCm cards); {} when the device is not an amdgpu card"""
    key = bus_key(pci)
    if not key or not os.path.isdir(root):
        return {}
    dev = None
    for d in os.listdir(root):
        if bus_key(d) == key and os.path.exists(os.path.join(root, d, "gpu_busy_percent")):
            dev = os.path.join(root, d)
            break
    if dev is None:
        return {}
    out = {}
    name = _read_text(os.path.join(dev, "product_name"))
    if name:
        out["gpu_name"] = name
    busy = _read_int(os.path.join(dev, "gpu_busy_percent"))
    if busy is not None:
        out["gpu_util_pct"] = busy
    used, total = _read_int(os.path.join(dev, "mem_info_vram_used")), _read_int(os.path.join(dev, "mem_info_vram_total"))
    if used is not None and total:
        out["gpu_mem_used_mib"] = round(used / 1048576.0)
        out["gpu_mem_total_mib"] = round(total / 1048576.0)
    hw = os.path.join(dev, "hwmon")
    for h in sorted(os.listdir(hw)) if os.path.isdir(hw) else []:
        p = os.path.join(hw, h)
        t = _read_int(os.path.join(p, "temp1_input"))           # millidegrees: the edge sensor
        if t is not None:
            out["gpu_temp_c"] = round(t / 1000.0)
        w = _read_int(os.path.join(p, "power1_average"))
        if w is None:
            w = _read_int(os.path.join(p, "power1_input"))       # microwatts (newer kernels name it _input)
        if w is not None:
            out["gpu_power_w"] = round(w / 1e6, 1)
        cap = _read_int(os.path.join(p, "power1_cap"))
        if cap:
            out["gpu_power_limit_w"] = round(cap / 1e6, 1)
        break
    if out:
        out["gpu_telemetry"] = "amdgpu-sysfs"
    return out


class Telemetry:
    """the telemetry of one card, by bus id or UUID; read() is cheap to call on every /health"""

    def __init__(self, pci=None, uuid=None, min_interval=1.0, nvml=None, sysfs_root=SYSFS,
                 clock=time.monotonic):
        self.pci, self.uuid, self.min_interval, self.clock = pci, uuid, min_interval, clock
        self.sysfs_root = sysfs_root
        self._nvml, self._nvml_tried, self._h = nvml, nvml is not None, None
        self._t, self._last = None, {}
        self._lock = threading.Lock()

    def _nv(self):
        if not self._nvml_tried:
            self._nvml_tried = True
            try:
                self._nvml = Nvml()
            except Exception:  # noqa: BLE001 - no NVIDIA driver: the other sources, or nothing
                self._nvml = None
        if self._nvml is not None and self._h is None:
            self._h = self._nvml.handle(self.pci, self.uuid)
        return self._h

    def _sample(self):
        try:
            if self._nv() is not None:
                out = self._nvml.read(self._h)
                if out:
                    return out
            if self.pci and (sys.platform.startswith("linux") or self.sysfs_root != SYSFS):   # tests: a fake tree
                return amd_sysfs(self.pci, self.sysfs_root)
        except Exception:  # noqa: BLE001 - telemetry must never break /health
            return {}
        return {}

    def read(self):
        if not self.pci and not self.uuid:
            return {}
        with self._lock:
            now = self.clock()
            if self._t is None or now - self._t >= self.min_interval:
                self._last = self._sample()
                self._t = now
            return dict(self._last)


_cache = {}
_cache_lock = threading.Lock()


def for_card(pci=None, uuid=None):
    """the telemetry fields of this card (one Telemetry per card for the whole process)"""
    key = (bus_key(pci), str(uuid or "").lower())
    if not any(key):
        return {}
    with _cache_lock:
        t = _cache.get(key)
        if t is None:
            t = _cache[key] = Telemetry(pci, uuid)
    return t.read()


def cuda_pci(ordinal=0):
    """the PCI bus id of CUDA device `ordinal` as this process sees it (after CUDA_VISIBLE_DEVICES), from the CUDA
    driver API; None without a driver. For servers that do not hold a CuPy or PyTorch device object."""
    names = ["nvcuda.dll"] if sys.platform == "win32" else ["libcuda.so.1", "libcuda.so"]
    for n in names:
        try:
            lib = ctypes.CDLL(n)
        except OSError:
            continue
        try:
            if lib.cuInit(0) != 0:
                return None
            dev = ctypes.c_int(0)
            if lib.cuDeviceGet(ctypes.byref(dev), int(ordinal)) != 0:
                return None
            buf = ctypes.create_string_buffer(32)
            if lib.cuDeviceGetPCIBusId(buf, 32, dev) != 0:
                return None
            return buf.value.decode().lower()
        except Exception:  # noqa: BLE001
            return None
    return None
