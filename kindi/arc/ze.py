"""The Level Zero device layer of Kindi's Intel Arc engine: device memory, native kernel modules, eager launches on an
in-order immediate command list, and recorded command lists (Kindi's graphs on Arc: a decode step is recorded once
and replayed with one call).

The API is reached with ctypes on libze_loader (the Intel compute runtime's Level Zero driver), so the engine needs
no Python package beyond numpy. Kernels are Kindi's own OpenCL C files (kindi/arc/*.cl), compiled for the card by
ocloc (the runtime's offline compiler) into native binaries, cached by the hash of the source, the options, the
device id and the ocloc version.

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile

import numpy as np

P = ctypes.c_void_p
U32 = ctypes.c_uint32
WAIT = 0xFFFFFFFFFFFFFFFF

ST_DEVICE_PROPERTIES = 0x3
ST_CONTEXT_DESC = 0xD
ST_COMMAND_QUEUE_DESC = 0xE
ST_COMMAND_LIST_DESC = 0xF
ST_EVENT_POOL_DESC = 0x10
ST_EVENT_DESC = 0x11
ST_DEVICE_MEM_ALLOC_DESC = 0x15
ST_HOST_MEM_ALLOC_DESC = 0x16
ST_MODULE_DESC = 0x1B
ST_KERNEL_DESC = 0x1D

QUEUE_FLAG_IN_ORDER = 2
QUEUE_MODE_ASYNC = 2
LIST_FLAG_IN_ORDER = 8
MODULE_NATIVE = 1


class ZeError(RuntimeError):
    pass


class _DevProps(ctypes.Structure):
    _fields_ = [("stype", ctypes.c_int), ("pNext", P), ("type", ctypes.c_int), ("vendorId", U32),
                ("deviceId", U32), ("flags", U32), ("subdeviceId", U32), ("coreClockRate", U32),
                ("maxMemAllocSize", ctypes.c_uint64), ("maxHardwareContexts", U32),
                ("maxCommandQueuePriority", U32), ("numThreadsPerEU", U32), ("physicalEUSimdWidth", U32),
                ("numEUsPerSubslice", U32), ("numSubslicesPerSlice", U32), ("numSlices", U32),
                ("timerResolution", ctypes.c_uint64), ("timestampValidBits", U32),
                ("kernelTimestampValidBits", U32), ("uuid", ctypes.c_uint8 * 16), ("name", ctypes.c_char * 256)]


class _Desc(ctypes.Structure):                      # context / host alloc: stype, pNext, flags
    _fields_ = [("stype", ctypes.c_int), ("pNext", P), ("flags", U32)]


class _MemDesc(ctypes.Structure):
    _fields_ = [("stype", ctypes.c_int), ("pNext", P), ("flags", U32), ("ordinal", U32)]


class _QueueDesc(ctypes.Structure):
    _fields_ = [("stype", ctypes.c_int), ("pNext", P), ("ordinal", U32), ("index", U32), ("flags", U32),
                ("mode", ctypes.c_int), ("priority", ctypes.c_int)]


class _ListDesc(ctypes.Structure):
    _fields_ = [("stype", ctypes.c_int), ("pNext", P), ("ordinal", U32), ("flags", U32)]


class _ModuleDesc(ctypes.Structure):
    _fields_ = [("stype", ctypes.c_int), ("pNext", P), ("format", ctypes.c_int), ("inputSize", ctypes.c_size_t),
                ("pInputModule", P), ("pBuildFlags", ctypes.c_char_p), ("pConstants", P)]


class _KernelDesc(ctypes.Structure):
    _fields_ = [("stype", ctypes.c_int), ("pNext", P), ("flags", U32), ("pKernelName", ctypes.c_char_p)]


class _Groups(ctypes.Structure):
    _fields_ = [("x", U32), ("y", U32), ("z", U32)]


_lib = [None]


def lib():
    if _lib[0] is None:
        _lib[0] = ctypes.CDLL(os.environ.get("KINDI_ZE_LIB", "libze_loader.so.1"))
    return _lib[0]


def _ck(r, what):
    if r != 0:
        raise ZeError("%s failed: 0x%x" % (what, r & 0xFFFFFFFF))


def _call(name, *a):
    f = getattr(lib(), name)
    _ck(f(*a), name)


def _ocloc_version():
    try:
        return subprocess.run(["ocloc", "--version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True).stdout.strip()
    except OSError:
        return ""


def ocloc_driver_version():
    """the compiler's version for build records (`ocloc query OCL_DRIVER_VERSION`, e.g. 26.05.037020), or "" without
    ocloc. (_ocloc_version stays the cache key's input, unchanged, so existing caches stay valid.)"""
    try:
        r = subprocess.run(["ocloc", "query", "OCL_DRIVER_VERSION"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    except OSError:
        return ""
    v = r.stdout.strip().splitlines()
    return v[0].strip() if r.returncode == 0 and v and v[0].strip()[:1].isdigit() else ""


def cache_dir():
    return os.environ.get("KINDI_ARC_CACHE", os.path.expanduser("~/.cache/kindi/arc"))


# the GPU IP of a device id, for the kernel binaries shipped with a release (ocloc's -device names). Tested: 0xe223.
# The kernels need Xe2 (Battlemage): 2-D block I/O and the DPAS shapes; Alchemist (DG2) cards cannot run them.
IP = {0xe223: "bmg-g31", 0xe20b: "bmg-g21", 0xe20c: "bmg-g21"}


def unsupported(device_id):
    """why the Arc engine cannot run on this card, or None: Alchemist (DG2) lacks the Xe2 2-D block I/O the kernels use"""
    if 0x5690 <= device_id <= 0x56ff:
        return ("an Arc A-series (Alchemist) card: Kindi's Arc engine needs an Xe2 (Battlemage) card such as the "
                "Arc B580 / B570 or Arc Pro B60 / B70")
    return None


def device_ip(device_id):
    return os.environ.get("KINDI_ARC_IP") or IP.get(device_id)


def shipped_dir():
    """the release's prebuilt binaries: DIR / IP / KEY.bin (kindi.arc.prebuild --ship)"""
    return os.environ.get("KINDI_ARC_BIN", os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin"))


def ship_key(src, options, ip):
    """the name of a shipped binary: the source, the build options and the IP (no compiler version: users have none)"""
    return hashlib.sha256(src + options.encode() + b"|" + ip.encode()).hexdigest()[:24]


def ocloc_build(path, options, device, out):
    """compile OpenCL C file path for device (a PCI id "0x...." or an IP name such as bmg-g31) into out"""
    d = os.path.dirname(os.path.abspath(out))
    os.makedirs(d, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=d) as td:
        o = os.path.join(td, "m")
        r = subprocess.run(["ocloc", "compile", "-q", "-file", path, "-device", device,
                            "-options", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -I %s %s" % (
                                os.path.dirname(path), options),
                            "-o", o], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        if r.returncode != 0 or not os.path.exists(o):
            raise ZeError("ocloc %s: %s%s" % (path, r.stdout[-4000:], r.stderr[-4000:]))
        os.replace(o, out)
    return out


def compile_cl(path, options, device_id, cdir=None):
    """the native binary of OpenCL C file path for device_id: the cache (KINDI_ARC_CACHE), else the binary shipped for
    the card's IP (KINDI_ARC_BIN), else compiled by ocloc into the cache. With KINDI_ARC_NOCOMPILE=1 a binary in
    neither place is an error: test hosts run binaries built elsewhere (kindi.arc.prebuild)."""
    src = open(path, "rb").read()
    h = hashlib.sha256(src + options.encode() + b"%x" % device_id + _ocloc_version().encode()).hexdigest()
    cdir = cdir or cache_dir()
    out = os.path.join(cdir, h[:24] + ".bin")
    if os.path.exists(out):
        return out
    ip = device_ip(device_id)
    if ip:
        shipped = os.path.join(shipped_dir(), ip, ship_key(src, options, ip) + ".bin")
        if os.path.exists(shipped):
            return shipped
    if os.environ.get("KINDI_ARC_NOCOMPILE") == "1":
        raise ZeError("no prebuilt binary %s for %s %r (KINDI_ARC_NOCOMPILE=1)" % (out, os.path.basename(path),
                                                                                 options))
    if not shutil.which("ocloc"):
        raise ZeError("no Kindi kernel binary for this card (PCI id 0x%x%s) and no ocloc to build one. Kindi's Arc "
                      "engine runs on Battlemage (Xe2) cards with the binaries of a Kindi release; with another card "
                      "or a source checkout, install Intel's ocloc (package intel-ocloc)" % (
                          device_id, ", " + ip if ip else ", not a known Battlemage card"))
    os.makedirs(cdir, exist_ok=True)
    return ocloc_build(path, options, "0x%x" % device_id, out)


class Buf(object):
    """Level Zero memory with an address and a byte length."""
    __slots__ = ("ptr", "nbytes", "dev", "host")

    def __init__(self, dev, ptr, nbytes, host=False):
        self.dev, self.ptr, self.nbytes = dev, ptr, nbytes
        self.host = host

    def __int__(self):
        return self.ptr

    def at(self, off):
        """the address off bytes in (for kernel arguments)"""
        return Ptr(self.ptr + off)


class Ptr(int):
    """a device address used as a kernel argument"""


class Kernel(object):
    def __init__(self, dev, mod, name):
        self.dev, self.name = dev, name
        h = P()
        d = _KernelDesc(ST_KERNEL_DESC, None, 0, name.encode())
        _call("zeKernelCreate", mod, ctypes.byref(d), ctypes.byref(h))
        self.h = h
        self._local = None

    def set_args(self, args):
        L = lib()
        for i, a in enumerate(args):
            if isinstance(a, (Buf, Ptr)):
                v = ctypes.c_void_p(int(a))
            elif isinstance(a, float) or isinstance(a, np.floating):
                v = ctypes.c_float(a)
            elif isinstance(a, np.int64):
                v = ctypes.c_int64(int(a))
            elif isinstance(a, (int, np.integer)):
                v = ctypes.c_int32(int(a))
            elif a is None:
                v = ctypes.c_void_p(0)
            else:
                v = a                                    # a ctypes value
            r = L.zeKernelSetArgumentValue(self.h, U32(i), ctypes.c_size_t(ctypes.sizeof(v)), ctypes.byref(v))
            _ck(r, "zeKernelSetArgumentValue(%s, %d)" % (self.name, i))

    def append(self, cl, groups, local, args):
        """append one launch of groups work-groups of local work-items to command list cl (arguments are captured
        now, so the same kernel can be appended again with other arguments)"""
        L = lib()
        g = tuple(groups) + (1,) * (3 - len(groups)) if isinstance(groups, (tuple, list)) else (groups, 1, 1)
        l = tuple(local) + (1,) * (3 - len(local)) if isinstance(local, (tuple, list)) else (local, 1, 1)
        if l != self._local:
            _ck(L.zeKernelSetGroupSize(self.h, U32(l[0]), U32(l[1]), U32(l[2])), "zeKernelSetGroupSize")
            self._local = l
        self.set_args(args)
        gc = _Groups(*g)
        _ck(L.zeCommandListAppendLaunchKernel(cl, self.h, ctypes.byref(gc), None, U32(0), None),
            "zeCommandListAppendLaunchKernel(%s)" % self.name)

    def __call__(self, groups, local, *args):
        self.append(self.dev.imm, groups, local, args)


class Module(object):
    def __init__(self, dev, binary):
        self.dev = dev
        self._bin = ctypes.create_string_buffer(binary, len(binary))
        d = _ModuleDesc(ST_MODULE_DESC, None, MODULE_NATIVE, len(binary), ctypes.cast(self._bin, P), b"", None)
        h, log = P(), P()
        r = lib().zeModuleCreate(dev.ctx, dev.dev, ctypes.byref(d), ctypes.byref(h), ctypes.byref(log))
        if r != 0:
            n = ctypes.c_size_t(0)
            lib().zeModuleBuildLogGetString(log, ctypes.byref(n), None)
            s = ctypes.create_string_buffer(n.value + 1)
            lib().zeModuleBuildLogGetString(log, ctypes.byref(n), s)
            raise ZeError("zeModuleCreate: 0x%x %s" % (r & 0xFFFFFFFF, s.value.decode(errors="replace")))
        self.h = h
        self._k = {}

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        k = self._k.get(name)
        if k is None:
            k = self._k[name] = Kernel(self.dev, self.h, name)
        return k


class Graph(object):
    """a recorded, in-order command list: record with Kernel.append(g.cl, ...) between begin() and end(), replay with
    run(); the arguments are fixed at record time (values that change per step live in device memory)"""

    def __init__(self, dev):
        self.dev = dev
        h = P()
        d = _ListDesc(ST_COMMAND_LIST_DESC, None, dev.ordinal, LIST_FLAG_IN_ORDER)
        _call("zeCommandListCreate", dev.ctx, dev.dev, ctypes.byref(d), ctypes.byref(h))
        self.cl = h
        self._arr = (P * 1)(h)

    def end(self):
        _call("zeCommandListClose", self.cl)

    def reset(self):
        _call("zeCommandListReset", self.cl)

    def run(self, sync=True):
        self.dev.sync()
        _call("zeCommandQueueExecuteCommandLists", self.dev.queue, U32(1), self._arr, None)
        if sync:
            self.dev.queue_sync()

    def __del__(self):
        try:
            lib().zeCommandListDestroy(self.cl)
        except Exception:
            pass


class Device(object):
    def __init__(self, index=0):
        L = lib()
        _ck(L.zeInit(U32(1)), "zeInit")
        n = U32(0)
        _call("zeDriverGet", ctypes.byref(n), None)
        drivers = (P * n.value)()
        _call("zeDriverGet", ctypes.byref(n), drivers)
        gpus = []
        for drv in drivers:
            m = U32(0)
            _call("zeDeviceGet", P(drv), ctypes.byref(m), None)
            devs = (P * m.value)()
            _call("zeDeviceGet", P(drv), ctypes.byref(m), devs)
            for dv in devs:
                pr = _DevProps()
                pr.stype = ST_DEVICE_PROPERTIES
                _call("zeDeviceGetProperties", P(dv), ctypes.byref(pr))
                if pr.type == 1 and pr.vendorId == 0x8086:          # ZE_DEVICE_TYPE_GPU, Intel
                    gpus.append((P(drv), P(dv), pr))
        if index >= len(gpus):
            raise ZeError("no Intel GPU %d (found %d)" % (index, len(gpus)))
        self.drv, self.dev, pr = gpus[index]
        self.name = pr.name.decode(errors="replace")
        self.device_id = pr.deviceId
        why = unsupported(self.device_id)
        if why:
            raise ZeError("%s (PCI id 0x%04x): %s" % (self.name, self.device_id, why))
        self.eus = pr.numSlices * pr.numSubslicesPerSlice * pr.numEUsPerSubslice
        self.clock_mhz = pr.coreClockRate
        self.max_alloc = pr.maxMemAllocSize
        cd = _Desc(ST_CONTEXT_DESC, None, 0)
        self.ctx = P()
        _call("zeContextCreate", self.drv, ctypes.byref(cd), ctypes.byref(self.ctx))
        self.ordinal = 0                                    # the compute engine group
        qd = _QueueDesc(ST_COMMAND_QUEUE_DESC, None, self.ordinal, 0, QUEUE_FLAG_IN_ORDER, QUEUE_MODE_ASYNC, 0)
        self.imm = P()
        _call("zeCommandListCreateImmediate", self.ctx, self.dev, ctypes.byref(qd), ctypes.byref(self.imm))
        qd2 = _QueueDesc(ST_COMMAND_QUEUE_DESC, None, self.ordinal, 0, QUEUE_FLAG_IN_ORDER, QUEUE_MODE_ASYNC, 0)
        self.queue = P()
        _call("zeCommandQueueCreate", self.ctx, self.dev, ctypes.byref(qd2), ctypes.byref(self.queue))
        self.allocated = 0
        self._mods = {}

    # ---------------------------------------------------------------- memory
    def alloc(self, nbytes, align=256):
        p = P()
        d = _MemDesc(ST_DEVICE_MEM_ALLOC_DESC, None, 0, 0)
        _call("zeMemAllocDevice", self.ctx, ctypes.byref(d), ctypes.c_size_t(max(int(nbytes), 1)),
              ctypes.c_size_t(align), self.dev, ctypes.byref(p))
        self.allocated += int(nbytes)
        return Buf(self, p.value, int(nbytes))

    def alloc_host(self, nbytes, align=64):
        p = P()
        d = _Desc(ST_HOST_MEM_ALLOC_DESC, None, 0)
        _call("zeMemAllocHost", self.ctx, ctypes.byref(d), ctypes.c_size_t(nbytes), ctypes.c_size_t(align),
              ctypes.byref(p))
        return Buf(self, p.value, nbytes, host=True)

    def free(self, b):
        if b.ptr:
            _call("zeMemFree", self.ctx, P(b.ptr))
            if not b.host:
                self.allocated -= b.nbytes
            b.ptr = 0

    def upload(self, buf, arr, off=0):
        a = np.ascontiguousarray(arr)
        assert off + a.nbytes <= buf.nbytes, (off, a.nbytes, buf.nbytes)
        _call("zeCommandListAppendMemoryCopy", self.imm, P(buf.ptr + off), a.ctypes.data_as(P),
              ctypes.c_size_t(a.nbytes), None, U32(0), None)
        self.sync()

    def to_dev(self, arr):
        a = np.ascontiguousarray(arr)
        b = self.alloc(a.nbytes)
        self.upload(b, a)
        return b

    def download(self, buf, dtype=np.float32, count=None, off=0):
        dt = np.dtype(dtype)
        if count is None:
            count = (buf.nbytes - off) // dt.itemsize
        out = np.empty(count, dt)
        self.sync()
        _call("zeCommandListAppendMemoryCopy", self.imm, out.ctypes.data_as(P), P(buf.ptr + off),
              ctypes.c_size_t(out.nbytes), None, U32(0), None)
        self.sync()
        return out

    def copy(self, dst, src, nbytes, dst_off=0, src_off=0, cl=None):
        _call("zeCommandListAppendMemoryCopy", cl or self.imm, P(int(dst) + dst_off), P(int(src) + src_off),
              ctypes.c_size_t(nbytes), None, U32(0), None)

    def fill(self, buf, value=0, nbytes=None, cl=None):
        pat = ctypes.c_uint8(value)
        _call("zeCommandListAppendMemoryFill", cl or self.imm, P(buf.ptr), ctypes.byref(pat), ctypes.c_size_t(1),
              ctypes.c_size_t(buf.nbytes if nbytes is None else nbytes), None, U32(0), None)

    # ---------------------------------------------------------------- sync
    def sync(self):
        _call("zeCommandListHostSynchronize", self.imm, ctypes.c_uint64(WAIT))

    def queue_sync(self):
        _call("zeCommandQueueSynchronize", self.queue, ctypes.c_uint64(WAIT))

    # ---------------------------------------------------------------- kernels
    def build(self, path, options=""):
        """the module of OpenCL C file path, compiled by ocloc for this card (cached)"""
        key = (path, options)
        m = self._mods.get(key)
        if m is not None:
            return m
        out = compile_cl(path, options, self.device_id)
        m = self._mods[key] = Module(self, open(out, "rb").read())
        return m

    def graph(self):
        return Graph(self)
