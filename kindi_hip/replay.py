"""kindi_hip.replay — Fast native C batch kernel replay for Kindi HIP launch plans.

Collapses the ~1,301 per-token Python ctypes `hipModuleLaunchKernel` calls in `kindi/spec.py`
(`Replay.launch`) and `kindi/tp.py` into a single C loop (`kindi_hip_replay`).
Falls back transparently to a pure-Python ctypes loop when no native library is built.
"""
from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
from typing import Iterable, List, Optional, Sequence, Tuple

IS_WIN = sys.platform == "win32"
_NATIVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "native")
_LIB_NAME = "hip_replay.dll" if IS_WIN else "libhip_replay.so"
_LIB_PATH = os.path.join(_NATIVE_DIR, _LIB_NAME)
_SRC_PATH = os.path.join(_NATIVE_DIR, "hip_replay.c")


class KindiHipNode(ctypes.Structure):
    _fields_ = [
        ("func", ctypes.c_void_p),
        ("gx", ctypes.c_uint),
        ("gy", ctypes.c_uint),
        ("gz", ctypes.c_uint),
        ("bx", ctypes.c_uint),
        ("by", ctypes.c_uint),
        ("bz", ctypes.c_uint),
        ("shared_mem", ctypes.c_uint),
        ("_pad", ctypes.c_uint),
        ("params", ctypes.c_void_p),
    ]


_REPLAY_LIB: Optional[ctypes.CDLL] = None
_REPLAY_TRIED = False


def build_replay_lib(out_path: str = _LIB_PATH, rocm_root: Optional[str] = None) -> str:
    """Compile `native/hip_replay.c` into a shared library using available C compiler."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    if IS_WIN:
        cl = shutil.which("cl.exe")
        if cl:
            obj = out_path + ".obj"
            cmd = [cl, "/nologo", "/O2", "/LD", "/W3", _SRC_PATH, f"/Fe:{out_path}", f"/Fo:{obj}"]
            subprocess.check_call(cmd)
            for ext in (".obj", ".exp", ".lib"):
                p = out_path + ext if ext == ".obj" else os.path.splitext(out_path)[0] + ext
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass
            return out_path
        clang = shutil.which("clang.exe")
        if not clang and rocm_root:
            for rel in (r"lib\llvm\bin\clang.exe", r"bin\clang.exe", r"llvm\bin\clang.exe"):
                c = os.path.join(rocm_root, rel)
                if os.path.isfile(c):
                    clang = c
                    break
        if clang:
            subprocess.check_call([clang, "-O3", "-shared", "-Wall", _SRC_PATH, "-o", out_path])
            return out_path
        gcc = shutil.which("gcc.exe")
        if gcc:
            subprocess.check_call([gcc, "-O3", "-shared", "-Wall", _SRC_PATH, "-o", out_path])
            return out_path
        raise RuntimeError("No C compiler (cl.exe, clang.exe, gcc.exe) found to build hip_replay.dll")
    else:
        cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
        if not cc:
            raise RuntimeError("No C compiler (gcc, clang, cc) found to build libhip_replay.so")
        subprocess.check_call([cc, "-O3", "-shared", "-fPIC", "-Wall", _SRC_PATH, "-o", out_path])
        return out_path


def load_replay_lib(auto_build: bool = False, lib_path: str = _LIB_PATH) -> Optional[ctypes.CDLL]:
    """Load `hip_replay.dll` / `libhip_replay.so` and validate struct ABI."""
    global _REPLAY_LIB, _REPLAY_TRIED
    if lib_path == _LIB_PATH and _REPLAY_TRIED and not auto_build:
        return _REPLAY_LIB
    if not os.path.isfile(lib_path):
        if auto_build or os.environ.get("KINDI_HIP_AUTOBUILD_REPLAY", "1") == "1":
            try:
                build_replay_lib(lib_path, rocm_root=os.environ.get("KINDI_ROCM_PATH") or os.environ.get("ROCM_PATH"))
            except (OSError, RuntimeError, subprocess.SubprocessError):
                if lib_path == _LIB_PATH:
                    _REPLAY_TRIED = True
                return None
        else:
            if lib_path == _LIB_PATH:
                _REPLAY_TRIED = True
            return None

    try:
        lib = ctypes.CDLL(lib_path)
        lib.kindi_hip_replay_abi_version.argtypes = []
        lib.kindi_hip_replay_abi_version.restype = ctypes.c_int
        abi = lib.kindi_hip_replay_abi_version()
        expected = (1 << 16) | ctypes.sizeof(KindiHipNode)
        if abi != expected:
            raise RuntimeError(f"hip_replay ABI mismatch: got 0x{abi:x}, expected 0x{expected:x}")
        lib.kindi_hip_replay.argtypes = [
            ctypes.c_size_t,
            ctypes.POINTER(KindiHipNode),
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.kindi_hip_replay.restype = ctypes.c_int
        lib.kindi_hip_replay_range.argtypes = [
            ctypes.c_size_t,
            ctypes.POINTER(KindiHipNode),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.kindi_hip_replay_range.restype = ctypes.c_int
    except (OSError, AttributeError, RuntimeError):
        if lib_path == _LIB_PATH:
            _REPLAY_TRIED = True
        return None

    if lib_path == _LIB_PATH:
        _REPLAY_LIB = lib
        _REPLAY_TRIED = True
    return lib


def _ptr_value(obj) -> int:
    if obj is None:
        return 0
    if isinstance(obj, int):
        return obj
    if isinstance(obj, ctypes.c_void_p):
        return obj.value or 0
    return ctypes.addressof(obj)


class PackedBatch:
    """Pre-packed contiguous C array of `KindiHipNode` records for zero-FFI replay."""

    def __init__(
        self,
        nodes: Sequence[Tuple],
        launch_fn,
        lib: Optional[ctypes.CDLL] = None,
    ):
        self._raw_nodes = list(nodes)  # keep ctypes param arrays & Dyn holders alive!
        self._launch_fn = launch_fn
        self._launch_addr = ctypes.cast(launch_fn, ctypes.c_void_p).value or 0
        self._lib = lib if lib is not None else load_replay_lib()
        self.count = len(self._raw_nodes)
        self._arr = (KindiHipNode * self.count)()
        self._failed = ctypes.c_int(-1)

        for i, rec in enumerate(self._raw_nodes):
            # Kindi tuple format: (fn, (gx, gy, gz), (bx, by, bz), params_arr, keepalive)
            # Optional 6-tuple with shared_mem in last or 5th slot supported cleanly.
            fn, g, b, arr = rec[0], rec[1], rec[2], rec[3]
            shmem = int(rec[5]) if len(rec) >= 6 else 0
            node = self._arr[i]
            node.func = _ptr_value(fn)
            node.gx, node.gy, node.gz = int(g[0]), int(g[1]), int(g[2])
            node.bx, node.by, node.bz = int(b[0]), int(b[1]), int(b[2])
            node.shared_mem = shmem
            node._pad = 0
            node.params = _ptr_value(arr)

    @property
    def is_native(self) -> bool:
        return self._lib is not None and self._launch_addr != 0

    def run(self, stream: Optional[int] = None) -> None:
        if self.count == 0:
            return
        if self.is_native:
            self._failed.value = -1
            rc = self._lib.kindi_hip_replay(
                self._launch_addr,
                self._arr,
                self.count,
                ctypes.c_void_p(stream or 0),
                ctypes.byref(self._failed),
            )
            if rc != 0:
                raise RuntimeError(f"kindi_hip: plan launch failed at node {self._failed.value} (hipError={rc})")
            return
        L = self._launch_fn
        st = ctypes.c_void_p(stream) if stream else None
        for i, rec in enumerate(self._raw_nodes):
            fn, g, b, arr = rec[0], rec[1], rec[2], rec[3]
            shmem = int(rec[5]) if len(rec) >= 6 else 0
            rc = L(fn, g[0], g[1], g[2], b[0], b[1], b[2], shmem, st, arr, None)
            if rc != 0:
                raise RuntimeError(f"kindi_hip: plan launch failed at node {i} (hipError={rc})")

    def run_range(self, start: int, end: int, stream: Optional[int] = None) -> None:
        if end <= start:
            return
        if self.is_native:
            self._failed.value = -1
            rc = self._lib.kindi_hip_replay_range(
                self._launch_addr,
                self._arr,
                int(start),
                int(end),
                ctypes.c_void_p(stream or 0),
                ctypes.byref(self._failed),
            )
            if rc != 0:
                raise RuntimeError(f"kindi_hip: plan launch failed at node {self._failed.value} (hipError={rc})")
            return
        L = self._launch_fn
        st = ctypes.c_void_p(stream) if stream else None
        for i in range(start, end):
            rec = self._raw_nodes[i]
            fn, g, b, arr = rec[0], rec[1], rec[2], rec[3]
            shmem = int(rec[5]) if len(rec) >= 6 else 0
            rc = L(fn, g[0], g[1], g[2], b[0], b[1], b[2], shmem, st, arr, None)
            if rc != 0:
                raise RuntimeError(f"kindi_hip: plan launch failed at node {i} (hipError={rc})")


def make_fast_replay_class(get_driver_fn, tmax: int):
    """Build a drop-in replacement class for `kindi.spec.Replay`."""

    class FastReplay:
        """Native C-loop HIP plan replay (drop-in for kindi.spec.Replay)."""

        def __init__(self, plan):
            self.plan = plan
            self.nodes = [n for seg in plan.segs for n in seg]
            drv = get_driver_fn()
            self.L = getattr(drv, "hipModuleLaunchKernel", None) or drv.cuLaunchKernel
            self._batch = PackedBatch(self.nodes, self.L)
            self.native = self._batch.is_native

        def launch(self, toks=None, pos=None, vals=None):
            if toks is None:
                toks, pos = [0] * tmax, pos or 0
            self.plan.set(toks[0], pos, toks, vals)
            self._batch.run(None)

    return FastReplay


def replay_status() -> dict:
    lib = load_replay_lib(auto_build=False)
    return {
        "available": lib is not None,
        "path": _LIB_PATH,
        "exists": os.path.isfile(_LIB_PATH),
        "node_sizeof": ctypes.sizeof(KindiHipNode),
    }
