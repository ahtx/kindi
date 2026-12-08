"""Native HIP MoE backend for Inkling-2-Mini (gfx1031).

The expert weights are uploaded once in the GGUF's own compressed formats and decoded inside the
HIP row dots (kindi/inkling2_hip.cu). The CPU engine keeps the dense/attention/head/router work and
calls the hooks in kindi/inkling2_cpu.c: moe_start marks every selected slot as GPU-owned, the CPU
skips them, and moe_wait copies the 8 slot outputs back for the existing weighted combine.

Usage:
    eng = Engine(model, ctx=512)
    eng.attach_hip_moe()             # or KINDI_HIP_MOE=1
"""
import ctypes
import mmap
import os
import time

import numpy as np

from .inkling2 import (
    IK_D,
    IK_GQADIM,
    IK_QDIM,
    IK_V_UNPAD,
    _BLK_PARAMS,
    _IkGpuHooks,
)

IK_FF = 1152
IK_NU = 8
GU_TYPES = (16, 17, 18, 19, 21, 22)
DN_TYPES = (20, 42)

MOE_START_CB = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8))
MOE_WAIT_CB = ctypes.CFUNCTYPE(
    None, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float))


def _row_bytes(ty, cols):
    bpe, per = _BLK_PARAMS[int(ty)]
    if per <= 0 or cols % per:
        raise ValueError("type %d cannot hold %d columns" % (ty, cols))
    return (cols // per) * bpe


def _addr(ptr):
    return ctypes.cast(ptr, ctypes.c_void_p).value


class IkHipMoE(object):
    def __init__(self, engine, layers=None, log=print):
        t0 = time.time()
        from kindi_hip import install
        install()
        import cupy as cp
        self.cp = cp
        self.engine = engine
        self.spec = engine.spec
        self.log = log
        self.maxT = int(engine.maxb)
        self.layers = list(range(engine.spec.n_layer)) if layers is None else list(layers)
        self._fh = open(engine.model_path, "rb")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        self._init_tables()
        self._upload_experts()
        self._init_buffers()
        self._compile()
        self._hooks = None
        self.t = {"copy": 0.0, "launch": 0.0, "sync": 0.0, "d2h": 0.0, "layers": 0}
        self._install_hooks()
        self.log("hip moe: %d layers, %.2f GB experts on the card, %.1f s" % (
            len(self._lt), self._uploaded_bytes / 1e9, time.time() - t0))

    # ------------------------------------------------------------------ tables
    def _init_tables(self):
        from gguf import quants as GQ
        names = {"g16": "IQ2_XXS", "g17": "IQ2_XS", "g18": "IQ3_XXS",
                 "g19": "IQ1_S", "g21": "IQ3_S", "g22": "IQ2_S"}
        self.tabs = {}
        for key, cls_name in names.items():
            cls = getattr(GQ, cls_name)
            cls.init_grid()
            arr = np.asarray(cls.grid, np.float32).reshape(-1)
            self.tabs[key] = self.cp.asarray(arr.astype(np.int8))
        self.tabs["ks"] = self.cp.asarray(np.frombuffer(GQ.IQ2_XXS.ksigns, np.uint8).copy())
        iq4nl = np.array([-127, -104, -83, -65, -49, -35, -22, -10,
                          1, 13, 25, 38, 53, 69, 89, 113], np.int8)
        self.tabs["iq4nl"] = self.cp.asarray(iq4nl)

    # ------------------------------------------------------------- expert copy
    def _upload_experts(self):
        cp = self.cp
        spec = self.spec
        free, total = cp.cuda.runtime.memGetInfo()
        self._lt = {}
        self._uploaded_bytes = 0
        need = 0
        plan = []
        for ip in self.layers:
            gu_ty = int(spec.l_tys[ip * 42 + 25])
            dn_ty = int(spec.l_tys[ip * 42 + 27])
            if gu_ty not in GU_TYPES or dn_ty not in DN_TYPES:
                self.log("hip moe: layer %d has gu type %d / dn type %d, CPU only" % (ip, gu_ty, dn_ty))
                continue
            gu_rb = _row_bytes(gu_ty, IK_D)
            dn_rb = _row_bytes(dn_ty, IK_FF)
            gu_stride = (2 * IK_FF) * gu_rb
            dn_stride = IK_D * dn_rb
            plan.append((ip, gu_ty, dn_ty, gu_rb, dn_rb, gu_stride, dn_stride))
            need += 128 * (gu_stride + dn_stride)
        self.log("hip moe: resident experts need %.2f GB, card free %.2f GB" % (
            need / 1e9, free / 1e9))
        if need > free - (256 << 20):
            self.log("hip moe: not enough VRAM; keeping the MoE on the CPU")
            return
        base = spec.data_start
        for ip, gu_ty, dn_ty, gu_rb, dn_rb, gu_stride, dn_stride in plan:
            gu_off = base + int(spec.l_offs[ip * 42 + 25])
            dn_off = base + int(spec.l_offs[ip * 42 + 27])
            gu = cp.empty(128 * gu_stride, cp.uint8)
            dn = cp.empty(128 * dn_stride, cp.uint8)
            src = np.frombuffer(self._mm, np.uint8, count=128 * gu_stride, offset=gu_off)
            cp.cuda.runtime.memcpy(gu.data.ptr, src.ctypes.data, 128 * gu_stride, 1)
            src = np.frombuffer(self._mm, np.uint8, count=128 * dn_stride, offset=dn_off)
            cp.cuda.runtime.memcpy(dn.data.ptr, src.ctypes.data, 128 * dn_stride, 1)
            self._lt[ip] = (gu, gu_stride, gu_rb, gu_ty, dn, dn_stride, dn_rb, dn_ty)
            self._uploaded_bytes += 128 * (gu_stride + dn_stride)
        cp.cuda.runtime.deviceSynchronize()

    # ---------------------------------------------------------------- buffers
    def _init_buffers(self):
        cp = self.cp
        self._xq_d = cp.empty(self.maxT * IK_D, cp.int8)
        self._xd_d = cp.empty(self.maxT * (IK_D // 32), cp.float32)
        self._sel_d = cp.empty(self.maxT * IK_NU, cp.int32)
        self._h_d = cp.empty(self.maxT * IK_NU * IK_FF, cp.float32)
        self._hq_d = cp.empty(self.maxT * IK_NU * IK_FF, cp.int8)
        self._hd_d = cp.empty(self.maxT * IK_NU * (IK_FF // 32), cp.float32)
        self._out_d = cp.empty(self.maxT * IK_NU * IK_D, cp.float32)
        self._stream = cp.cuda.Stream(non_blocking=True)
        self._pin_xq = cp.cuda.alloc_pinned_memory(self.maxT * IK_D)
        self._pin_xd = cp.cuda.alloc_pinned_memory(self.maxT * (IK_D // 32) * 4)
        self._pin_sel = cp.cuda.alloc_pinned_memory(self.maxT * IK_NU * 4)
        self._pin_out = cp.cuda.alloc_pinned_memory(self.maxT * IK_NU * IK_D * 4)

    def _compile(self):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "inkling2_hip.cu")
        src = open(path, encoding="utf-8").read()
        mod = self.cp.RawModule(code=src, options=("-std=c++17", "-O3"))
        self.fn_gu = mod.get_function("k_ik_gu")
        self.fn_quant = mod.get_function("k_ik_quant")
        self.fn_dn = mod.get_function("k_ik_dn")

    # ------------------------------------------------------------------ hooks
    def _install_hooks(self):
        if not self._lt:
            return
        self._start_cb = MOE_START_CB(self._moe_start)
        self._wait_cb = MOE_WAIT_CB(self._moe_wait)
        h = _IkGpuHooks()
        h.ctx = None
        h.moe_start = ctypes.cast(self._start_cb, ctypes.c_void_p)
        h.moe_wait = ctypes.cast(self._wait_cb, ctypes.c_void_p)
        h.split_q = IK_QDIM
        h.split_k = IK_GQADIM
        h.split_v = IK_GQADIM
        h.split_g = IK_QDIM
        h.split_o = IK_D
        h.split_head = IK_V_UNPAD
        self._hooks = h
        self.engine.lib.ik_set_gpu_hooks(ctypes.byref(h))

    def _moe_start(self, ctx, ip, T, x, xq, xd, sel, wsel, mask):
        del ctx, x, wsel
        if T <= 0 or T > self.maxT:
            return 0
        lt = self._lt.get(int(ip))
        n = T * IK_NU
        for i in range(n):
            mask[i] = 0
        if lt is None:
            return 0
        gu, gu_stride, gu_rb, gu_ty, dn, dn_stride, dn_rb, dn_ty = lt
        cp = self.cp
        _t0 = time.perf_counter()
        ctypes.memmove(self._pin_xq.ptr, _addr(xq), T * IK_D)
        ctypes.memmove(self._pin_xd.ptr, _addr(xd), T * (IK_D // 32) * 4)
        ctypes.memmove(self._pin_sel.ptr, _addr(sel), n * 4)
        for i in range(n):
            mask[i] = 1
        st = self._stream.ptr
        cp.cuda.runtime.memcpyAsync(self._xq_d.data.ptr, self._pin_xq.ptr, T * IK_D, 1, st)
        cp.cuda.runtime.memcpyAsync(self._xd_d.data.ptr, self._pin_xd.ptr, T * (IK_D // 32) * 4, 1, st)
        cp.cuda.runtime.memcpyAsync(self._sel_d.data.ptr, self._pin_sel.ptr, n * 4, 1, st)
        _t1 = time.perf_counter()
        self.t["copy"] += _t1 - _t0
        self.t["layers"] += 1
        total = n * IK_FF
        with self._stream:
            self.fn_gu(((total + 127) // 128,), (128,),
                       (gu, np.int64(gu_stride), np.int64(gu_rb), np.int32(gu_ty),
                        self._xq_d, np.int32(IK_D), self._xd_d, np.int32(IK_D // 32),
                        self._sel_d, self._h_d,
                        self.tabs["g16"], self.tabs["g17"], self.tabs["g18"], self.tabs["g19"],
                        self.tabs["g21"], self.tabs["g22"], self.tabs["ks"], np.int32(T)))
            nq = n * (IK_FF // 32)
            self.fn_quant(((nq + 127) // 128,), (128,), (self._h_d, self._hq_d, self._hd_d, np.int32(n)))
            total = n * IK_D
            self.fn_dn(((total + 127) // 128,), (128,),
                       (dn, np.int64(dn_stride), np.int64(dn_rb), np.int32(dn_ty),
                        self._hq_d, self._hd_d, self._sel_d, self._out_d,
                        self.tabs["iq4nl"], np.int32(T)))
        self.t["launch"] += time.perf_counter() - _t1
        return 0

    def _moe_wait(self, ctx, ip, T, out):
        del ctx, ip
        if T <= 0 or T > self.maxT or not self._lt:
            return
        n = T * IK_NU * IK_D * 4
        _t0 = time.perf_counter()
        self.cp.cuda.runtime.memcpyAsync(self._pin_out.ptr, self._out_d.data.ptr, n, 2, self._stream.ptr)
        self._stream.synchronize()
        _t1 = time.perf_counter()
        ctypes.memmove(_addr(out), self._pin_out.ptr, n)
        self.t["sync"] += _t1 - _t0
        self.t["d2h"] += time.perf_counter() - _t1

    def close(self):
        if getattr(self, "_hooks", None) is not None:
            empty = _IkGpuHooks()
            try:
                self.engine.lib.ik_set_gpu_hooks(ctypes.byref(empty))
            except Exception:
                pass
            self._hooks = None
        self._lt = {}
        try:
            self._mm.close()
            self._fh.close()
        except Exception:
            pass
        self._mm = None
        self._fh = None


def attach(engine, layers=None, log=print):
    return IkHipMoE(engine, layers=layers, log=log)
