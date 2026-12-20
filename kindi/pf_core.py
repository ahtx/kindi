"""Kindi's shared prompt-reading (prefill) kernels (kindi/pf_core.cu): compiled at run time with NVRTC for the card's
own architecture, loaded into its primary context (the one PyTorch uses) and launched on the caller's stream.

attn_prefill: tiled causal attention of a prompt chunk (sm_75+; fp16 tensor cores, fp32 softmax and accumulation),
with GQA tile sharing, a ring or linear K/V cache, a sliding window, and optional relative-position bias, sink logit
and output gate (the Inkling and qwen35 layers). Arguments are device pointers (ints) or tensors; strides in
elements."""
import ctypes
import os

from kindi.qx_gpu import Kernels, is_hip

HERE = os.path.dirname(os.path.abspath(__file__))
KERNELS = ("k_gdn_chunk", "k_gdn_wy", "k_gdn_wys", "k_fa_h64", "k_fa_h128", "k_fa_h256", "k_fa_f64", "k_fa_f128", "k_fa_f256", "k_moe_sort",
           "k_fa_bh64", "k_fa_bh128", "k_fa_bf64", "k_fa_bf128", "k_fa_dh64", "k_fa_dh128", "k_fa_dbh64",
           "k_fa_dbh128", "k_swiglu_split")
# KINDI_PF_DB (default 1): fp16 K/V on sm_80+ with head sizes 64 / 128 load the next key tile during this one
# (k_fa_d*: the same values and results); 0: one stage
DB = os.environ.get("KINDI_PF_DB", "1") != "0"
# KINDI_PF_BIAS_TC (default 1): with a relative-position bias on sm_80+ (head sizes 64 / 128), the bias band on the
# tensor cores (k_fa_b*: R and the table in fp16 for that product); 0: the fp32 per-score dot
BIAS_TC = os.environ.get("KINDI_PF_BIAS_TC", "1") != "0"
PF_ROWS = 64
FA_BK = {64: 64, 128: 64, 256: 32}
# AMD (hipRTC, the WMMA kernels of pf_core.cu's PF_HIP branch): keys per tile within the 64 KB a block may use (the
# value tile is kept transposed); KINDI_PF_HIP_BK="bk64,bk128,bk256" overrides (multiples of 16)
# the kernels pf_core.cu's PF_HIP branch builds (the others are NVIDIA-only and gated off on AMD)
HIP_ONLY = ("k_gdn_chunk", "k_gdn_wy", "k_gdn_wys")          # in pf_core.cu's PF_HIP branch only (KINDI_QXG_GDN_FUSED, AMD opt-in)
HIP_KERNELS = ("k_fa_h64", "k_fa_h128", "k_fa_h256", "k_fa_f64", "k_fa_f128", "k_fa_f256", "k_moe_sort",
               "k_gdn_chunk", "k_gdn_wy", "k_gdn_wys")
HIP_BK = dict(zip((64, 128, 256), (int(v) for v in os.environ.get("KINDI_PF_HIP_BK", "64,32,16").split(","))))


class FaArgs(ctypes.Structure):
    _fields_ = [("q", ctypes.c_void_p), ("qst", ctypes.c_longlong), ("qsh", ctypes.c_longlong),
                ("k", ctypes.c_void_p), ("v", ctypes.c_void_p), ("kst", ctypes.c_longlong), ("ksh", ctypes.c_longlong),
                ("o", ctypes.c_void_p), ("ost", ctypes.c_longlong), ("osh", ctypes.c_longlong),
                ("T", ctypes.c_int), ("Hq", ctypes.c_int), ("Hkv", ctypes.c_int),
                ("pos0", ctypes.c_longlong), ("cap", ctypes.c_int), ("window", ctypes.c_int), ("scale", ctypes.c_float),
                ("btab", ctypes.c_void_p), ("bn", ctypes.c_int),
                ("br", ctypes.c_void_p), ("brst", ctypes.c_longlong), ("brsh", ctypes.c_longlong),
                ("sink", ctypes.c_void_p), ("sst", ctypes.c_longlong), ("ssh", ctypes.c_longlong),
                ("gate", ctypes.c_void_p), ("gst", ctypes.c_longlong)]


def hip_opts(gfx):
    """pf_core.cu's hipRTC options for the card gfx (tools/hip_compile_check.py uses the same list)"""
    opts = [("--gpu-architecture=" + gfx).encode(), b"--std=c++14"]
    opts += [("-DFA_BK_%d=%d" % (d, bk)).encode() for d, bk in sorted(HIP_BK.items())]
    # KINDI_QXG_CFLAGS (development): extra -D options, as in qx_gpu
    return opts + [o.encode() for o in os.environ.get("KINDI_QXG_CFLAGS", "").split() if o.startswith("-D")]


class PF(object):
    def __init__(self):
        self.qx = Kernels()                       # its NVRTC discovery and error check
        self.cu = self.qx.cu
        self.mod = {}
        self.caps = {}                            # card -> (major, minor), read without building the module
        self.fail = {}                            # card -> the build error: raised again, never rebuilt

    def _compile(self, major, minor, dev=0):
        """the module's bytes, kept in the kernel cache on disk (kindi.qx_gpu.kernel_cache)"""
        from kindi.qx_gpu import kernel_cache, _gfx
        src = open(os.path.join(HERE, "pf_core.cu"), encoding="utf-8").read().encode()
        arch = _gfx(dev) if is_hip() else "sm_%d%d" % (major, minor)
        key = [src, arch, self.qx.nvrtc_version, is_hip(), sorted(HIP_BK.items()) if is_hip() else "",
               os.environ.get("KINDI_QXG_CFLAGS", "") if is_hip() else ""]
        return kernel_cache("pf_core-" + arch, key, lambda: self._build_nvrtc(major, minor, dev, src))

    def _build_nvrtc(self, major, minor, dev, src):
        N = self.qx.nvrtc
        prog = ctypes.c_void_p()
        if N.nvrtcCreateProgram(ctypes.byref(prog), src, b"pf_core.cu", 0, None, None):
            raise RuntimeError("nvrtcCreateProgram failed")
        if is_hip():
            from kindi.qx_gpu import _gfx
            opts = hip_opts(_gfx(dev))
        else:
            opts = [("--gpu-architecture=sm_%d%d" % (major, minor)).encode(), b"-default-device", b"--std=c++14"]
        r = N.nvrtcCompileProgram(prog, len(opts), (ctypes.c_char_p * len(opts))(*opts))
        n = ctypes.c_size_t()
        N.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
        log = ctypes.create_string_buffer(n.value)
        N.nvrtcGetProgramLog(prog, log)
        if r:
            raise RuntimeError("NVRTC: pf_core.cu did not compile:\n" + log.value.decode(errors="replace"))
        if is_hip():                                    # the card's code object (the shim's 'PTX')
            N.nvrtcGetPTXSize(prog, ctypes.byref(n))
            out = ctypes.create_string_buffer(n.value)
            if N.nvrtcGetPTX(prog, out):
                raise RuntimeError("hiprtcGetCode failed")
        else:
            N.nvrtcGetCUBINSize(prog, ctypes.byref(n))
            out = ctypes.create_string_buffer(n.value)
            if N.nvrtcGetCUBIN(prog, out):
                raise RuntimeError("nvrtcGetCUBIN failed")
        N.nvrtcDestroyProgram(ctypes.byref(prog))
        return out.raw

    def _fns(self, dev):
        if dev in self.fail:
            # pf_core.cu does not build for this card (below sm_75: ldmatrix). A caller that catches the error and
            # asks again (qwen35moe's attention check, once per layer and chunk) must not rebuild it each time: a
            # failed NVRTC build takes about 3 s (Ornith read on 2x K1200: 105 -> 19 tok/s, 1.0 integration)
            raise self.fail[dev]
        if dev not in self.mod:
            try:
                self.mod[dev] = self._load(dev)
            except Exception as e:  # noqa: BLE001 - kept and raised again above
                self.fail[dev] = e
                raise
        else:
            self.qx._chk(self.cu.cuCtxSetCurrent(self.mod[dev][0]), "cuCtxSetCurrent")
        return self.mod[dev]

    def _load(self, dev):
        """card dev's module: (context, kernels, capability, shared-memory limit, kernels opted into more)"""
        cu = self.cu
        d = ctypes.c_int()
        self.qx._chk(cu.cuDeviceGet(ctypes.byref(d), dev), "cuDeviceGet")
        ctx = ctypes.c_void_p()
        self.qx._chk(cu.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), d), "cuDevicePrimaryCtxRetain")
        self.qx._chk(cu.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")
        ma, mi, sm = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        cu.cuDeviceGetAttribute(ctypes.byref(ma), 75, d)
        cu.cuDeviceGetAttribute(ctypes.byref(mi), 76, d)
        cu.cuDeviceGetAttribute(ctypes.byref(sm), 97, d)        # MAX_SHARED_MEMORY_PER_BLOCK_OPTIN
        mod = ctypes.c_void_p()
        self.qx._chk(cu.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p(self._compile(ma.value, mi.value, dev))),
                     "cuModuleLoadData pf_core")
        fns = {}
        for k in KERNELS:
            if is_hip() and k not in HIP_KERNELS:             # NVIDIA-only kernels: not built on AMD
                continue
            if not is_hip() and k in HIP_ONLY:                # AMD-only kernels: not built on NVIDIA
                continue
            f = ctypes.c_void_p()
            self.qx._chk(cu.cuModuleGetFunction(ctypes.byref(f), mod, k.encode()), "cuModuleGetFunction " + k)
            fns[k] = f
        smax = 65536 if is_hip() else sm.value                # AMD: 64 KB of LDS a block, no opt-in
        return (ctx, fns, (ma.value, mi.value), smax, set())

    def launch(self, dev, st, name, grid, block, smem, arg):
        f = ctypes.c_void_p(self.kernel(dev, name, smem))
        params = (ctypes.c_void_p * 1)(ctypes.cast(ctypes.pointer(arg), ctypes.c_void_p))
        g = tuple(grid) + (1,) * (3 - len(grid))
        self.qx._chk(self.cu.cuLaunchKernel(f, g[0], g[1], g[2], block, 1, 1, smem, ctypes.c_void_p(st), params, None),
                     "launch " + name)

    def kernel(self, dev, name, smem=0):
        """the CUfunction (an int) of kernel name on card dev, with its dynamic shared memory limit raised to smem
        bytes when that is above 48 KB: for callers that launch from their own code (the Inkling C engine)"""
        ctx, fns, cc, smax, opted = self._fns(dev)
        f = fns[name]
        if smem > 48 * 1024 and name not in opted:
            if smem > smax:
                raise RuntimeError("%s needs %d bytes of shared memory; the card allows %d" % (name, smem, smax))
            if not is_hip():                                      # AMD: up to 64 KB without an opt-in
                self.qx._chk(self.cu.cuFuncSetAttribute(f, 8, smem), "cuFuncSetAttribute")
            opted.add(name)
        return f.value

    def launch_args(self, dev, st, name, grid, block, args, smem=0):
        """args: ("p", pointer) / ("i", int) / ("l", int64) / ("f", float), as qx_gpu's launch"""
        f = ctypes.c_void_p(self.kernel(dev, name, smem))
        conv = {"p": lambda v: ctypes.c_void_p(int(v)), "i": lambda v: ctypes.c_int(int(v)),
                "l": lambda v: ctypes.c_longlong(int(v)), "f": lambda v: ctypes.c_float(float(v))}
        vals = [conv[k](v) for k, v in args]
        params = (ctypes.c_void_p * len(vals))(*[ctypes.cast(ctypes.pointer(v), ctypes.c_void_p) for v in vals])
        g = tuple(grid) + (1,) * (3 - len(grid))
        self.qx._chk(self.cu.cuLaunchKernel(f, g[0], g[1], g[2], block, 1, 1, smem, ctypes.c_void_p(st), params, None),
                     "launch " + name)

    def cc(self, dev):
        """the card's compute capability (major, minor), from the driver: no module build (the capability checks
        below must not build pf_core.cu on cards it does not support)"""
        if dev not in self.caps:
            if dev in self.mod:
                self.caps[dev] = self.mod[dev][2]
            else:
                d, ma, mi = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
                self.qx._chk(self.cu.cuDeviceGet(ctypes.byref(d), dev), "cuDeviceGet")
                self.cu.cuDeviceGetAttribute(ctypes.byref(ma), 75, d)
                self.cu.cuDeviceGetAttribute(ctypes.byref(mi), 76, d)
                self.caps[dev] = (ma.value, mi.value)
        return self.caps[dev]


_PF = None


def lib():
    global _PF
    if _PF is None:
        _PF = PF()
    return _PF


def kernel(dev, name, smem=0):
    """public: the CUfunction (int) of a pf_core kernel on card dev, its shared-memory limit set for smem bytes"""
    return lib().kernel(dev, name, smem)


def fa_smem(D, bias_tc=False, db=False):
    """dynamic shared memory of the k_fa_* kernel for head size D (bytes); bias_tc: of the k_fa_b* kernel; db: the
    two-stage k_fa_d* kernels (32-key tiles with the bias band). AMD: the WMMA kernel's Q rows, key tile and value
    tile transposed (fp16)"""
    if is_hip():
        return (PF_ROWS + HIP_BK[D]) * (D + 8) * 2 + D * (HIP_BK[D] + 8) * 2
    bk = (32 if bias_tc else 64) if db else FA_BK[D]
    base = (PF_ROWS + 2 * (2 if db else 1) * bk) * (D + 8) * 2
    return base + ((PF_ROWS + 128) * 24 * 2 + 4 * 16 * 80 * 4 if bias_tc else 0)


def db_ok(dev, D, kv_fp32):
    """the two-stage kernels take this call"""
    return DB and cuda_build() and not kv_fp32 and D in (64, 128) and lib().cc(dev) >= (8, 0)


def bias_tc_ok(dev, D):
    """the k_fa_b* kernel (bias on tensor cores) runs here for head size D"""
    return BIAS_TC and D in (64, 128) and not is_hip() and lib().cc(dev) >= (8, 0)


def cuda_build():
    """PyTorch is a CUDA build (not ROCm/HIP)"""
    return not is_hip()


def attn_ok(dev, D):
    """the tiled kernel runs on this card (sm_75+; AMD: RDNA3 / RDNA4 WMMA) for this head size"""
    if is_hip():
        from kindi.qx_gpu import wmma
        return D in HIP_BK and wmma(dev)
    return D in FA_BK and lib().cc(dev) >= (7, 5)


def _ptr(t):
    return 0 if t is None else (t if isinstance(t, int) else t.data_ptr())


def attn_prefill(dev, st, q, k, v, out, *, T, Hq, Hkv, D, pos0, scale, q_strides, kv_strides, o_strides, cap=0,
                 window=0, kv_fp32=False, bias_tab=None, bias_n=0, bias_r=None, r_strides=(0, 0), sink=None,
                 sink_strides=(0, 0), gate=None, gate_stride_t=0):
    """out[t, h, :] = softmax over visible keys (and the sink) of q[t, h] . k[slot, h // G] * scale + bias, times v,
    times sigmoid(gate[t, h * D:(h + 1) * D]) when given. Queries t = 0 .. T - 1 sit at positions pos0 + t; key
    position p at slot p % cap (cap > 0) or p, visible when p <= qpos and (window <= 0 or qpos - p < window). q, out
    fp32; k, v fp16 (or fp32 with kv_fp32). Every stride and D a multiple of 8 values (16-byte loads)."""
    G = Hq // Hkv
    assert Hq % Hkv == 0 and G <= PF_ROWS and D in FA_BK
    tpb = PF_ROWS // G
    a = FaArgs(_ptr(q), q_strides[0], q_strides[1], _ptr(k), _ptr(v), kv_strides[0], kv_strides[1], _ptr(out),
               o_strides[0], o_strides[1], T, Hq, Hkv, pos0, cap, window, scale, _ptr(bias_tab), bias_n,
               _ptr(bias_r), r_strides[0], r_strides[1], _ptr(sink), sink_strides[0], sink_strides[1], _ptr(gate),
               gate_stride_t)
    btc = bias_tab is not None and bias_tc_ok(dev, D)
    db = db_ok(dev, D, kv_fp32)
    smem = fa_smem(D, btc, db)
    if db:
        name = ("k_fa_dbh%d" if btc else "k_fa_dh%d") % D
    else:
        name = ("k_fa_b%s%d" if btc else "k_fa_%s%d") % ("f" if kv_fp32 else "h", D)
    lib().launch(dev, st, name, ((T + tpb - 1) // tpb, Hkv), 128, smem, a)


def moe_sort(dev, st, idx, T, nsel, n_exp, bn, maxtiles, pstart, ptok, pslot, tiles, info):
    """P4: the (token, slot) pairs of idx [T, nsel] (int32, on the card) grouped by expert on the card (k_moe_sort):
    pstart [n_exp + 1], ptok / pslot [T * nsel], tiles [maxtiles, 4] int32 (padded with empty tiles), info [2]
    (pairs, tiles). No host round trip: the tiled expert GEMM launches with maxtiles = ceil(T * nsel / bn) + n_exp."""
    assert n_exp <= 1024
    lib().launch_args(dev, st, "k_moe_sort", (1,), 1024,
                      [("p", _ptr(idx)), ("i", T), ("i", nsel), ("i", n_exp), ("i", bn), ("i", maxtiles),
                       ("p", _ptr(pstart)), ("p", _ptr(ptok)), ("p", _ptr(pslot)), ("p", _ptr(tiles)), ("p", _ptr(info))])


def swiglu(dev, st, y, T, F, h):
    """h [T, F] = silu(y[:, :F]) * y[:, F:] for y [T, 2F] fp32 (contiguous)"""
    n = T * F
    lib().launch_args(dev, st, "k_swiglu_split", (min((n + 255) // 256, 65535),), 256,
                      [("p", _ptr(y)), ("i", T), ("i", F), ("p", _ptr(h))])


def gdn_ok(dev):
    """k_gdn_chunk (the prompt's gated delta rule in chunks, one launch a layer call) runs here: AMD builds only"""
    return is_hip()


# KINDI_QXG_GDN_WY=T (default 1024): calls of T tokens or more run k_gdn_chunk's recurrence in two passes (k_gdn_wy
# over every chunk at once, then k_gdn_wys's walk with only the state products; 780M, tools/gdn_fused_check.py:
# T=2048 22.5 -> 13.5 ms, T=512 6 -> 8.3 ms, so short calls keep k_gdn_chunk); 0: never
GDN_WY = int(os.environ.get("KINDI_QXG_GDN_WY", "1024") or 0)


def gdn_chunk(dev, st, T, nk, nv, q, k, v, g, beta, S, out):
    """the gated delta rule over T tokens in chunks of 32 (k_gdn_chunk; the recurrence of qx_gpu's k_gdn, fp32):
    q, k [T, nk, 128], v, out [T, nv, 128], g, beta [T, nv], S [nv, 128, 128] in and out; contiguous fp32"""
    if T > 0 and GDN_WY and T >= GDN_WY:
        import torch
        nch = (T + 31) // 32
        dv_ = torch.device("cuda", dev)
        scr = torch.empty(nch * nv * 32 * (128 + 128 + 32 + 1), dtype=torch.float32, device=dv_)
        w = scr.data_ptr()
        u = w + 4 * nch * nv * 32 * 128
        p = u + 4 * nch * nv * 32 * 128
        gm = p + 4 * nch * nv * 32 * 32
        lib().launch_args(dev, st, "k_gdn_wy", (nch, nv), 256,
                          [("i", T), ("i", nk), ("i", nv), ("p", _ptr(q)), ("p", _ptr(k)), ("p", _ptr(v)), ("p", _ptr(g)),
                           ("p", _ptr(beta)), ("p", w), ("p", u), ("p", p), ("p", gm)])
        lib().launch_args(dev, st, "k_gdn_wys", (nv, 4), 256,
                          [("i", T), ("i", nk), ("i", nv), ("p", _ptr(q)), ("p", _ptr(k)), ("p", w), ("p", u), ("p", p),
                           ("p", gm), ("p", _ptr(S)), ("p", _ptr(out))])
        # (scr is freed on the current stream, the one the kernels run on: the caching allocator orders its reuse)
        return
    if T > 0:
        lib().launch_args(dev, st, "k_gdn_chunk", (nv, 4), 256,
                          [("i", T), ("i", nk), ("i", nv), ("p", _ptr(q)), ("p", _ptr(k)), ("p", _ptr(v)), ("p", _ptr(g)),
                           ("p", _ptr(beta)), ("p", _ptr(S)), ("p", _ptr(out))])
