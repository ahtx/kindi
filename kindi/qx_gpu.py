"""Launcher of the Flash-Next card kernels (kindi/qx_gpu.cu): compiled at run time with NVRTC to PTX, loaded with
the CUDA driver API into each card's primary context (the one PyTorch uses), and launched on PyTorch's stream.
No CUDA toolkit is needed: NVRTC comes with PyTorch (or set KINDI_NVRTC to the library), the driver API with the
driver. Works on Linux and on Windows.

Arguments are device pointers (int: tensor.data_ptr()), ints and floats; the caller owns the memory."""
import ctypes
import glob
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_F32, _I32, _I64 = struct.Struct("<f"), struct.Struct("<I"), struct.Struct("<Q")   # launch(): argument slots
# the formats of k_fgu (gate/up) and k_fdn (down): values and bytes per weight block (qx_gpu.cu XG<TY>)
XG_PER = {22: 256, 18: 256, 21: 256, 23: 256, 20: 32, 42: 64, 16: 256, 17: 256, 19: 256, 29: 256}
XG_BYTES = {22: 82, 18: 98, 21: 110, 23: 136, 20: 18, 42: 18, 16: 66, 17: 74, 19: 50, 29: 56}
KERNELS = ("k_quant", "k_quant256", "k_gate_up", "k_down", "k_gate_up_ik_situ", "k_down_ik", "k_combine", "k_dense", "k_gdn", "k_gate_up_slots", "k_down_slots",
           "k_fgu", "k_fgu_iq1", "k_fdn", "k_fdn256", "k_fgu_ptrs_situ", "k_fgu_iq1_ptrs_situ", "k_fdn_ptrs",
           "k_combine_sel", "k_dense1", "k_dense8", "k_rms_g", "k_silu_s", "k_mix_out", "k_write", "k_dot",
           "k_swiglu", "k_router", "k_conv1", "k_gdn1", "k_gnorm", "k_dense8m", "k_combine_hot", "k_deq",
           "k_ma_seq", "k_ma_post", "k_ma_wait", "k_dense8T", "k_dense8mT", "k_dense_tc", "k_dense_tcm",
           "k_rms_gT", "k_mix_outT", "k_writeT", "k_dotT", "k_routerT", "k_combine_selT", "k_conv1T", "k_gdn1T", "k_gdn1T_compact",
           "k_gnormT", "k_pick", "k_deq_row", "k_fetch_plan", "k_fetch_copy", "k_fetch_reset", "k_window_restore",
           "k_quant_ab", "k_quant_w", "k_silu_quant_w", "k_deq_q8r", "k_deq16_q8r", "k_deq16_q8r_vec4",
           "k_deq16", "k_gdn4", "k_gdn8", "k_gdn_conv", "k_gdn_state", "k_gdn_norm", "k_xmm_tc", "k_xmm_wm", "k_xmm_wt", "k_q8_wt", "k_silu_mul", "k_fetch_apply",
           "k_xtile_iq2s", "k_xtile_iq3xxs", "k_xtile_iq3s", "k_xtile_iq4xs", "k_xtile_iq4nl", "k_xtile_q20", "k_count",
           "k_qsa_prep", "k_qsa_bkey", "k_qsa_sel", "k_qsa_scores", "k_write_rms", "k_qsa_attn", "k_qsa_attn8", "k_qsa_attn8p2", "k_qsa_attn8p4", "k_qsa_attn8p8", "k_qsa_prep_h", "k_qsa_bkey_h", "k_qsa_attn_h", "k_qsa_attn8_h", "k_qsa_attn8p2_h", "k_qsa_attn8p4_h", "k_qsa_attn8p8_h", "k_row_gather2", "k_qsa_comb", "k_ts", "k_dense8T2", "k_dense8mT2",
           "k_dense8T2_1", "k_dense8T2_2", "k_dense8T2_3", "k_dense8mT2_1", "k_dense8mT2_2", "k_dense8mT2_3", "k_qx8",
           "k_gnorm_silu", "k_gnormT_silu", "k_attn_dense", "k_attn_dense_h",
           "k_tp_xadd", "k_xmm_mxf", "k_xmm_mxf1",
           "k_xtile_q4k", "k_xtile_q4k_a32", "k_xtile_q4k_a64", "k_xtile_q6k", "k_xtile_q5k", "k_xtile_ink_nvfp4", "k_xtile_ink_q8",
           "k_xtile_q4k_a64_strip", "k_xpack_q4k_strips",
           "k_xtile_ink_nvfp4i", "k_xtile_ink_nvfp4i_compact", "k_xtile_q4k_d", "k_xtile_q4k_d_a64",
           "k_xtile_q6k_d", "k_xtile_q5k_d", "k_xf_q4k_sb",
           "k_xf_q4k_n32", "k_xf_q4k_reuse_codes", "k_xf_q4k_reuse_header", "k_xf_q4k_reuse_header_sb",
           "k_xf_q4k_reuse_header_n32", "k_xf_q4k_reuse_header_n16",
           "k_xf_q4k_n16s2", "k_xf_q4k_n16s_hi", "k_xf_q4k_n32s", "k_xf_q4k_n32s_hi",
           "k_xf_q4k_strips", "k_xf_split_short_tiles",
           "k_xf_q4k_gu", "k_xf_q4k_gu64", "k_xf_q4k_gu64_pack", "k_xf_q4k_up_pack", "k_xdeq_q4k",
           "k_xf_q4k_h16", "k_xf_q4k_h16_inline",
           "k_xf_q4k_h16_reuse_codes", "k_xf_q4k_h16_reuse_header", "k_xf_q4k_h16_up_silu",
           "k_xf_q4k_h16_activation_residual",
           "k_xtile_ink_nvfp4i64", "k_dv8", "k_dv8m", "k_dv8i", "k_dv8im", "k_dv8iT", "k_dv8imT", "k_xq16", "k_dv8T", "k_dv8mT", "k_dv8Ts", "k_dv8mTs", "k_gus4", "k_dns4", "k_gus5", "k_dns5", "k_dns6", "k_qsa_fa", "k_mask_bits", "k_xsplit", "k_gus4f", "k_dns4f", "k_gus4fl", "k_dns4fl", "k_xf_q4k", "k_xres", "k_xr_q4k", "k_xr_wt", "k_xr_wt32", "k_xr_wt16", "k_xf_wt", "k_xf_wt32", "k_xf_wt16", "k_xf_wt16s", "k_xf_wt32s", "k_hg_wt", "k_hg_wt4", "k_hgx_wt", "k_q8h_wt", "k_hgx_wts", "k_q8h_wts", "k_hgx_wts4", "k_q8h_wts4", "k_hgxx_wt", "k_q8_wt4", "k_q8i3_wt4", "k_xres8", "k_xr8_wt", "k_xr8_wt32", "k_xr8_wt16", "k_xr8_wt16s", "k_xr8_wt32s", "k_xres24", "k_xr24_wt", "k_xr24_wt32", "k_xr24_wt16", "k_xr24_wt16s", "k_xr24_wt32s")
# qx_aux.cu: kernels in a module of their own, loaded on first use (NVIDIA). k_rms_gT16 in qx_gpu.cu, never launched,
# made one-token decode about 3% slower on a 3090 (betel12's bisect, 12-14); qx_gpu.cu keeps its decode build
KERNELS_AUX = ("k_rms_gT16", "k_xf_f32", "k_xf_f32b", "k_xf_f32c")
# KERNELS that qx_gpu.cu does not build for AMD (HIP): NVIDIA only (cp.async staging), never chosen on HIP. _ctx skips
# them on HIP only; tools/hip_compile_check.py checks that the HIP code object has every other name in KERNELS.
HIP_ABSENT = ("k_xf_q4k_n16s2", "k_xf_q4k_n16s_hi", "k_xf_q4k_n32s", "k_xf_q4k_n32s_hi")


def _nvrtc_paths():
    """every NVRTC library this process can see: PyTorch's, the pip nvidia packages (cu13 and the CUDA 12 cuda_nvrtc),
    CUDA_PATH / CUDA_HOME and /usr/local/cuda. KINDI_NVRTC: that library only."""
    if os.environ.get("KINDI_NVRTC"):
        return [os.environ["KINDI_NVRTC"]]
    dirs = []
    try:
        import torch
        dirs.append(os.path.join(os.path.dirname(torch.__file__), "lib"))
    except ImportError:
        pass
    for p in sys.path:
        dirs.append(os.path.join(p, "nvidia", "cu13", "lib"))
        dirs.append(os.path.join(p, "nvidia", "cu13", "bin"))
        dirs.append(os.path.join(p, "nvidia", "cuda_nvrtc", "lib"))
        dirs.append(os.path.join(p, "nvidia", "cuda_nvrtc", "bin"))
    for v in ("CUDA_PATH", "CUDA_HOME"):
        if os.environ.get(v):
            dirs += [os.path.join(os.environ[v], "bin"), os.path.join(os.environ[v], "lib64")]
    if os.name != "nt":
        dirs.append("/usr/local/cuda/lib64")
    pat = "nvrtc64_*_0.dll" if os.name == "nt" else "libnvrtc.so*"
    out, seen = [], set()
    for d in dirs:
        for h in sorted(glob.glob(os.path.join(d, pat))):
            if "builtins" in h or ".alt." in h or h.endswith(".a"):
                continue
            r = os.path.realpath(h)
            if r not in seen:
                seen.add(r)
                out.append(h)
    return out


def _open_nvrtc(path):
    """load one NVRTC with its builtins library from the same folder (preloaded: NVRTC finds it by name, which fails
    when that folder is not on the loader path, e.g. the pip cu13 package); returns (library, (major, minor))"""
    d = os.path.dirname(path)
    for b in sorted(glob.glob(os.path.join(d, "nvrtc-builtins64_*.dll" if os.name == "nt" else "libnvrtc-builtins.so*"))):
        if ".alt." not in b and not b.endswith(".a"):
            try:
                ctypes.CDLL(b, mode=getattr(ctypes, "RTLD_GLOBAL", 0))
            except OSError:
                pass
            break
    lib = ctypes.CDLL(path)
    a, b = ctypes.c_int(), ctypes.c_int()
    if lib.nvrtcVersion(ctypes.byref(a), ctypes.byref(b)):
        raise OSError("nvrtcVersion failed: " + path)
    return lib, (a.value, b.value)


def _order_nvrtc(found, driver):
    """found: [(path, (major, minor))]; driver: cuDriverGetVersion (13030 = 13.3). The newest NVRTC the driver
    supports first (its PTX ISA must not be newer than the driver's JIT; an old NVRTC can fail on current kernels:
    pip nvidia-cuda-nvrtc-cu12 12.1 leaves __dp4a unresolved, CUDA error 218 on the PTX), then any newer ones."""
    key = lambda f: f[1][0] * 1000 + f[1][1] * 10
    ok = sorted((f for f in found if key(f) <= driver), key=key, reverse=True)
    new = sorted((f for f in found if key(f) > driver), key=key)
    return ok + new


def _find_nvrtc():
    """the first NVRTC of _order_nvrtc (kept for callers that want one path)"""
    return Kernels._nvrtcs(None)[0][0]


MXF_R = 64                      # k_xmm_mxf rows a block (qx_gpu.cu MXF_R)
MXF_WHOLE = (8, 11, 20, 21, 42)  # Q8_0, Q3_K, IQ4_NL, IQ3_S, Q2_0: mxf_fl >= the block



def kernel_cache(name, parts, build):
    """the bytes of a compiled kernel module (cubin, PTX or AMD code object): from the disk cache when the same
    source, options, architecture and compiler built it before, else build() and keep it there. NVRTC takes about a
    minute for qx_gpu.cu (3090 / Threadripper 3960X, 12-12: 64 s of a fresh start's 73 s first prompt) and the module
    was built in every new process. The cache dir: the state dir ($KINDI_STATE_DIR, default ~/.kindi/state; the
    containers' /data/state-*, which survives a restart), sub-directory kernels/; KINDI_KERNEL_CACHE=0: off. The key:
    the sources, the compile options (the architecture among them), the compiler's version and the platform. A file
    whose trailing sha256 does not match is rebuilt."""
    import hashlib
    if os.environ.get("KINDI_KERNEL_CACHE", "1") == "0":
        return build()
    h = hashlib.sha256()
    for x in parts:
        b = x if isinstance(x, bytes) else str(x).encode()
        h.update(len(b).to_bytes(8, "little"))
        h.update(b)
    d = os.path.join(os.path.expanduser(os.environ.get("KINDI_STATE_DIR") or "~/.kindi/state"), "kernels")
    path = os.path.join(d, "%s-%s.bin" % (name, h.hexdigest()[:32]))
    try:
        with open(path, "rb") as f:
            blob = f.read()
        if len(blob) > 32 and hashlib.sha256(blob[:-32]).digest() == blob[-32:]:
            return blob[:-32]
    except OSError:
        pass
    out = build()
    try:
        os.makedirs(d, exist_ok=True)
        tmp = "%s.tmp%d" % (path, os.getpid())
        with open(tmp, "wb") as f:
            f.write(out + hashlib.sha256(out).digest())
        os.replace(tmp, path)
    except OSError:
        pass
    return out

def is_hip():
    """PyTorch's ROCm build (AMD cards): HIP and hipRTC stand in for the CUDA driver API and NVRTC (_HipDriver)"""
    try:
        import torch
        return getattr(torch.version, "hip", None) is not None
    except ImportError:
        return False


def tensor_cores(dev):
    """the sm_80+ paths (mma.sync, cp.async: the int8 / fp16 tensor-core kernels): NVIDIA compute 8.0 and newer.
    PyTorch's ROCm build reports the gfx number as the capability (gfx1030: 10.3), so never on AMD."""
    import torch
    return not is_hip() and torch.cuda.get_device_capability(dev)[0] >= 8


def mxf_experts_on(dev, tcx):
    """the card's routed experts in a prompt on the tiled float-FMA GEMM (k_xmm_mxf): an NVIDIA card before sm_80
    that has no tensor-core experts (KINDI_QXG_MXF=0: the CUDA-core rows)"""
    import torch
    return (not tcx and not is_hip() and torch.cuda.get_device_capability(dev)[0] < 8
            and os.environ.get("KINDI_QXG_MXF", "1") != "0")


def wmma(dev):
    """RDNA3 / 3.5 / 4 WMMA (v_wmma_i32_16x16x16_iu8): k_xmm_wm, the prompt's experts as k_xmm_tc's rows. gfx11 and
    gfx120x, each with its own operand layout in qx_gpu.cu (CDNA has MFMA instead)"""
    if not is_hip():
        return False
    d = int(getattr(dev, "index", dev) or 0)
    if d not in _WMMA:
        g = _gfx(d)
        _WMMA[d] = g.startswith(("gfx110", "gfx115", "gfx120"))
    return _WMMA[d]


_WMMA = {}


def hiprtc_opts(opts):
    """NVRTC options as hipRTC takes them (the _HipDriver shim; tools/hip_compile_check.py uses the same list)"""
    out = []
    for o in opts:
        if o == b"-default-device":                       # NVRTC only
            continue
        if o.startswith(b"--std="):
            o = b"-std=" + o[len(b"--std="):]
        out.append(o)
    # no contraction into FMAs: the expert rows keep qx_cpu.c's bits (on NVIDIA: the explicit __f*_rn)
    return out + [b"-ffp-contract=off"]


def _gfx(dev):
    """the card's gfx target (gfx1030): the hipRTC architecture"""
    import torch
    return torch.cuda.get_device_properties(dev).gcnArchName.split(":")[0]


def _loaded_lib(stem, fallbacks):
    """the library of that name the process has loaded (PyTorch's, /proc/self/maps), else the first fallback that loads"""
    if os.name != "nt":
        for line in open("/proc/self/maps"):
            f = line.split()[-1]
            if os.path.basename(f).startswith(stem + ".so"):
                return ctypes.CDLL(f)
    err = None
    for f in fallbacks:
        try:
            return ctypes.CDLL(f)
        except OSError as e:
            err = e
    raise OSError("%s not found (%s)" % (stem, err))


class _HipDriver(object):
    """The CUDA driver API and NVRTC calls of this file and of kindi/qwen4exp_gpu.py on HIP and hipRTC: the same
    names, arguments and return codes (0 = success), so the CUDA launcher code runs unchanged. A card's 'primary
    context' is its HIP device (hipSetDevice, as in PyTorch's ROCm build); the 'PTX' is the card's AMD code object."""

    def __init__(self):
        import torch
        torch.cuda.init()
        rocm = os.environ.get("ROCM_PATH", "/opt/rocm")
        tl = os.path.join(os.path.dirname(torch.__file__), "lib")
        self.hip = _loaded_lib("libamdhip64", [os.path.join(tl, "libamdhip64.so"), "libamdhip64.so",
                                               os.path.join(rocm, "lib", "libamdhip64.so")])
        self.rtc = _loaded_lib("libhiprtc", [os.path.join(tl, "libhiprtc.so"), "libhiprtc.so",
                                             os.path.join(rocm, "lib", "libhiprtc.so")])
        h = self.hip
        h.hipModuleLaunchKernel.argtypes = [ctypes.c_void_p] + [ctypes.c_uint] * 7 + [ctypes.c_void_p] * 3
        h.hipMemcpyHtoDAsync.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        h.hipHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
        h.hipHostUnregister.argtypes = [ctypes.c_void_p]
        h.hipHostMalloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
        h.hipHostGetDevicePointer.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint]

    # ---- the driver API
    def cuInit(self, flags):
        return self.hip.hipInit(flags)

    def cuDeviceGet(self, pdev, ordinal):
        ctypes.cast(pdev, ctypes.POINTER(ctypes.c_int))[0] = ordinal
        return 0

    def cuDevicePrimaryCtxRetain(self, pctx, dev):
        ctypes.cast(pctx, ctypes.POINTER(ctypes.c_void_p))[0] = dev.value + 1      # the device + 1 (never null)
        return 0

    def cuCtxSetCurrent(self, ctx):
        return self.hip.hipSetDevice(int(ctx.value if isinstance(ctx, ctypes.c_void_p) else ctx) - 1)

    def cuDeviceGetAttribute(self, pval, attr, dev):
        import torch
        cc = torch.cuda.get_device_capability(dev.value)
        ctypes.cast(pval, ctypes.POINTER(ctypes.c_int))[0] = {75: cc[0], 76: cc[1]}.get(attr, 0)
        return 0

    def cuModuleLoadData(self, pmod, image):
        return self.hip.hipModuleLoadData(pmod, image)

    def cuModuleLoadDataEx(self, pmod, image, n, opts, vals):     # NVIDIA's JIT options (PTX): none on AMD
        return self.hip.hipModuleLoadData(pmod, image)

    def cuModuleGetFunction(self, pf, mod, name):
        return self.hip.hipModuleGetFunction(pf, mod, name)

    def cuLaunchKernel(self, f, gx, gy, gz, bx, by, bz, shm, stream, params, extra):
        return self.hip.hipModuleLaunchKernel(f, gx, gy, gz, bx, by, bz, shm, stream, params, extra)

    def cuMemHostAlloc(self, pp, nbytes, flags):
        # CU_MEMHOSTALLOC_PORTABLE (1) | DEVICEMAP (2) = hipHostMallocPortable | Mapped, plus Coherent: the mailbox
        # kernels poll this memory while the CPU writes it (fine-grained, not cached on the card)
        return self.hip.hipHostMalloc(pp, nbytes, (flags & 3) | 0x40000000)

    def cuMemHostGetDevicePointer_v2(self, pd, h, flags):
        return self.hip.hipHostGetDevicePointer(pd, h, flags)

    cuMemHostGetDevicePointer = cuMemHostGetDevicePointer_v2

    def cuMemHostRegister_v2(self, p, nbytes, flags):
        # CU_MEMHOSTREGISTER_DEVICEMAP (2) and READ_ONLY (8): hipHostRegisterMapped and hipHostRegisterReadOnly
        return self.hip.hipHostRegister(p, nbytes, flags & 0x0a)

    def cuMemHostUnregister(self, p):
        return self.hip.hipHostUnregister(p)

    def cuMemcpyHtoDAsync_v2(self, dst, src, nbytes, stream):
        return self.hip.hipMemcpyHtoDAsync(dst, src, nbytes, stream)

    def __getattr__(self, name):
        # any other driver call (the virtual memory management of KINDI_QXG_EXT: cuMemCreate, cuMemMap, ...):
        # CUDA_ERROR_NOT_SUPPORTED (801), which the callers turn into their fallback (EXT: the static cache)
        if name.startswith("cu"):
            return lambda *a: 801
        raise AttributeError(name)

    # ---- NVRTC on hipRTC (the code object stands in for the PTX)
    def nvrtcCreateProgram(self, *a):
        return self.rtc.hiprtcCreateProgram(*a)

    def nvrtcCompileProgram(self, prog, n, opts):
        out = hiprtc_opts(opts[:n])
        return self.rtc.hiprtcCompileProgram(prog, len(out), (ctypes.c_char_p * len(out))(*out))

    def nvrtcGetProgramLogSize(self, prog, pn):
        return self.rtc.hiprtcGetProgramLogSize(prog, pn)

    def nvrtcGetProgramLog(self, prog, buf):
        return self.rtc.hiprtcGetProgramLog(prog, buf)

    def nvrtcGetPTXSize(self, prog, pn):
        return self.rtc.hiprtcGetCodeSize(prog, pn)

    def nvrtcGetPTX(self, prog, buf):
        return self.rtc.hiprtcGetCode(prog, buf)

    def nvrtcDestroyProgram(self, pprog):
        return self.rtc.hiprtcDestroyProgram(pprog)


def _no_thp():
    """AMD: no transparent-huge-page collapses in this process (khugepaged evicts the GPU queues mid-kernel; on the
    780M that reset the GPU). PR_SET_THP_DISABLE, inherited by children; KINDI_THP=1 leaves THP on"""
    if os.environ.get("KINDI_THP", "0") == "1" or os.name == "nt":
        return
    try:
        ctypes.CDLL(None, use_errno=True).prctl(41, 1, 0, 0, 0)
    except (OSError, AttributeError):
        pass


class Kernels(object):
    def __init__(self, arch=None):
        if is_hip():
            _no_thp()
            self.cu = _HipDriver()
        else:
            self.cu = ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
        self._chk(self.cu.cuInit(0), "cuInit")
        if is_hip():           # hipRTC through the same shim: one compiler, no fallback order
            self.nvrtcs = [("hiprtc", (0, 0), self.cu)]
        else:
            self.nvrtcs = self._nvrtcs(self.cu)        # [(path, version, library)], the best first
        self.nvrtc_path, self.nvrtc_version, self.nvrtc = self.nvrtcs[0]
        self.arch = arch
        self.ptx = {}
        self.mod = {}          # device -> {kernel name: CUfunction}
        self._maxwell_defaults()

    def _maxwell_defaults(self):
        """Maxwell (sm_5x: no dp4a, emulated with four byte products): the float one-token dense products
        (IDENSE 0) with four rows a warp (D8RW 4) unless KINDI_QXG_IDENSE / KINDI_QXG_D8RW are set, when every card
        is sm_5x. K1200 (1.0 K1, Ornith A3B, card side with stub experts): 72.4 -> 63.6 ms a token; one-token Q4_K /
        Q6_K products 24.9 -> 28.2 GB/s (tools/dense1_bench.py). Class attributes: the callers plan with
        Kernels.planT, and the process has one Kernels."""
        if "KINDI_QXG_IDENSE" in os.environ or "KINDI_QXG_D8RW" in os.environ:
            return
        n = ctypes.c_int()
        if self.cu.cuDeviceGetCount(ctypes.byref(n)) or n.value == 0:
            return
        majors = []
        for i in range(n.value):
            d, v = ctypes.c_int(), ctypes.c_int()
            if self.cu.cuDeviceGet(ctypes.byref(d), i) or self.cu.cuDeviceGetAttribute(ctypes.byref(v), 75, d):
                return                                           # 75: CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR
            majors.append(v.value)
        if all(m == 5 for m in majors):
            Kernels.IDENSE = False
            Kernels.D8RW = 4

    @staticmethod
    def _nvrtcs(cu):
        if cu is None:
            cu = ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
            cu.cuInit(0)
        v = ctypes.c_int()
        driver = v.value if cu.cuDriverGetVersion(ctypes.byref(v)) == 0 else 10 ** 6
        found, libs = [], {}
        for p in _nvrtc_paths():
            try:
                lib, ver = _open_nvrtc(p)
            except OSError:
                continue
            found.append((p, ver))
            libs[p] = lib
        if not found:
            raise OSError("NVRTC not found; set KINDI_NVRTC")
        return [(p, ver, libs[p]) for p, ver in _order_nvrtc(found, driver)]

    def _chk(self, r, what):
        if r:
            raise RuntimeError("qx_gpu: %s failed (CUDA driver error %d)" % (what, r))

    def _compile(self, arch):
        if arch in self.ptx:
            return self.ptx[arch]
        src = open(os.path.join(HERE, "qx_gpu.cu"), encoding="utf-8").read().encode()
        hdr = open(os.path.join(HERE, "nbq_grids.h"), encoding="utf-8").read().encode()
        mah = open(os.path.join(HERE, "moeaccel.cuh"), encoding="utf-8").read().encode()
        opts = self._opts(arch)
        out = kernel_cache("qx_gpu-" + arch, [src, hdr, mah, arch, b" ".join(opts), self.nvrtc_version, is_hip()],
                           lambda: self._nvrtc_build(arch, src, hdr, mah, opts))
        self.ptx[arch] = out
        return out

    def _compile_aux(self, arch):
        """the qx_aux.cu module for arch (the same options and NVRTC as qx_gpu.cu; its own cache entry)"""
        key = ("qx_aux.cu", arch)
        if key in self.ptx:
            return self.ptx[key]
        src = open(os.path.join(HERE, "qx_aux.cu"), encoding="utf-8").read().encode()
        opts = self._opts(arch)
        out = kernel_cache("qx_aux-" + arch, [src, arch, b" ".join(opts), self.nvrtc_version, is_hip()],
                           lambda: self._nvrtc_build(arch, src, b"", b"", opts, b"qx_aux.cu"))
        self.ptx[key] = out
        return out

    def _aux(self, dev, fns):
        """load qx_aux.cu into card dev's context (the current one: _ctx ran) and add its kernels to fns"""
        cu = self.cu
        d, ma, mi = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        self._chk(cu.cuDeviceGet(ctypes.byref(d), dev), "cuDeviceGet")
        cu.cuDeviceGetAttribute(ctypes.byref(ma), 75, d)
        cu.cuDeviceGetAttribute(ctypes.byref(mi), 76, d)
        mod = ctypes.c_void_p()
        done = False
        if not self.arch and os.environ.get("KINDI_QXG_CUBIN", "1") != "0":
            try:
                self._load(cu, mod, self._compile_aux("sm_%d%d" % (ma.value, mi.value)), ma.value)
                done = True
            except Exception:  # noqa: BLE001 - the PTX below
                mod = ctypes.c_void_p()
        if not done:
            self._load(cu, mod, self._compile_aux(self.arch or "compute_%d%d" % (ma.value, mi.value)), ma.value)
        for k in KERNELS_AUX:
            f = ctypes.c_void_p()
            self._chk(cu.cuModuleGetFunction(ctypes.byref(f), mod, k.encode()), "cuModuleGetFunction " + k)
            fns[k] = f

    def _opts(self, arch):
        opts = [("--gpu-architecture=" + arch).encode(), b"-default-device", b"--std=c++14",
                ("-DXG_RW=%d" % self.D8RW).encode(),
                ("-DXG_DV8Q=%d" % int(os.environ.get("KINDI_QXG_DV8Q", "1"))).encode(),
                ("-DXG_DV8_ACC4=%d" % int(os.environ.get("KINDI_QXG_DV8_ACC4", "0") == "1")).encode(),
                ("-DXG_XTMINB=%d" % int(os.environ.get("KINDI_QXG_XTMINB", "1"))).encode(),
                ("-DXG_DV8MINB=%d" % int(os.environ.get("KINDI_QXG_DV8MINB", "1"))).encode(),
                ("-DXG_DV8T_RWMAX=%d" % self.dv8T_rwmax()).encode(),
                ("-DXG_DV8TSMINB=%d" % int(os.environ.get("KINDI_QXG_DV8TSMINB", "2"))).encode(),
                ("-DXG_D8MINB=%d" % int(os.environ.get("KINDI_QXG_D8MINB", "3"))).encode(),
                ("-DXG_GL=%d" % self.FS_GL).encode(),
                ("-DXG_I2F=%d" % int(os.environ.get("KINDI_QXG_I2F", "1"))).encode(),
                ("-DXG_D8TMINB=%d" % int(os.environ.get("KINDI_QXG_D8TMINB", "3"))).encode(),
                ("-DXG_ROUTER2=%d" % int(os.environ.get("KINDI_QXG_ROUTER2", "1"))).encode(),
                ("-DXG_Q6T=%d" % int(os.environ.get("KINDI_QXG_Q6T", "1"))).encode(),
                ("-DXG_KQ5=%d" % int(os.environ.get("KINDI_QXG_KQ5", "3"))).encode(),
                ("-DXG_IDENSE=%d" % int(self.IDENSE)).encode(), ("-DXW_W=%d" % self.XW_W).encode()]
        # KINDI_QXG_CFLAGS (development): extra -D options for kernel experiments, space separated; -lineinfo for
        # compute-sanitizer / Nsight source lines (no effect on the code)
        opts += [o.encode() for o in os.environ.get("KINDI_QXG_CFLAGS", "").split()
                 if o.startswith("-D") or o == "-lineinfo"]
        if arch.startswith("sm_") and int(arch[3:]) < 70 and os.environ.get("KINDI_QXG_DLCM", "auto") != "0":
            opts.append(b"-Xptxas=-dlcm=ca")    # the PTX path's CU_JIT_CACHE_MODE, set at compile time for a cubin
        return opts

    def _nvrtc_build(self, arch, src, hdr, mah, opts, fname=b"qx_gpu.cu"):
        N = self.nvrtc
        prog = ctypes.c_void_p()
        names = (ctypes.c_char_p * 2)(b"nbq_grids.h", b"moeaccel.cuh")
        srcs = (ctypes.c_char_p * 2)(hdr, mah)
        r = N.nvrtcCreateProgram(ctypes.byref(prog), src, fname, 2, srcs, names)
        if r:
            raise RuntimeError("nvrtcCreateProgram failed (%d)" % r)
        r = N.nvrtcCompileProgram(prog, len(opts), (ctypes.c_char_p * len(opts))(*opts))
        n = ctypes.c_size_t()
        N.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
        log = ctypes.create_string_buffer(n.value)
        N.nvrtcGetProgramLog(prog, log)
        if r:
            raise RuntimeError("NVRTC: %s did not compile:\n" % fname.decode() + log.value.decode(errors="replace"))
        if arch.startswith("sm_"):     # a cubin: loads on any driver of the same CUDA major, unlike PTX (needs a new enough JIT)
            N.nvrtcGetCUBINSize(prog, ctypes.byref(n))
            ptx = ctypes.create_string_buffer(n.value)
            if N.nvrtcGetCUBIN(prog, ptx):
                raise RuntimeError("nvrtcGetCUBIN failed")
        else:
            N.nvrtcGetPTXSize(prog, ctypes.byref(n))
            ptx = ctypes.create_string_buffer(n.value)
            N.nvrtcGetPTX(prog, ptx)
        N.nvrtcDestroyProgram(ctypes.byref(prog))
        return ptx.raw

    def make_current(self, dev):
        """card dev's primary context current in the calling thread (a new thread has none for the driver API calls
        until a runtime call happens to make one current)"""
        self._ctx(dev)
        d, ctx = ctypes.c_int(), ctypes.c_void_p()
        self._chk(self.cu.cuDeviceGet(ctypes.byref(d), dev), "cuDeviceGet")
        self._chk(self.cu.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), d), "cuDevicePrimaryCtxRetain")
        self._chk(self.cu.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")
        self.cu.cuDevicePrimaryCtxRelease(d)

    def _ctx(self, dev):
        """make card dev's primary context current in this thread; load the module there once"""
        cu = self.cu
        if dev in self.mod:
            self._chk(cu.cuCtxSetCurrent(self.mod[dev][0]), "cuCtxSetCurrent")
            return self.mod[dev][1]
        d = ctypes.c_int()
        self._chk(cu.cuDeviceGet(ctypes.byref(d), dev), "cuDeviceGet")
        ctx = ctypes.c_void_p()
        if dev not in self.mod:
            self._chk(cu.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), d), "cuDevicePrimaryCtxRetain")
            self._chk(cu.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")
            ma, mi = ctypes.c_int(), ctypes.c_int()
            cu.cuDeviceGetAttribute(ctypes.byref(ma), 75, d)          # compute capability major
            cu.cuDeviceGetAttribute(ctypes.byref(mi), 76, d)
            arch = self.arch or (_gfx(dev) if is_hip() else "compute_%d%d" % (ma.value, mi.value))
            # the NVRTCs in order (the newest the driver supports first); one that cannot build or load the kernels
            # (an old NVRTC: CUDA error 218 on its PTX) gives way to the next, and the module keeps the one that worked
            err = None
            start = next(i for i, n in enumerate(self.nvrtcs) if n[2] is self.nvrtc)
            for i in range(start, len(self.nvrtcs)):
                path, ver, lib = self.nvrtcs[i]
                if lib is not self.nvrtc:
                    sys.stderr.write("qx_gpu: NVRTC %d.%d (%s) failed: %s; trying NVRTC %d.%d (%s)\n" % (
                        self.nvrtc_version + (self.nvrtc_path, (str(err).splitlines() or [""])[-1][:200]) + ver + (path,)))
                    self.nvrtc_path, self.nvrtc_version, self.nvrtc, self.ptx = path, ver, lib, {}
                try:
                    mod = self._build(cu, arch, ma.value, mi.value)
                    break
                except Exception as e:  # noqa: BLE001 - compile or load failure: the next NVRTC, else raise
                    err = e
                    if i + 1 == len(self.nvrtcs):
                        raise
            fns = {}
            for k in KERNELS:
                if k in HIP_ABSENT and is_hip():
                    continue
                f = ctypes.c_void_p()
                self._chk(cu.cuModuleGetFunction(ctypes.byref(f), mod, k.encode()), "cuModuleGetFunction " + k)
                fns[k] = f
            self.mod[dev] = (ctx, fns)
        else:
            self._chk(cu.cuCtxSetCurrent(self.mod[dev][0]), "cuCtxSetCurrent")
        return self.mod[dev][1]

    def _build(self, cu, arch, major, minor):
        """compile with the current NVRTC and load into the current context: the card's own cubin first (any failure
        falls back to the PTX), then the PTX for arch; returns the module"""
        if not self.arch and not is_hip() and os.environ.get("KINDI_QXG_CUBIN", "1") != "0":
            try:
                mod = ctypes.c_void_p()
                self._load(cu, mod, self._compile("sm_%d%d" % (major, minor)), major)
                return mod
            except Exception:  # noqa: BLE001
                pass
        mod = ctypes.c_void_p()
        self._load(cu, mod, self._compile(arch), major)
        return mod

    def _load(self, cu, mod, ptx, major):
        if True:
            # KINDI_QXG_DLCM (auto: on below sm_70): global loads cached in L1 (CU_JIT_CACHE_MODE = CA). Maxwell and
            # Pascal cache them only in L2 unless asked; the dense kernels' small per-lane scale reads then each go to
            # L2. Caching does not change any value, so the same bits.
            dl = os.environ.get("KINDI_QXG_DLCM", "auto")
            if dl == "1" or (dl == "auto" and major < 7):
                opt = (ctypes.c_int * 1)(14)                         # CU_JIT_CACHE_MODE
                val = (ctypes.c_void_p * 1)(2)                       # CU_JIT_CACHE_OPTION_CA
                self._chk(cu.cuModuleLoadDataEx(ctypes.byref(mod), ctypes.c_char_p(ptx), 1, opt, val),
                          "cuModuleLoadDataEx")
            else:
                self._chk(cu.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p(ptx)), "cuModuleLoadData")

    def launch(self, dev, stream, name, grid, block, args):
        """args: a list of ("p", int) pointers, ("i", int), ("l", int) 64-bit, ("f", float)"""
        fns = self._ctx(dev)
        if name not in fns and name in KERNELS_AUX:
            self._aux(dev, fns)
        if name not in fns and name in HIP_ABSENT:
            raise RuntimeError("qx_gpu: %s is NVIDIA only (not built for AMD)" % name)
        # each argument in its own 8-byte slot of one buffer (the values as the ctypes types would make them: the
        # integers wrap to their width, a float rounds to single); the driver reads each slot at its own size
        n = len(args)
        buf = ctypes.create_string_buffer(8 * n)
        for i, (kind, v) in enumerate(args):
            if kind == "f":
                _F32.pack_into(buf, 8 * i, ctypes.c_float(float(v)).value)
            elif kind == "i":
                _I32.pack_into(buf, 8 * i, int(v) & 0xFFFFFFFF)
            else:                                            # "p", "l"
                _I64.pack_into(buf, 8 * i, int(v) & 0xFFFFFFFFFFFFFFFF)
        base = ctypes.addressof(buf)
        params = (ctypes.c_void_p * n)(*range(base, base + 8 * n, 8))
        g = tuple(grid) + (1,) * (3 - len(grid))
        r = self.cu.cuLaunchKernel(fns[name], g[0], g[1], g[2], block, 1, 1, 0, ctypes.c_void_p(stream), params, None)
        self._chk(r, "launch " + name)

    # ------------------------------------------------------------ the kernels (dev: card number; st: CUstream)
    def quant(self, dev, st, x, n, q, d):
        nb = n // 32
        self.launch(dev, st, "k_quant", ((nb + 127) // 128,), 128, [("p", x), ("l", nb), ("p", q), ("p", d)])

    # ------------------------------------------------------------ the mailbox (moeaccel.cuh / moeaccel.c)
    def host_mapped(self, dev, nbytes):
        """page-locked host memory mapped into card dev's address space -> (host address, device address)"""
        self._ctx(dev)
        h = ctypes.c_void_p()
        self._chk(self.cu.cuMemHostAlloc(ctypes.byref(h), ctypes.c_size_t(nbytes), 0x01 | 0x02), "cuMemHostAlloc")
        d = ctypes.c_uint64()
        self._chk(self.cu.cuMemHostGetDevicePointer_v2(ctypes.byref(d), h, 0), "cuMemHostGetDevicePointer")
        ctypes.memset(h, 0, nbytes)
        return h.value, d.value

    # ------------------------------------------------------------ the PCIe share of the misses (item 7)
    def fetch_plan(self, dev, st, ids, n, slotmap, nf, l, smax, spare0, lst):
        self.launch(dev, st, "k_fetch_plan", (1,), 32, [("p", ids), ("i", n), ("p", slotmap), ("p", nf), ("i", l),
                                                       ("i", smax), ("i", spare0), ("p", lst)])

    def fetch_copy(self, dev, st, lst, smax, src, nb, buf, rowbytes, spare0, chunk=1 << 16):
        """src: the device addresses of expert 0's gate, up and down; nb: their bytes per expert"""
        nx = (max(nb) + chunk - 1) // chunk
        self.launch(dev, st, "k_fetch_copy", (nx, smax, 3), 256,
                    [("p", lst), ("i", smax), ("p", src[0]), ("p", src[1]), ("p", src[2]), ("l", nb[0]),
                     ("l", nb[1]), ("l", nb[2]), ("p", buf), ("l", rowbytes), ("i", spare0), ("l", chunk)])

    def fetch_apply(self, dev, st, lst, smax, slotmap, spare0):
        self.launch(dev, st, "k_fetch_apply", (1,), max(32, smax), [("p", lst), ("i", smax), ("p", slotmap),
                                                                     ("i", spare0)])

    def fetch_reset(self, dev, st, lst, smax, slotmap):
        self.launch(dev, st, "k_fetch_reset", (1,), max(32, smax), [("p", lst), ("i", smax), ("p", slotmap)])

    # KINDI_QXG_QSAK=1: the decode's QSA attention (one-token steps and verify windows alike) on four kernels instead
    # of PyTorch's per-token ops; changes the decode's bits (the gate decides)
    QSAK = os.environ.get("KINDI_QXG_QSAK", "1") == "1"            # on by default since B32/B38 (gate 174/174)

    def qsa_update(self, dev, st, pos, kx, vx, ik, kn, ikn, inv, half, eps, nkv, hd, di, ra, kc, vc, rk, bk, kv16=False):
        """Write one QSA key/value row and its block key with no query work. kv16: fp16 caches kc / vc / rk
        (k_qsa_prep_h, k_qsa_bkey_h)"""
        self.launch(dev, st, "k_qsa_prep_h" if kv16 else "k_qsa_prep", (1, nkv + 1), hd,
                    [("p", pos), ("p", 0), ("p", kx), ("p", vx), ("p", ik), ("p", 0), ("p", 0), ("p", kn),
                     ("p", 0), ("p", inv), ("i", half), ("f", eps), ("i", 0), ("i", nkv), ("i", 0), ("i", di),
                     ("p", 0), ("p", kc), ("p", vc), ("p", rk), ("p", 0)])
        self.launch(dev, st, "k_qsa_bkey_h" if kv16 else "k_qsa_bkey", (1,), di,
                    [("p", pos), ("p", rk), ("p", ikn), ("p", inv), ("i", half), ("f", eps), ("i", ra), ("p", bk)])

    def qsa(self, dev, st, T, pos, qg, kx, vx, ik, iq, qn, kn, iqn, ikn, inv, half, eps, nh, nkv, nih, hd, di, ra, nk,
            nb, lmax, kc, vc, rk, bk, qo, qi, sc, sel, ok, part, out, kv16=False, gather=None):
        """the decode attention of T tokens at positions pos [T] (int64) after their projections (k_qsa_*). kv16: the
        K/V caches kc / vc and the raw indexer keys rk in fp16 (KINDI_QXG_KV16; the *_h kernels: the same steps on the
        loaded values). gather (KINDI_QXG_KV_HOST, caches in host memory): (kg, vg, gid, row16): the selected rows
        are copied to the card buffers kg / vg [T S rows] (k_row_gather2) and the attention reads them there (gid
        [T, S]: t S + j), the same values in the same order: the same bits"""
        h = "_h" if kv16 else ""
        self.launch(dev, st, "k_qsa_prep" + h, (T, nh + nkv + nih + 1), hd,
                    [("p", pos), ("p", qg), ("p", kx), ("p", vx), ("p", ik), ("p", iq), ("p", qn), ("p", kn),
                     ("p", iqn), ("p", inv), ("i", half), ("f", eps), ("i", nh), ("i", nkv), ("i", nih), ("i", di),
                     ("p", qo), ("p", kc), ("p", vc), ("p", rk), ("p", qi)])
        self.launch(dev, st, "k_qsa_bkey" + h, (T,), di, [("p", pos), ("p", rk), ("p", ikn), ("p", inv), ("i", half),
                                                          ("f", eps), ("i", ra), ("p", bk)])
        # the block scores on k_qsa_scores (many blocks, coalesced key rows) before k_qsa_sel (on by default since
        # 1.2, f12-moe: the same bits, the same per-lane dimension order; RTX 3090 330 W, Qwen4-35B-A3B Q4_K_M, 8K
        # context: k_qsa_sel 6.10 -> 0.40 ms a token with the scores, decode 66.9 -> 108.8 tok/s; gate 187/194 as
        # the control). KINDI_QXG_QSA_SCORE_TILES=0: the single-block scoring in k_qsa_sel.
        prescore = (nb > nk and nih <= 4 and di <= 128 and not is_hip()
                    and os.environ.get("KINDI_QXG_QSA_SCORE_TILES", "1") == "1")
        score_args = [("p", pos), ("p", qi), ("p", bk), ("i", nb), ("i", nih), ("i", di), ("i", ra), ("i", nk)]
        if prescore:
            self.launch(dev, st, "k_qsa_scores", ((nb + 31) // 32, T), 128, score_args + [("p", sc)])
        self.launch(dev, st, "k_qsa_sel", (T,), 1024, score_args + [("l", lmax), ("p", sc), ("p", sel), ("p", ok),
                                                                  ("i", int(prescore))])
        S = min(nk, nb) * ra + ra - 1
        rep = nh // nkv
        attn = "k_qsa_attn"
        if rep == 8 and hd == 256 and not is_hip():
            import torch
            mode = os.environ.get("KINDI_QXG_QSA_ATTN8", "auto")
            if mode == "1" or (mode == "auto" and torch.cuda.get_device_capability(dev) == (8, 6)):
                attn = "k_qsa_attn8"
        grid = (T, nkv, 16)
        if attn == "k_qsa_attn8" and S <= 16 * 192 and os.environ.get("KINDI_QXG_QSA_PH", "1") != "0":
            # the phased k_qsa_attn8p<HB> (1.2, f12-moe): the same partials bit for bit, HB query heads a block
            # (3080 at 8K: T=1 85.6 -> 31.1 us with 2, T=2 88 -> 43 with 4, T=4 116 -> 70 and T=8 223 -> 118 with
            # 8). KINDI_QXG_QSA_PH=0: k_qsa_attn8
            hb = 2 if T == 1 else 4 if T <= 3 else 8
            attn, grid = "k_qsa_attn8p%d" % hb, (T, nkv, 16 * 8 // hb)
        if gather is not None:
            kg, vg, gid, row16 = gather
            self.launch(dev, st, "k_row_gather2", (T * S,), 64, [("p", sel), ("p", kc), ("p", vc), ("p", kg),
                                                                 ("p", vg), ("i", row16)])
            sel, kc, vc = gid, kg, vg
        self.launch(dev, st, attn + h, grid, hd, [("p", sel), ("p", ok), ("i", S), ("p", qo),
                                                              ("p", kc), ("p", vc), ("i", nkv), ("i", rep),
                                                              ("p", part), ("p", pos), ("i", ra), ("i", min(nk, nb))])
        self.launch(dev, st, "k_qsa_comb", (T, nh), hd, [("p", part), ("p", qg), ("i", nh), ("p", out)])

    def qsa_sel_attn(self, dev, st, T, sel, ok, S, K, ra, qo, qg, kc, vc, nh, nkv, hd, pos, part, out, kv16=False):
        """attention of T queries over selected cache positions (sel [T, S] int32, ok [T, S] uint8 in k_qsa_sel's
        layout: the visible blocks' positions, padding, the tail), joined with the output gate of qg [T, nh, 2 hd]:
        out [T, nh * hd]. The decode's kernels (k_qsa_attn8p8 for 8 query heads a KV head of 256 values and S up to
        16 x 192, else k_qsa_attn); kv16: fp16 caches. part: [T, nh, 16, hd + 2] fp32"""
        rep = nh // nkv
        h = "_h" if kv16 else ""
        if rep == 8 and hd == 256 and S <= 16 * 192 and not is_hip():
            name, grid = "k_qsa_attn8p8", (T, nkv, 16)
        else:
            name, grid = "k_qsa_attn", (T, nkv, 16)
        self.launch(dev, st, name + h, grid, hd, [("p", sel), ("p", ok), ("i", S), ("p", qo), ("p", kc), ("p", vc),
                                                 ("i", nkv), ("i", rep), ("p", part), ("p", pos), ("i", ra),
                                                 ("i", K)])
        self.launch(dev, st, "k_qsa_comb", (T, nh), hd, [("p", part), ("p", qg), ("i", nh), ("p", out)])

    def tp_xadd(self, dev, st, hin, mine, out, n, c, seq, slot_mine, flag_mine, slot_other, flag_other):
        """two-card tensor parallel: out = hin + (p0 + p1) (k_tp_xadd)"""
        self.launch(dev, st, "k_tp_xadd", (1,), 256, [("p", hin), ("p", mine), ("p", out), ("i", n), ("i", c),
                                                      ("p", seq), ("p", slot_mine), ("p", flag_mine),
                                                      ("p", slot_other), ("p", flag_other)])

    def host_mapped_on(self, dev, h):
        """the device address of page-locked host memory h (host_mapped, portable) on card dev"""
        self._ctx(dev)
        d = ctypes.c_uint64()
        self._chk(self.cu.cuMemHostGetDevicePointer_v2(ctypes.byref(d), ctypes.c_void_p(h), 0),
                  "cuMemHostGetDevicePointer")
        return d.value

    def attn_dense(self, dev, st, pos, qo, kc, vc, nkv, rep, hd, qg, part, out, half=False, heads=None):
        """one token's dense attention over the cache positions 0 .. pos (k_attn_dense; half: fp16 caches,
        k_attn_dense_h), joined with the output gate (k_qsa_comb): out [nh * hd] = softmax attention * sigmoid(gate).
        heads: the first `heads` K/V heads of caches that hold nkv a position (default all nkv)"""
        nh = nkv if heads is None else heads
        self.launch(dev, st, "k_attn_dense_h" if half else "k_attn_dense", (1, nh, 16), hd, [("p", pos), ("p", qo), ("p", kc), ("p", vc),
                                                                 ("i", nkv), ("i", rep), ("p", part)])
        self.launch(dev, st, "k_qsa_comb", (1, nh * rep), hd, [("p", part), ("p", qg), ("i", nh * rep), ("p", out)])

    def count(self, dev, st, ids, n, counts):
        self.launch(dev, st, "k_count", ((n + 127) // 128,), 128, [("p", ids), ("i", n), ("p", counts)])

    def ts(self, dev, st, buf, i):
        self.launch(dev, st, "k_ts", (1,), 32, [("p", buf), ("i", i)])

    def ma_seq(self, dev, st, seq):
        self.launch(dev, st, "k_ma_seq", (1,), 32, [("p", seq)])

    def ma_post(self, dev, st, box, seq, ids, x, T, nsel, kin, xoff):
        self.launch(dev, st, "k_ma_post", (1,), 256, [("p", box), ("p", seq), ("p", ids), ("p", x), ("i", T),
                                                     ("i", nsel), ("i", kin), ("l", xoff)])

    def ma_wait(self, dev, st, box, seq, dst, ids, slotmap, T, nsel, K, rowoff):
        self.launch(dev, st, "k_ma_wait", (T * nsel,), 256, [("p", box), ("p", seq), ("p", dst), ("p", ids),
                                                            ("p", slotmap), ("i", nsel), ("i", K), ("l", rowoff)])

    # the down input's activation block: 32 (default) or 64 (KINDI_QX_DN=64, item G: integer sums per weight block,
    # the CPU's qx_cpu.c the same through its own copy of the switch)
    DN = int(os.environ.get("KINDI_QX_DN", "32"))

    def quant_dn(self, dev, st, x, n, q, d):
        """the down input h quantized for the down rows (blocks of DN values)"""
        if self.DN == 256:                              # K-quant experts (qwen35moe): as the expert input
            self.quant256(dev, st, x, n, q, d)
        elif self.DN == 64:
            self.quant_w(dev, st, x, n, q, d, 64)
        else:
            self.quant(dev, st, x, n, q, d)

    # ------------------------------------------------------------ experts on int8 tensor cores (item G)
    def xmm_tc(self, dev, st, ty, cols, rows, ab, nu, mats, part, pstart, ptok, pslot, nsel, in_pair, xq, xs, out, ldo):
        if nu:
            self.launch(dev, st, "k_xmm_tc", ((rows + 63) // 64, nu), 128,
                        [("i", ty), ("i", cols), ("i", rows), ("i", ab), ("p", mats), ("i", part), ("p", pstart),
                         ("p", ptok), ("p", pslot), ("i", nsel), ("i", in_pair), ("p", xq), ("p", xs), ("p", out),
                         ("i", ldo)])

    # KINDI_QXG_XWT=1 (default on WMMA cards): the prompt's experts on the tiled k_xmm_wt (128 rows x a tile of up to
    # 64 pairs a block, 2 x 2 WMMA a wave), 0: k_xmm_wm. The same bits.
    XWT = os.environ.get("KINDI_QXG_XWT", "1") == "1"

    def q8_wt(self, dev, st, W, rows, cols, Q, D, T, Y, ldy):
        """Y [T, rows] (row stride ldy) = X . W^T for a Q8_0 matrix W and X as k_qx8's 8-bit integers per 32 (Q, D),
        on WMMA (AMD gfx11 / gfx12)"""
        if T >= self.Q8W4:                         # k_q8_wt4: 128 tokens a block (KINDI_QXG_Q8W4 tokens and more)
            self.launch(dev, st, "k_q8_wt4", ((rows + 127) // 128, (T + 127) // 128), 256,
                        [("p", W), ("i", rows), ("i", cols), ("p", Q), ("p", D), ("i", T), ("p", Y), ("i", ldy)])
            return
        self.launch(dev, st, "k_q8_wt", ((rows + 127) // 128, (T + 63) // 64), 256,
                    [("p", W), ("i", rows), ("i", cols), ("p", Q), ("p", D), ("i", T), ("p", Y), ("i", ldy)])

    def xmm_wt(self, dev, st, ty, cols, rows, ab, mats, part, tiles, ntiles, ptok, pslot, nsel, in_pair, xq, xs, out,
               ldo):
        """k_xmm_tc's rows with the tiled WMMA GEMM; tiles: ntiles int4 (expert, first pair, end pair, 0)"""
        if ntiles:
            self.launch(dev, st, "k_xmm_wt", ((rows + 127) // 128, ntiles), 256,
                        [("i", ty), ("i", cols), ("i", rows), ("i", ab), ("p", mats), ("i", part), ("p", tiles),
                         ("p", ptok), ("p", pslot), ("i", nsel), ("i", in_pair), ("p", xq), ("p", xs), ("p", out),
                         ("i", ldo)])

    XW_W = int(os.environ.get("KINDI_QXG_XWW", "4"))      # k_xmm_wm waves a block (16 rows each; 4 measured best)

    def xmm_wm(self, dev, st, ty, cols, rows, ab, nu, mats, part, pstart, ptok, pslot, nsel, in_pair, xq, xs, out, ldo):
        """k_xmm_tc's rows on RDNA3 WMMA (AMD gfx11); the same arguments and bits"""
        if nu:
            self.launch(dev, st, "k_xmm_wm", ((rows + 16 * self.XW_W - 1) // (16 * self.XW_W), nu), 32 * self.XW_W,
                        [("i", ty), ("i", cols), ("i", rows), ("i", ab), ("p", mats), ("i", part), ("p", pstart),
                         ("p", ptok), ("p", pslot), ("i", nsel), ("i", in_pair), ("p", xq), ("p", xs), ("p", out),
                         ("i", ldo)])

    def xmm_mxf(self, dev, st, ty, cols, rows, ab, nu, mats, part, pstart, ptok, pslot, nsel, in_pair, xq, xs, out,
                ldo):
        """k_xmm_tc's rows on float FMA (exact integer sums; any card, for sm_5x / sm_6x)"""
        if nu:
            # the formats whose exact fp32 run is the whole block (qx_gpu.cu mxf_fl): the kernel without I
            k = "k_xmm_mxf1" if ty in MXF_WHOLE else "k_xmm_mxf"
            self.launch(dev, st, k, ((rows + MXF_R - 1) // MXF_R, nu), 256,
                        [("i", ty), ("i", cols), ("i", rows), ("i", ab), ("p", mats), ("i", part), ("p", pstart),
                         ("p", ptok), ("p", pslot), ("i", nsel), ("i", in_pair), ("p", xq), ("p", xs), ("p", out),
                         ("i", ldo)])

    # the tiled expert GEMM (k_xtile_*, sm_80+; the same bits as k_xmm_tc): KINDI_QXG_XTILE=1 (default) or 0 (k_xmm_tc)
    XTILE = os.environ.get("KINDI_QXG_XTILE", "1") != "0"
    XT_KERNEL = {22: "k_xtile_iq2s", 18: "k_xtile_iq3xxs", 21: "k_xtile_iq3s", 23: "k_xtile_iq4xs", 20: "k_xtile_iq4nl",
                 42: "k_xtile_q20", 12: "k_xtile_q4k", 14: "k_xtile_q6k",
                 13: "k_xtile_q5k"}
    XT_PER = {22: 256, 18: 256, 21: 256, 23: 256, 20: 32, 42: 64, 12: 256, 14: 256, 13: 256}
    XT_BYTES = {22: 82, 18: 98, 21: 110, 23: 136, 20: 18, 42: 18, 12: 144, 14: 210, 13: 176}
    XT_BM, XT_BN = 128, 64

    def xtile_ok(self, ty, cols, rows, ntiles=0):
        """k_xtile_* takes this matrix (the caller has checked sm_80+)"""
        return (self.XTILE and ty in self.XT_KERNEL and rows % self.XT_BM == 0 and cols % 64 == 0
                and cols % self.XT_PER[ty] == 0 and ntiles <= 65535)

    def xmm_tile(self, dev, st, ty, cols, rows, ab, mats, part, ubase, tiles, ntiles, ptok, pslot, nsel, in_pair, xq,
                 xs, out, ldo, *, fine_scale=False, wide_pairs=False, strip_weights=False):
        """Routed tile descriptors (expert + ubase, first pair, end pair, 0) in the selected tile width."""
        if ntiles:
            if wide_pairs:
                kernel = "k_xtile_q4k_d_a64" if fine_scale else self.XT_KERNEL_D[ty]
                block_rows = self.XT_BM_D
            else:
                kernel = ("k_xtile_q4k_a64_strip" if strip_weights else
                          "k_xtile_q4k_a%d" % ab if fine_scale else self.XT_KERNEL[ty])
                block_rows = self.XT_BM
            self.launch(dev, st, kernel, (rows // block_rows, ntiles), 256,
                        [("i", cols), ("i", ab), ("p", mats), ("i", part), ("i", ubase), ("p", tiles), ("p", ptok),
                         ("p", pslot), ("i", nsel), ("i", in_pair), ("p", xq), ("p", xs), ("p", out), ("i", ldo)])

    def pack_q4k_strips(self, dev, st, mats, weights, packed, experts, part, cols, rows):
        vectors = (cols // 256) * rows * 9
        self.launch(dev, st, "k_xpack_q4k_strips", ((vectors + 127) // 128, experts), 128,
                    [("p", mats), ("p", weights), ("p", packed), ("i", part), ("i", cols), ("i", rows)])

    # the dense prompt GEMM's 64 x 128 tiles (k_xtile_*_d: each weight slice decoded once per 128 tokens)
    XT_KERNEL_D = {12: "k_xtile_q4k_d", 14: "k_xtile_q6k_d", 13: "k_xtile_q5k_d"}
    XT_BM_D, XT_BN_D = 64, 128

    def xmm_tile_d(self, dev, st, ty, cols, rows, ab, mats, part, tiles, ntiles, ptok, xq, xs, out, ldo):
        """the dense rows (in_pair 0, pair n = token ptok[n]) on the 64 x 128 tiles; tiles of at most XT_BN_D pairs"""
        if ntiles:
            self.launch(dev, st, self.XT_KERNEL_D[ty], (rows // self.XT_BM_D, ntiles), 256,
                        [("i", cols), ("i", ab), ("p", mats), ("i", part), ("i", 0), ("p", tiles), ("p", ptok),
                         ("p", ptok), ("i", 1), ("i", 0), ("p", xq), ("p", xs), ("p", out), ("i", ldo)])

    def qsa_fa(self, dev, st, q, k16, v16, mbits, out, T, S, nkv, words, scale):
        """the prompt's masked attention on tensor cores (k_qsa_fa, sm_80+): q, out [T, 8 nkv, 256] fp32; k16, v16
        [S, nkv, 256] fp16; mbits [T, words] int32, bit j of word w = key 32 w + j visible"""
        self.launch(dev, st, "k_qsa_fa", ((T + 7) // 8, nkv), 128,
                    [("p", q), ("p", k16), ("p", v16), ("p", mbits), ("p", out), ("i", T), ("i", S), ("i", nkv),
                     ("i", words), ("f", scale)])

    def mask_bits(self, dev, st, m, T, S, words, out):
        """a [T, S] bool / uint8 mask as bits [T, words] int32 (k_mask_bits)"""
        n = T * words
        self.launch(dev, st, "k_mask_bits", ((n + 255) // 256,), 256,
                    [("p", m), ("i", T), ("i", S), ("i", words), ("p", out)])

    def silu_mul(self, dev, st, g, v, h, n):
        self.launch(dev, st, "k_silu_mul", ((n + 255) // 256,), 256, [("p", g), ("p", v), ("p", h), ("l", n)])

    def quant256(self, dev, st, x, n, q, d):
        self.quant_w(dev, st, x, n, q, d, 256)

    def quant_w(self, dev, st, x, n, q, d, block):
        nb = n // block
        self.launch(dev, st, "k_quant_w", ((nb + 7) // 8,), 256, [("p", x), ("l", nb), ("p", q), ("p", d), ("i", block)])

    def silu_quant_w(self, dev, st, gate, up, n, q, d, block):
        nb = n // block
        self.launch(dev, st, "k_silu_quant_w", ((nb + 7) // 8,), 256,
                    [("p", gate), ("p", up), ("l", nb), ("p", q), ("p", d), ("i", block)])

    _shapes_ok = set()

    def check_shape(self, K, F):
        """the expert kernels give each output row a group of 8 (k_gate_up, k_down, the slot kernels, k_fgu) or 16
        lanes (k_fdn) and return the groups past the last row before full-warp shuffles. A warp then has lanes that
        never reach the shuffle, which hangs on sm_70+ (tools/check_warp_masks.py). Every row count must fill whole
        warps: F (the expert width) a multiple of 4 and K (the hidden size; k_down_slots does K / 2 rows) of 8."""
        if (K, F) in self._shapes_ok:
            return
        if F % 4 or K % 8:
            raise ValueError("Kindi qx: expert shape K=%d, F=%d is not supported: the expert kernels need F a multiple "
                             "of 4 and K a multiple of 8 (a partial warp of rows would hang on sm_70+ cards)" % (K, F))
        self._shapes_ok.add((K, F))

    def gate_up(self, dev, st, ty, K, F, nu, mats, pstart, ptok, xq, xd, h):
        self.check_shape(K, F)
        if nu:
            self.launch(dev, st, "k_gate_up", ((F + 15) // 16, nu), 128,
                        [("i", ty), ("i", K), ("i", F), ("p", mats), ("p", pstart), ("p", ptok), ("p", xq), ("p", xd),
                         ("p", h)])

    def down(self, dev, st, ty, K, F, nsel, nu, mats, pstart, ptok, pslot, hq, hd, parts):
        self.check_shape(K, F)
        if nu:
            self.launch(dev, st, "k_down", ((K + 15) // 16, nu), 128,
                        [("i", ty), ("i", K), ("i", F), ("i", nsel), ("p", mats), ("p", pstart), ("p", ptok),
                         ("p", pslot), ("p", hq), ("p", hd), ("p", parts), ("i", self.DN)])

    def combine(self, dev, st, T, nsel, K, w, parts, out):
        n = T * K
        self.launch(dev, st, "k_combine", ((n + 255) // 256,), 256,
                    [("i", T), ("i", nsel), ("i", K), ("p", w), ("p", parts), ("p", out)])

    # KINDI_QXG_FSLOTS=1: the decode slots on k_fgu / k_fdn (a whole 32-value sub-block a thread; same integers and
    # float steps as k_gate_up_slots / k_down_slots, so the same bits); formats outside XG_PER keep the old kernels
    FSLOTS = os.environ.get("KINDI_QXG_FSLOTS", "1") == "1"
    # KINDI_QXG_FSDN256=1 (default): the DN 256 decode down rows of the grid formats on k_fdn256 (the same bits as k_down_slots)
    FSDN256 = os.environ.get("KINDI_QXG_FSDN256", "1") == "1"
    FD256_TYPES = (16, 17, 18, 21, 22)
    FS_GL = int(os.environ.get("KINDI_QXG_FSGL", "16"))      # k_fgu lanes per row: 8, 16 or 32

    def fslots(self, ty, n, maxblk, tys):
        return self.FSLOTS and ty in tys and n % XG_PER[ty] == 0 and n % 32 == 0 and n // XG_PER[ty] <= maxblk

    def gate_up_slots(self, dev, st, ty, K, F, nsel, idx, slotmap, hot, rowbytes, xq, xd, h, tok_nsel=None,
                      min_slot=0, end_slot=2**31 - 1):
        """nsel slots; slot s reads input row s // tok_nsel (default: one token, all slots on row 0)"""
        self.check_shape(K, F)
        if self.fslots(ty, K, 40, (16, 17, 18, 19, 21, 22, 23, 29)):
            nw = 256 // self.FS_GL
            kname = "k_fgu_iq1" if ty in (19, 29) else "k_fgu"
            self.launch(dev, st, kname, ((F + nw - 1) // nw, nsel), 256,
                        [("i", ty), ("i", K), ("i", F), ("p", idx), ("p", slotmap), ("p", hot), ("l", rowbytes),
                         ("p", xq), ("p", xd), ("p", h), ("i", tok_nsel or nsel), ("i", min_slot), ("i", end_slot)])
            return
        if not is_hip() and K % 256 == 0 and ((self.KS4 and ty == 12) or (self.KS56 and ty == 13)):
            # Q4_K (k_gus4) and Q5_K (k_gus5): a warp a row, 16-byte loads (k_gate_up_slots' bits)
            self.launch(dev, st, "k_gus4" if ty == 12 else "k_gus5", ((F + 7) // 8, nsel), 256,
                        [("i", K), ("i", F), ("p", idx), ("p", slotmap), ("p", hot), ("l", rowbytes), ("p", xq),
                         ("p", xd), ("p", h), ("i", tok_nsel or nsel), ("i", min_slot), ("i", end_slot)])
            return
        self.launch(dev, st, "k_gate_up_slots", ((F + 15) // 16, nsel), 128,
                    [("i", ty), ("i", K), ("i", F), ("p", idx), ("p", slotmap), ("p", hot), ("l", rowbytes),
                     ("p", xq), ("p", xd), ("p", h), ("i", tok_nsel or nsel), ("i", min_slot), ("i", end_slot)])

    def down_slots(self, dev, st, tyg, ty, K, F, nsel, idx, slotmap, hot, rowbytes, hq, hd, parts, min_slot=0, end_slot=2**31 - 1):
        self.check_shape(K, F)
        if (self.DN == 64 and K % 16 == 0 and self.fslots(ty, F, 24, (20, 42))
                and self.fslots(tyg, K, 40, (16, 17, 18, 19, 21, 22, 23, 29))):
            rbg = (K // XG_PER[tyg]) * XG_BYTES[tyg]
            self.launch(dev, st, "k_fdn", (K // 16, nsel), 256,
                        [("i", ty), ("i", K), ("i", F), ("p", idx), ("p", slotmap), ("p", hot), ("l", rowbytes),
                         ("l", 2 * F * rbg), ("p", hq), ("p", hd), ("p", parts), ("i", min_slot), ("i", end_slot)])
            return
        if (self.FSDN256 and self.DN == 256 and not is_hip() and ty in self.FD256_TYPES and tyg in XG_PER and K % 32 == 0
                and F % 256 == 0 and F <= 1024 and K % XG_PER[tyg] == 0):
            rbg = (K // XG_PER[tyg]) * XG_BYTES[tyg]
            self.launch(dev, st, "k_fdn256", ((K + 15) // 16, nsel), 256,
                        [("i", ty), ("i", K), ("i", F), ("p", idx), ("p", slotmap), ("p", hot), ("l", rowbytes),
                         ("l", 2 * F * rbg), ("p", hq), ("p", hd), ("p", parts), ("i", min_slot), ("i", end_slot)])
            return
        if not is_hip() and self.KS4 and ty == 12 and tyg == 12 and self.DN == 256 and K % 256 == 0 and F % 256 == 0:
            # Q4_K gate/up and down, 256-value down inputs: 8 lanes a row, 16-byte loads (k_dns4: k_down_slots' bits)
            self.launch(dev, st, "k_dns4", ((K + 31) // 32, nsel), 256,
                        [("i", K), ("i", F), ("p", idx), ("p", slotmap), ("p", hot), ("l", rowbytes),
                         ("l", 2 * F * (K // 256) * 144), ("p", hq), ("p", hd), ("p", parts), ("i", min_slot), ("i", end_slot)])
            return
        if (not is_hip() and self.KS56 and tyg in (12, 13) and ty in (13, 14)
                and self.DN == 256 and K % 256 == 0 and F % 256 == 0):
            # mixed K-quant experts (unsloth's Qwen4 UD files: Q4_K / Q5_K gate and up, Q5_K / Q6_K down), 256-value
            # down inputs: k_dns5 (8 lanes a row, as k_dns4) and k_dns6 (k_down_slots' Q6_K row pair, one format):
            # k_down_slots' bits
            offset = 2 * F * (K // 256) * (144 if tyg == 12 else 176)
            name, threads = ("k_dns5", 256) if ty == 13 else ("k_dns6", 128)
            self.launch(dev, st, name, (K // 32, nsel), threads,
                        [("i", K), ("i", F), ("p", idx), ("p", slotmap), ("p", hot), ("l", rowbytes),
                         ("l", offset), ("p", hq), ("p", hd), ("p", parts), ("i", min_slot), ("i", end_slot)])
            return
        self.launch(dev, st, "k_down_slots", ((K // 2 + 15) // 16, nsel), 128,
                    [("i", tyg), ("i", ty), ("i", K), ("i", F), ("p", idx), ("p", slotmap), ("p", hot),
                     ("l", rowbytes), ("p", hq), ("p", hd), ("p", parts), ("i", self.DN), ("i", min_slot), ("i", end_slot)])

    def combine_sel(self, dev, st, nsel, K, w, idx, slotmap, hotp, coldp, out):
        self.launch(dev, st, "k_combine_sel", ((K + 255) // 256,), 256,
                    [("i", nsel), ("i", K), ("p", w), ("p", idx), ("p", slotmap), ("p", hotp), ("p", coldp),
                     ("p", out)])

    # ------------------------------------------------------------ fused one-token steps
    def rms_g(self, dev, st, h, w, out, G, n, eps):
        self.launch(dev, st, "k_rms_g", (G,), 256, [("p", h), ("p", w), ("p", out), ("i", n), ("f", eps)])

    def silu_s(self, dev, st, x, n, s):
        self.launch(dev, st, "k_silu_s", ((n + 255) // 256,), 256, [("p", x), ("i", n), ("f", s)])

    def mix_out(self, dev, st, u, hn, inj, x, wr, G, n, hc):
        self.launch(dev, st, "k_mix_out", ((n + 255) // 256,), 256,
                    [("p", u), ("p", hn), ("p", inj), ("p", x), ("p", wr), ("i", G), ("i", n), ("f", hc)])

    def write(self, dev, st, hin, y, y2, sdot, wr, out, G, n):
        self.launch(dev, st, "k_write", ((G * n + 255) // 256,), 256,
                    [("p", hin), ("p", y), ("p", y2), ("p", sdot), ("p", wr), ("p", out), ("i", G), ("i", n)])

    def write_rms(self, dev, st, hin, y, y2, sdot, wr, out, G, n, nw, hn, eps, comb=None):
        """k_write (comb: (nsel, w, idx, slotmap, hotp, coldp), k_combine_sel's arguments, makes y) and k_rms_g of
        the written streams with norm weights nw into hn, in one launch; the same bits"""
        nsel, w, idx, slotmap, hotp, coldp = comb if comb is not None else (0, 0, 0, 0, 0, 0)
        assert n <= 4096 and nsel <= 16
        self.launch(dev, st, "k_write_rms", (G,), 1024,
                    [("i", nsel), ("p", w), ("p", idx), ("p", slotmap), ("p", hotp), ("p", coldp), ("p", y),
                     ("p", hin), ("p", y2), ("p", sdot), ("p", wr), ("p", out), ("p", nw), ("p", hn), ("i", n),
                     ("f", eps)])

    def dot(self, dev, st, x, v, n, out):
        self.launch(dev, st, "k_dot", (1,), 256, [("p", x), ("p", v), ("i", n), ("p", out)])

    def swiglu(self, dev, st, g, u, out, n):
        self.launch(dev, st, "k_swiglu", ((n + 255) // 256,), 256, [("p", g), ("p", u), ("p", out), ("i", n)])

    def router(self, dev, st, logit, n, k, idx, top):
        self.launch(dev, st, "k_router", (1,), (n + 31) // 32 * 32,
                    [("p", logit), ("i", n), ("i", k), ("p", idx), ("p", top)])

    # ------------------------------------------------------------ the window's T-token steps (k_*T)
    def launch3(self, dev, st, name, grid, block, args):
        self.launch(dev, st, name, grid, block, args)

    def rms_gT(self, dev, st, h, w, out, G, n, eps, T, out16=0):
        """out16 (optional): the same rows as fp16 too (k_rms_gT16)"""
        if out16:
            self.launch(dev, st, "k_rms_gT16", (G, 1, T), 256, [("p", h), ("p", w), ("p", out), ("p", out16),
                                                               ("i", n), ("f", eps), ("l", G * n)])
            return
        self.launch(dev, st, "k_rms_gT", (G, 1, T), 256, [("p", h), ("p", w), ("p", out), ("i", n), ("f", eps),
                                                         ("l", G * n)])

    def mix_outT(self, dev, st, u, hn, inj, x, wr, G, n, hc, T, ldu, ldhn, ldinj, ldx, ldwr):
        self.launch(dev, st, "k_mix_outT", ((n + 255) // 256, 1, T), 256,
                    [("p", u), ("p", hn), ("p", inj), ("p", x), ("p", wr), ("i", G), ("i", n), ("f", hc),
                     ("l", ldu), ("l", ldhn), ("l", ldinj), ("l", ldx), ("l", ldwr)])

    def writeT(self, dev, st, hin, y, y2, sdot, wr, out, G, n, T, ldh, ldy, ldwr):
        self.launch(dev, st, "k_writeT", ((G * n + 255) // 256, 1, T), 256,
                    [("p", hin), ("p", y), ("p", y2), ("p", sdot), ("p", wr), ("p", out), ("i", G), ("i", n),
                     ("l", ldh), ("l", ldy), ("l", ldwr)])

    def dotT(self, dev, st, x, v, n, out, T, ldx):
        self.launch(dev, st, "k_dotT", (1, 1, T), 256, [("p", x), ("p", v), ("i", n), ("p", out), ("l", ldx)])

    def routerT(self, dev, st, logit, n, k, idx, top, T):
        self.launch(dev, st, "k_routerT", (1, 1, T), (n + 31) // 32 * 32,
                    [("p", logit), ("i", n), ("i", k), ("p", idx), ("p", top)])

    def combine_selT(self, dev, st, nsel, K, w, idx, slotmap, hotp, coldp, out, T):
        self.launch(dev, st, "k_combine_selT", ((K + 255) // 256, 1, T), 256,
                    [("i", nsel), ("i", K), ("p", w), ("p", idx), ("p", slotmap), ("p", hotp), ("p", coldp),
                     ("p", out)])

    def conv1T(self, dev, st, x, state, w, y, C, kw, T, ldx, hist):
        self.launch(dev, st, "k_conv1T", ((C + 255) // 256,), 256,
                    [("p", x), ("p", state), ("p", w), ("p", y), ("i", C), ("i", kw), ("i", T), ("l", ldx),
                     ("p", hist)])

    def gdn1T(self, dev, st, nk, nv, conv, b, a, ssm_a, dtb, S, out, T, ldconv, ldba, ldout, Shist, *, compact=False):
        self.launch(dev, st, "k_gdn1T_compact" if compact else "k_gdn1T", (nv, 4), 128,
                    [("i", nk), ("p", conv), ("p", b), ("p", a), ("p", ssm_a), ("p", dtb), ("p", S), ("p", out),
                     ("i", T), ("l", ldconv), ("l", ldba), ("l", ldout), ("p", Shist)])

    def gnormT(self, dev, st, x, z, w, o, nh, eps, T, ldx, ldz, silu=False):
        self.launch(dev, st, "k_gnormT_silu" if silu else "k_gnormT", (nh, 1, T), 128,
                    [("p", x), ("p", z), ("p", w), ("p", o), ("f", eps), ("l", ldx), ("l", ldz)])

    def conv1(self, dev, st, x, state, w, y, C, kw):
        self.launch(dev, st, "k_conv1", ((C + 255) // 256,), 256,
                    [("p", x), ("p", state), ("p", w), ("p", y), ("i", C), ("i", kw)])

    def gdn1(self, dev, st, nk, nv, conv, b, a, ssm_a, dtb, S, out):
        self.launch(dev, st, "k_gdn1", (nv, 4), 128, [("i", nk), ("p", conv), ("p", b), ("p", a), ("p", ssm_a),
                                                      ("p", dtb), ("p", S), ("p", out)])

    def gnorm(self, dev, st, x, z, w, o, nh, eps, silu=False):
        self.launch(dev, st, "k_gnorm_silu" if silu else "k_gnorm", (nh,), 128, [("p", x), ("p", z), ("p", w), ("p", o), ("f", eps)])

    @staticmethod
    def dense8_plan(rows, cols):
        """(split, rows per block) of k_dense8 for a matrix: few rows with long rows get several warps per row"""
        steps = (cols // 32 + 7) // 8
        split = 8 if rows < 4096 and steps >= 64 else 4 if rows < 4096 and steps >= 16 else 1
        return split, 8 // split

    # KINDI_QXG_D8T2=1 (default): the T-token dense products with two rows a warp (k_dense8T2 / k_dense8mT2): the
    # same bits, the inputs loaded once for both rows
    D8T2 = os.environ.get("KINDI_QXG_D8T2", "1") == "1"
    D8RW = int(os.environ.get("KINDI_QXG_D8RW", "2"))       # rows a warp (2 or 4)
    T2FIX = os.environ.get("KINDI_QXG_T2FIX", "1") == "1"   # a kernel per window size (1-3), own register budget
    # k_dense8T / k_dense8mT hold at most DT_MAX = 5 tokens (acc[5], part_[5][8]); windows of 6-8 tokens (suffix
    # drafting, KINDI_FN_DRAFT_K 5-7) always take the T2 kernels, which are instantiated for every T up to 8 (1.3:
    # before, 6-8 went to k_dense8T and read past its arrays: wrong rows for tokens 5-7)
    DT_MAX = 5

    @classmethod
    def t2(cls, T):
        """the T-token dense products on the two-rows-a-warp kernels (k_dense8T2 / k_dense8mT2)?"""
        return (cls.D8T2 and T <= 8) or T > cls.DT_MAX

    # KINDI_QXG_IDENSE=1: the decode's dense products (one token, every window size, the head) take their inputs as
    # 8-bit integers per 32 values (k_qx8) against the K-quant / IQ4_XS weights with dp4a; every path does the same
    # integer and float steps, so a row has the same bits in single steps and windows (default; B79 3060: +2%
    # writing, gate 174/174). 0: the float products
    # AMD default 0: the float products write A3B faster on the 780M (14.5 -> 16.2 tok/s)
    IDENSE = (os.environ.get("KINDI_QXG_IDENSE") or ("0" if is_hip() else "1")) == "1"

    def qx8(self, dev, st, X, T, cols):
        """(the buffer, its address): X [T, cols] as int8 [T, cols] then the scales float [T, cols / 32]; (None, 0)
        without IDENSE. The buffer is a PyTorch allocation on the current stream (st): keep it until the launch"""
        if not self.IDENSE:
            return None, 0
        import torch
        n32 = T * cols // 32
        buf = torch.empty(T * cols + 4 * n32, dtype=torch.uint8, device=torch.device("cuda", dev))
        self.launch(dev, st, "k_qx8", ((n32 + 7) // 8,), 256,
                    [("p", X), ("i", n32), ("p", buf.data_ptr()), ("p", buf.data_ptr() + T * cols)])
        return buf, buf.data_ptr()

    def dense8T(self, dev, st, ty, W, rows, cols, rb, X, T, Y):
        """T <= 8 tokens through one matrix, each row with the bits of a one-token k_dense8 launch"""
        split, rpb = self.dense8_plan(rows, cols)
        if self.t2(T):
            keep, xq = self.qx8(dev, st, X, T, cols)
            self.launch(dev, st, ("k_dense8T2_%d" % T) if (self.T2FIX and T <= 3) else "k_dense8T2", ((rows + self.D8RW * rpb - 1) // (self.D8RW * rpb),), 256,
                        [("i", ty), ("p", W), ("i", rows), ("i", cols), ("l", rb), ("p", X), ("p", Y), ("i", split),
                         ("i", T), ("p", xq)])
            return
        self.launch(dev, st, "k_dense8T", ((rows + rpb - 1) // rpb,), 256,
                    [("i", ty), ("p", W), ("i", rows), ("i", cols), ("l", rb), ("p", X), ("p", Y), ("i", split),
                     ("i", T)])

    def dense8mT(self, dev, st, desc, nm, nblocks, X, T, cols=0):
        """desc made with rpb2() rows per block when D8T2 (the caller plans with Kernels.rpbT); cols: the input's
        (every matrix's) columns, needed with IDENSE"""
        name = "k_dense8mT2" if self.t2(T) else "k_dense8mT"
        if name == "k_dense8mT2" and self.T2FIX and T <= 3:
            name = "k_dense8mT2_%d" % T
        args = [("p", desc), ("i", nm), ("p", X), ("i", T)]
        keep = None
        if name != "k_dense8mT":
            if self.IDENSE and not cols:
                raise ValueError("dense8mT: IDENSE needs the input's columns")
            keep, xq = self.qx8(dev, st, X, T, cols)
            args.append(("p", xq))
        self.launch(dev, st, name, (nblocks,), 256, args)

    @classmethod
    def planT(cls, rows, cols, T):
        """(split, rows per block) of the T-token kernels"""
        split, rpb = cls.dense8_plan(rows, cols)
        return split, (cls.D8RW * rpb if cls.t2(T) else rpb)

    # KINDI_QXG_DV8 (q4perf): one token through the Q8_0, BF16 and F32 matrices on k_dv8 / k_dv8m (whole blocks a
    # lane, two in flight; k_dense8 reads a Q8_0 block as four 8-byte pieces at 2-byte aligned addresses). Their sums
    # in another order, so other bits than k_dense8's: auto (default) = on for a model that asks for it (dv8_model:
    # Qwen4-35B-A3B) when no drafting window must repeat a single step's bits (no MTP head); 1: on; 0: off
    DV8 = os.environ.get("KINDI_QXG_DV8", "auto")
    dv8_model = False
    dv8i = False               # set by the model (fast mode, KINDI_QXG_DV8I=1): one-token Q8R products on k_dv8i
    # KINDI_QXG_KS4=1 (default, q4perf): the one-token Q4_K expert slots on k_gus4 / k_dns4 (the same bits as
    # k_gate_up_slots / k_down_slots: exact integer sums per superblock, the float steps in the same order); 0: off
    KS4 = os.environ.get("KINDI_QXG_KS4", "1") == "1"
    # KINDI_QXG_KS56=1 (default): the one-token Q5_K gate/up (k_gus5) and Q5_K / Q6_K down (k_dns5 / k_dns6) expert
    # slots, for mixed K-quant experts (Qwen4 UD files); the same bits as k_gate_up_slots / k_down_slots; 0: off
    KS56 = os.environ.get("KINDI_QXG_KS56", "1") == "1"
    # KINDI_QXG_FACT (q4perf, 1.0): Q4_K experts on float activations (k_xsplit, k_gus4f / k_dns4f, k_xf_q4k): set by
    # the model (Qwen4-35B-A3B: on unless KINDI_QXG_FACT=0)
    FACT = False

    def xsplit(self, dev, st, x, rows, cols):
        """x [rows, cols] fp32 (cols a multiple of 32) -> (hi, lo fp16 [rows, cols], xs fp32 [rows, cols / 32])"""
        import torch
        d = torch.device("cuda", dev)
        hi = torch.empty((rows, cols), dtype=torch.float16, device=d)
        lo = torch.empty((rows, cols), dtype=torch.float16, device=d)
        xs = torch.empty((rows, cols // 32), dtype=torch.float32, device=d)
        n32 = rows * cols // 32
        self.launch(dev, st, "k_xsplit", ((n32 + 7) // 8,), 256,
                    [("p", x), ("l", n32), ("p", hi.data_ptr()), ("p", lo.data_ptr()), ("p", xs.data_ptr())])
        return hi, lo, xs

    def xsplit_into(self, dev, st, x, rows, cols, hi, lo, xs):
        """k_xsplit into given buffers (addresses)"""
        n32 = rows * cols // 32
        if n32:
            self.launch(dev, st, "k_xsplit", ((n32 + 7) // 8,), 256,
                        [("p", x), ("l", n32), ("p", hi), ("p", lo), ("p", xs)])

    # KINDI_QXG_FRES (default 0, 1.0): the prompt's float-activation rows from x as fp16 hi + lo (k_xsplit, k_xf_q4k;
    # AMD k_xf_wt*): decode vs prompt within 7e-5 on every decode_check row. 1: int8 + fp16 residual (k_xres,
    # k_xr_q4k / k_xr_wt*), about 5 % faster reads, up to 0.26 on one row
    FRES = os.environ.get("KINDI_QXG_FRES", "0") == "1"

    def xres(self, dev, st, x, rows, cols):
        """x [rows, cols] fp32 -> (q8 int8 [rows, cols], sx [rows, cols / 32], r fp16 [rows, cols], xs [rows, cols / 32])"""
        import torch
        d = torch.device("cuda", dev)
        q8 = torch.empty((rows, cols), dtype=torch.int8, device=d)
        r = torch.empty((rows, cols), dtype=torch.float16, device=d)
        sx = torch.empty((rows, cols // 32), dtype=torch.float32, device=d)
        xs = torch.empty((rows, cols // 32), dtype=torch.float32, device=d)
        n32 = rows * cols // 32
        if n32:
            self.launch(dev, st, "k_xres", ((n32 + 7) // 8,), 256,
                        [("p", x), ("l", n32), ("p", q8.data_ptr()), ("p", sx.data_ptr()), ("p", r.data_ptr()),
                         ("p", xs.data_ptr())])
        return q8, sx, r, xs

    # KINDI_QXG_XR8 (AMD; default on in the fast mode, off on the exact path): the prompt's float activations as two
    # int8 levels (k_xres8, k_xr8_wt: both products on int8 WMMA, no fp16 operands; residual about 2^-16 of a block's
    # largest value against k_xr_wt's 2^-19). 780M Qwen4 read 512 301 -> 340, 4K 373 -> 384 tok/s
    # the precise prompt experts' tile choice (qwen4exp_gpu._experts_dev; KINDI_QXG_XF_N32 overrides)
    XF_N32 = "compact-auto"
    FR8 = os.environ.get("KINDI_QXG_XR8", "1" if os.environ.get("KINDI_FAST", "1") == "1" else "0") == "1" and is_hip()

    # KINDI_QXG_XR24=1 (AMD, precise candidate): three int8 levels (k_xres24, k_xr24_wt*: about 2^-24 of a block's
    # largest value, all products on iu8 WMMA)
    FR24 = os.environ.get("KINDI_QXG_XR24", "0") == "1" and is_hip()

    def fpack_alloc(self, dev, rows, cols):
        """buffers for float activations of rows x cols (FRES: int8 + scale + fp16 residual + sums; else hi + lo + sums;
        FR8: int8 + scale + int8 residual + its scale + sums)"""
        import torch
        d = torch.device("cuda", dev)
        if self.FR24:
            i8 = lambda: torch.empty((rows, cols), dtype=torch.int8, device=d)                  # noqa: E731
            f32 = lambda: torch.empty((rows, cols // 32), dtype=torch.float32, device=d)       # noqa: E731
            return (i8(), f32(), i8(), f32(), i8(), f32(), f32())
        if self.FR8:
            return (torch.empty((rows, cols), dtype=torch.int8, device=d),
                    torch.empty((rows, cols // 32), dtype=torch.float32, device=d),
                    torch.empty((rows, cols), dtype=torch.int8, device=d),
                    torch.empty((rows, cols // 32), dtype=torch.float32, device=d),
                    torch.empty((rows, cols // 32), dtype=torch.float32, device=d))
        if self.FRES:
            return (torch.empty((rows, cols), dtype=torch.int8, device=d),
                    torch.empty((rows, cols // 32), dtype=torch.float32, device=d),
                    torch.empty((rows, cols), dtype=torch.float16, device=d),
                    torch.empty((rows, cols // 32), dtype=torch.float32, device=d))
        return (torch.empty((rows, cols), dtype=torch.float16, device=d),
                torch.empty((rows, cols), dtype=torch.float16, device=d),
                torch.empty((rows, cols // 32), dtype=torch.float32, device=d))

    def fpack_into(self, dev, st, x, rows, cols, bufs, row0=0):
        """x (address) [rows, cols] fp32 into bufs from row row0 (k_xres or k_xsplit)"""
        n32 = rows * cols // 32
        if not n32:
            return
        if self.FR24:
            n = cols // 32
            q8, sx, r8, sr, t8, sv, xs = bufs
            self.launch(dev, st, "k_xres24", ((n32 + 7) // 8,), 256,
                        [("p", x), ("l", n32), ("p", q8.data_ptr() + row0 * cols), ("p", sx.data_ptr() + 4 * row0 * n),
                         ("p", r8.data_ptr() + row0 * cols), ("p", sr.data_ptr() + 4 * row0 * n),
                         ("p", t8.data_ptr() + row0 * cols), ("p", sv.data_ptr() + 4 * row0 * n),
                         ("p", xs.data_ptr() + 4 * row0 * n)])
            return
        if self.FR8:
            q8, sx, r8, sr, xs = bufs
            n = cols // 32
            self.launch(dev, st, "k_xres8", ((n32 + 7) // 8,), 256,
                        [("p", x), ("l", n32), ("p", q8.data_ptr() + row0 * cols), ("p", sx.data_ptr() + 4 * row0 * n),
                         ("p", r8.data_ptr() + row0 * cols), ("p", sr.data_ptr() + 4 * row0 * n),
                         ("p", xs.data_ptr() + 4 * row0 * n)])
            return
        if self.FRES:
            q8, sx, r, xs = bufs
            self.launch(dev, st, "k_xres", ((n32 + 7) // 8,), 256,
                        [("p", x), ("l", n32), ("p", q8.data_ptr() + row0 * cols), ("p", sx.data_ptr() + 4 * row0 * (cols // 32)),
                         ("p", r.data_ptr() + 2 * row0 * cols), ("p", xs.data_ptr() + 4 * row0 * (cols // 32))])
        else:
            hi, lo, xs = bufs
            self.xsplit_into(dev, st, x, rows, cols, hi.data_ptr() + 2 * row0 * cols, lo.data_ptr() + 2 * row0 * cols,
                             xs.data_ptr() + 4 * row0 * (cols // 32))

    def fpack(self, dev, st, x, rows, cols):
        bufs = self.fpack_alloc(dev, rows, cols)
        self.fpack_into(dev, st, x, rows, cols, bufs)
        return bufs

    def ftile(self, dev, st, cols, rows, mats, part, tiles, ntiles, ptok, pslot, nsel, in_pair, bufs, out, ldo, bn=64,
              *, strip_weights=False, short_tiles=None):
        """the Q4_K expert rows on float activations from an fpack (k_xr_q4k or k_xf_q4k; AMD k_xr_wt*). bn: the tile
        list's pairs per tile (64, 32 or 16)"""
        if self.FR24:
            q8, sx, r8, sr, t8, sv, xs = bufs
            name = {64: "k_xr24_wt", 32: "k_xr24_wt32", 16: "k_xr24_wt16"}[bn]
            if str(bn) in os.environ.get("KINDI_QXG_XR8SB", "16").split(","):
                name += "s"
            if ntiles:
                self.launch(dev, st, name, (rows // 128, ntiles), 256,
                            [("i", cols), ("p", mats), ("i", part), ("p", tiles), ("p", ptok), ("p", pslot),
                             ("i", nsel), ("i", in_pair), ("p", q8.data_ptr()), ("p", sx.data_ptr()),
                             ("p", r8.data_ptr()), ("p", sr.data_ptr()), ("p", t8.data_ptr()), ("p", sv.data_ptr()),
                             ("p", xs.data_ptr()), ("p", out), ("i", ldo)])
            return
        if self.FR8:
            q8, sx, r8, sr, xs = bufs
            name, rb_ = {64: "k_xr8_wt", 32: "k_xr8_wt32", 16: "k_xr8_wt16"}[bn], 128
            # one shared buffer for 16-pair tiles (KINDI_QXG_XR8SB, default 16; "16,32" / "" to choose): half the
            # shared memory, so more blocks a CU (780M T=512: 13.9 -> 12.9 ms a layer; 32 pairs: no gain)
            if str(bn) in os.environ.get("KINDI_QXG_XR8SB", "16").split(","):
                name += "s"
            if ntiles:
                self.launch(dev, st, name, (rows // rb_, ntiles), 256,
                            [("i", cols), ("p", mats), ("i", part), ("p", tiles), ("p", ptok), ("p", pslot),
                             ("i", nsel), ("i", in_pair), ("p", q8.data_ptr()), ("p", sx.data_ptr()),
                             ("p", r8.data_ptr()), ("p", sr.data_ptr()), ("p", xs.data_ptr()), ("p", out), ("i", ldo)])
            return
        if self.FRES:
            q8, sx, r, xs = bufs
            self.xr_tile(dev, st, cols, rows, mats, part, tiles, ntiles, ptok, pslot, nsel, in_pair, q8.data_ptr(),
                         sx.data_ptr(), r.data_ptr(), xs.data_ptr(), out, ldo, bn)
        else:
            hi, lo, xs = bufs
            self.xf_tile(dev, st, cols, rows, mats, part, tiles, ntiles, ptok, pslot, nsel, in_pair, hi.data_ptr(),
                         lo.data_ptr(), xs.data_ptr(), out, ldo, bn, strip_weights=strip_weights, short_tiles=short_tiles)

    def hg_wt(self, dev, st, x, w16, y, T, N, K, ldy):
        """y [T, N] fp32 = x [T, K] fp32 (rounded to fp16) . w16 [N, K]^T on WMMA (AMD gfx11 / gfx12; K a multiple
        of 32)"""
        # 128 tokens a block for long prompts (KINDI_QXG_HG4 tokens and more; fewer fragment loads a product)
        bt = 128 if T >= self.HG4 else 64
        self.launch(dev, st, "k_hg_wt4" if bt == 128 else "k_hg_wt", ((N + 127) // 128, (T + bt - 1) // bt), 256,
                    [("p", x), ("p", w16), ("p", y), ("i", T), ("i", N), ("i", K), ("i", ldy)])

    def hgx_wt(self, dev, st, x, w, y, T, N, K, ldy, q8=False):
        """precise y [T, N] = x [T, K] (fp32, as hi + lo fp16) . W^T on WMMA: W fp16 [N, K] (k_hgx_wt) or Q8_0 blocks
        (q8: k_q8h_wt); K a multiple of 32"""
        name = "k_q8h_wt" if q8 else "k_hgx_wt"
        bt = 64
        if os.environ.get("KINDI_QXG_HGXSB", "1") == "1":
            name += "s"           # one shared buffer: more blocks a CU (780M Qwen4 shapes at 2K: 101 -> 78 ms)
            if not q8 and T >= int(os.environ.get("KINDI_QXG_HGX4", "256")):
                name, bt = name + "4", 128                # 128 tokens a block (fp16 W: 780M 125 -> 108 ms; Q8: no gain)
        self.launch(dev, st, name, ((N + 127) // 128, (T + bt - 1) // bt), 256,
                    [("p", x), ("p", w), ("p", y), ("i", T), ("i", N), ("i", K), ("i", ldy)])

    def q8i3_wt(self, dev, st, W, rows, cols, x3, T, Y, ldy):
        """precise Y [T, rows] = X . W^T, W Q8_0, X as k_xres24's three int8 levels x3 = (q1, d1, q2, d2, q3, d3, xs)"""
        q1, d1, q2, d2, q3, d3 = x3[:6]
        self.launch(dev, st, "k_q8i3_wt4", ((rows + 127) // 128, (T + 63) // 64), 256,
                    [("p", W), ("i", rows), ("i", cols), ("p", q1.data_ptr()), ("p", d1.data_ptr()),
                     ("p", q2.data_ptr()), ("p", d2.data_ptr()), ("p", q3.data_ptr()), ("p", d3.data_ptr()),
                     ("i", T), ("p", Y), ("i", ldy)])

    def xres24(self, dev, st, x, rows, cols):
        """x [rows, cols] fp32 -> three int8 levels per 32 values (k_xres24): (q1, d1, q2, d2, q3, d3, xs)"""
        import torch
        d = torch.device("cuda", dev)
        i8 = lambda: torch.empty((rows, cols), dtype=torch.int8, device=d)                  # noqa: E731
        f32 = lambda: torch.empty((rows, cols // 32), dtype=torch.float32, device=d)       # noqa: E731
        b = (i8(), f32(), i8(), f32(), i8(), f32(), f32())
        n32 = rows * cols // 32
        if n32:
            self.launch(dev, st, "k_xres24", ((n32 + 7) // 8,), 256,
                        [("p", x), ("l", n32)] + [("p", t.data_ptr()) for t in b])
        return b

    def hgxx_wt(self, dev, st, x, ldx, w, ldw, y, ldy, M, N, K):
        """precise y [M, N] = x [M, K] . w [N, K]^T, both fp32 (hi + lo, three fp16 WMMA products); K % 32 == 0"""
        self.launch(dev, st, "k_hgxx_wt", ((N + 127) // 128, (M + 63) // 64), 256,
                    [("p", x), ("l", ldx), ("p", w), ("l", ldw), ("p", y), ("l", ldy), ("i", M), ("i", N), ("i", K)])

    HG4 = int(os.environ.get("KINDI_QXG_HG4", "1024"))
    Q8W4 = int(os.environ.get("KINDI_QXG_Q8W4", "256"))
    XR_NAMES = {64: "k_xr_wt", 32: "k_xr_wt32", 16: "k_xr_wt16"}

    def xr_tile(self, dev, st, cols, rows, mats, part, tiles, ntiles, ptok, pslot, nsel, in_pair, q8, sx, r, xs, out, ldo,
                bn=64):
        if bn != 64 and not is_hip():
            raise ValueError("k_xr_q4k takes 64-pair tiles only")
        if ntiles:
            self.launch(dev, st, self.XR_NAMES[bn] if is_hip() else "k_xr_q4k", (rows // 128, ntiles), 256,
                        [("i", cols), ("p", mats), ("i", part), ("p", tiles), ("p", ptok), ("p", pslot), ("i", nsel),
                         ("i", in_pair), ("p", q8), ("p", sx), ("p", r), ("p", xs), ("p", out), ("i", ldo)])

    # KINDI_QXG_FXL (AMD; default on gfx12, off on gfx11): float decode slots with inputs in shared memory
    # (k_gus4fl / k_dns4fl: fewer registers, more waves; the same bits). R9700 write 66.3 -> 67.8; 780M 17.9 -> 15.3-16.8
    FXL = os.environ.get("KINDI_QXG_FXL", "auto") == "1" and is_hip()

    def fxl_on(self, dev, width):
        v = os.environ.get("KINDI_QXG_FXL", "auto")
        if not is_hip() or width > 4096 or v == "0":
            return False
        return v == "1" or _gfx(dev).startswith("gfx12")

    def gate_up_slots_f(self, dev, st, K, F, nsel, idx, slotmap, hot, rowbytes, x, xs, h, tok_nsel=None, min_slot=0, end_slot=2**31 - 1):
        self.launch(dev, st, "k_gus4fl" if self.fxl_on(dev, K) else "k_gus4f", ((F + 15) // 16, nsel), 256,
                    [("i", K), ("i", F), ("p", idx), ("p", slotmap), ("p", hot), ("l", rowbytes), ("p", x), ("p", xs),
                     ("p", h), ("i", tok_nsel or nsel), ("i", min_slot), ("i", end_slot)])

    def down_slots_f(self, dev, st, K, F, nsel, idx, slotmap, hot, rowbytes, h, hs, parts, min_slot=0, end_slot=2**31 - 1):
        self.launch(dev, st, "k_dns4fl" if self.fxl_on(dev, F) else "k_dns4f", ((K + 127) // 128, nsel), 256,
                    [("i", K), ("i", F), ("p", idx), ("p", slotmap), ("p", hot), ("l", rowbytes),
                     ("l", 2 * F * (K // 256) * 144), ("p", h), ("p", hs), ("p", parts), ("i", min_slot), ("i", end_slot)])

    def xf_tile(self, dev, st, cols, rows, mats, part, tiles, ntiles, ptok, pslot, nsel, in_pair, xh, xl, xs, out, ldo,
                bn=64, *, strip_weights=False, short_tiles=None):
        """Q4_K expert rows on float activations, with 128 weight rows per tile."""
        hip = is_hip()
        if bn not in (16, 32, 64):
            raise ValueError("unsupported tile width for the Q4_K float product")
        if strip_weights and (hip or bn != 64):
            raise ValueError("Q4_K weight strips require the CUDA 64-pair float tile")
        if ntiles:
            single_buffer = os.environ.get("KINDI_QXG_XF_SINGLE_BUFFER", "0")
            threads = 256
            if hip:
                name = {64: "k_xf_wt", 32: "k_xf_wt32", 16: "k_xf_wt16"}[bn]
                if str(bn) in os.environ.get("KINDI_QXG_XFSB", "16,32").split(","):
                    name = {16: "k_xf_wt16s", 32: "k_xf_wt32s"}.get(bn, name)
            elif bn == 16 or (bn == 32 and os.environ.get("KINDI_QXG_XF_N32", self.XF_N32)
                                in ("compact", "compact-auto")):
                # KINDI_QXG_XF_STAGED (1.2, default 16): the 16-pair product (and with 32 or 16,32 the 32-pair one)
                # with the raw Q4_K bytes staged by cp.async, two 32-value sub-blocks a stage (k_xf_q4k_n16s2,
                # k_xf_q4k_n32s); the same bits as k_xf_q4k_reuse_header_n16 / _n32. Qwen4's routing, sustained:
                # 3080 at 190 W, 512 tokens gate / up / down 977 / 963 / 913 -> 746 / 754 / 697 us; 3090 at 350 W
                # 596 / 598 / 593 -> 596 / 601 / 557 us. 32 pairs (2K): 3080 1.10 / 1.10 / 1.00x, 3090 0.91 / 0.91 /
                # 0.86x, so off. 0: the old ones.
                # KINDI_QXG_XF_HI=1 (fast mode trial, off): the inputs' fp16 rounding alone, no lo term (the fast
                # dense GEMMs' rounding; rel 2.2e-4 against the precise product; 16 pairs: four sub-blocks a stage):
                # 3090 kernels 1.4-1.6x, read 512 / 2K / 8K +16 / +15 / +12%, fast gate 184 of 194 (187 without)
                name, threads = ("k_xf_q4k_reuse_header_n16" if bn == 16 else "k_xf_q4k_reuse_header_n32"), 128
                hi = os.environ.get("KINDI_QXG_XF_HI", "0") == "1" and os.environ.get("KINDI_FAST", "1") != "0"
                if (hi or str(bn) in os.environ.get("KINDI_QXG_XF_STAGED", "16").split(",")) and cols % 256 == 0:
                    name = {(16, False): "k_xf_q4k_n16s2", (16, True): "k_xf_q4k_n16s_hi",
                            (32, False): "k_xf_q4k_n32s", (32, True): "k_xf_q4k_n32s_hi"}[(bn, hi)]
            elif bn == 32:
                name = "k_xf_q4k_n32"
            elif strip_weights:
                name = "k_xf_q4k_strips"
            elif single_buffer == "1":
                name = "k_xf_q4k_sb"
            elif single_buffer == "header":
                name = "k_xf_q4k_reuse_header_sb"
            else:
                header = os.environ.get("KINDI_QXG_XF_REUSE_HEADER", "auto")
                reuse = os.environ.get("KINDI_QXG_XF_REUSE_CODES", "auto")
                auto_reuse = False
                if reuse == "auto" and header != "1":
                    import torch
                    # Select the measured profile. The RTX 3060 header variant regresses on the down projection.
                    auto_reuse = (torch.cuda.get_device_capability(dev) == (8, 6)
                                  and torch.cuda.get_device_name(dev).endswith("RTX 3090"))
                if header == "1" or (header == "gate-up" and part < 2) or (header == "auto" and auto_reuse):
                    name = "k_xf_q4k_reuse_header"
                else:
                    name = "k_xf_q4k_reuse_codes" if reuse == "1" or auto_reuse else "k_xf_q4k"
            args = [("i", cols), ("p", mats), ("i", part), ("p", tiles), ("p", ptok), ("p", pslot), ("i", nsel),
                    ("i", in_pair), ("p", xh), ("p", xl), ("p", xs), ("p", out), ("i", ldo)]
            grid = (rows // 128, ntiles)
            self.launch(dev, st, name, grid, threads, args)
            if short_tiles is not None:
                tail_ptr, tail_count = short_tiles
                args[3] = ("p", tail_ptr)
                self.launch(dev, st, "k_xf_q4k_reuse_header_n32", (rows // 128, tail_count), 128, args)

    def xf_split_short_tiles(self, dev, st, tiles, short_tiles, ntiles):
        self.launch(dev, st, "k_xf_split_short_tiles", ((ntiles + 127) // 128,), 128,
                    [("p", tiles), ("p", short_tiles), ("i", ntiles)])

    def xf_gate_up(self, dev, st, cols, rows, mats, tiles, ntiles, ptok, bufs, out, bn=32):
        """Compute SiLU(gate) * up with shared input fragments."""
        hi, lo, xs = bufs
        name = "k_xf_q4k_gu64" if bn == 64 else "k_xf_q4k_gu"
        self.launch(dev, st, name, (rows // 64, ntiles), 256,
                    [("i", cols), ("p", mats), ("p", tiles), ("p", ptok), ("p", hi.data_ptr()),
                     ("p", lo.data_ptr()), ("p", xs.data_ptr()), ("p", out), ("i", rows)])

    def xf_gate_up_pack(self, dev, st, cols, rows, mats, tiles, ntiles, ptok, bufs, packed):
        """Write a 64-pair gate/up tile directly in the down projection's activation format."""
        self.launch(dev, st, "k_xf_q4k_gu64_pack", (rows // 64, ntiles), 256,
                    [("i", cols), ("p", mats), ("p", tiles), ("p", ptok)]
                    + [("p", buf.data_ptr()) for buf in (*bufs, *packed)] + [("i", rows)])

    def xf_up_pack(self, dev, st, cols, rows, mats, tiles, ntiles, ptok, bufs, gate, packed):
        """Apply SiLU to the existing gate and pack the precise up product for down."""
        self.launch(dev, st, "k_xf_q4k_up_pack", (rows // 128, ntiles), 256,
                    [("i", cols), ("p", mats), ("p", tiles), ("p", ptok)]
                    + [("p", buf.data_ptr()) for buf in (*bufs, gate, *packed)] + [("i", rows)])

    def xf_half_layer(self, dev, st, experts, cols, rows, mats, part, tiles, ntiles, ptok, pslot, nsel,
                      packed, x, out, *, gate=None, activation_residual=None, reuse=None):
        """Run routed FP16 tiles with inline expansion or the caller's reusable weight buffer."""
        if packed is None:
            reuse = reuse or os.environ.get("KINDI_QXG_XF_HALF_REUSE_CODES", "0")
            name = {"1": "k_xf_q4k_h16_reuse_codes", "header": "k_xf_q4k_h16_reuse_header"}.get(
                reuse, "k_xf_q4k_h16_inline")
            args = [("i", cols), ("p", mats), ("i", part), ("p", tiles), ("p", ptok), ("p", pslot),
                    ("i", nsel), ("i", int(part == 2)), ("p", x), ("p", out), ("i", rows)]
            if gate is not None:
                name = "k_xf_q4k_h16_up_silu"
                args.append(("p", gate))
            elif activation_residual is not None:
                name = "k_xf_q4k_h16_activation_residual"
                args.append(("p", activation_residual))
            self.launch(dev, st, name, (rows // 128, ntiles), 256,
                        args)
            return
        self.launch(dev, st, "k_xdeq_q4k", (cols // 32, rows // 32, experts), 256,
                    [("p", mats), ("i", part), ("i", rows), ("i", cols), ("p", packed)])
        self.launch(dev, st, "k_xf_q4k_h16", (rows // 128, ntiles), 256,
                    [("i", cols), ("p", packed), ("p", tiles), ("p", ptok), ("p", pslot), ("i", nsel),
                     ("i", int(part == 2)), ("p", x), ("p", out), ("i", rows)])

    def dv8_on(self, ty):
        if is_hip() or ty not in (0, 8, 30, 108) or self.DV8 == "0":
            return False
        return self.DV8 == "1" or (self.dv8_model and not self.tc_drafting)

    @staticmethod
    def dv8_plan(ty, rows, cols):
        """(code, rows per block) of k_dv8: code = split + 16 * RW (the kernel's lanes-a-row rule, dv8_units). RW rows
        share each lane's inputs (3090, Qwen4-35B-A3B Q8_0: the 248,320-row head 1,115 -> 633 us with RW 4, the
        8,192-row matrices 44 -> 28 us and the 2,048 x 4,096 ones 25 -> 17 us with RW 2; the 8,192 x 256 mixer rows
        8.1 -> 6.2 and the 256 x 8,192 ones on split warps 9.2 -> 6.6 us with RW 2: decode 8.89 -> 8.26 ms a token).
        The RW of a Q8R matrix (the engine's dense copies) does not change its bits (K1200, 12-16: every Qwen4 shape
        the same output at RW 1, 2 and 4); a raw Q8_0 matrix's does (its unaligned 34-byte loads compile otherwise).
        Maxwell takes RW 4 everywhere (Model._maxwell_pass: M4000 1.3-1.4x on the products)"""
        env = os.environ.get
        units = cols // 32 if ty in (8, 108) else cols // 8 if ty == 30 else cols // 4
        lpr = min(32, units)
        rpw = 32 // lpr
        if rpw > 1:                                  # short rows: 32 / LPR rows a warp
            rw = int(env("KINDI_QXG_DV8RW_SHORT", "2")) if rows >= 2048 else 1
            split = 1
        else:
            rw = int(env("KINDI_QXG_DV8RW_BIG", "4")) if rows >= 16384 else \
                int(env("KINDI_QXG_DV8RW", "2")) if rows >= 4096 else \
                int(env("KINDI_QXG_DV8RW_MID", "2")) if rows >= 2048 else 1
            steps = units // 32
            split = 1 if rows >= 2048 else 8 if steps >= 8 else 4 if steps >= 4 else 2 if steps >= 2 else 1
            if split > 1:
                rw = int(env("KINDI_QXG_DV8RW_SPLIT", "2"))
        rw = rw if rw in (1, 2, 4) else 1
        return split + 16 * rw, (8 // split) * rpw * rw

    @staticmethod
    def dv8_shape_ok(ty, cols):
        units = cols // 32 if ty in (8, 108) else cols // 8 if ty == 30 else cols // 4
        return cols % 256 == 0 and (units >= 32 or 32 % units == 0)

    @staticmethod
    def dv8T_rwmax():
        rw = int(os.environ.get("KINDI_QXG_DV8T_RW", "0"))
        return rw if rw in (1, 2, 4) else 4

    @staticmethod
    def dv8T_plan(ty, rows, cols, T):
        """(code, rows per block) of k_dv8T / k_dv8mT: k_dv8's plan, with KINDI_QXG_DV8T_RW (1, 2 or 4) rows a warp
        when set (the rows a warp change no row's bits: each row keeps k_dv8's lanes, units and sums)"""
        code, rpb = Kernels.dv8_plan(ty, rows, cols)
        rw = int(os.environ.get("KINDI_QXG_DV8T_RW", "0"))
        if rw in (1, 2, 4):            # (the T kernels are built with XG_DV8T_RWMAX = this)
            split, old = code & 15, code >> 4
            code, rpb = split + 16 * rw, rpb // old * rw
        if (cols >= 1024 or ty != 108) and Kernels.dv8T_smem_ok(ty, rows, cols, T):
            rpb = 8 * (code >> 4)      # k_dv8Ts: each warp takes whole rows (all their split slices)
        return code, rpb

    @staticmethod
    def dv8T_smem_ok(ty, rows, cols, T, multi=False):
        """k_dv8Ts / k_dv8mTs for this matrix: Q8R rows of 256 or 512 values (dv8T_smem_short) or of at least 1,024
        values (32 lanes a row), BF16 and F32 rows (256+ values: 32 lanes a row), 2+ tokens. Split-warp rows (fewer than 2,048) only in a k_dv8mTs list (multi: the
        list carries their partials and counters, dv8T_smem_split; KINDI_QXG_DV8TSPLIT=0 keeps them on k_dv8mT).
        KINDI_QXG_DV8TS=0: k_dv8T for every matrix; the same bits"""
        if os.environ.get("KINDI_QXG_DV8TS", "1") == "0" or T < 2 or cols % 256 or ty not in (108, 30, 0):
            return False
        if ty == 108 and (os.environ.get("KINDI_QXG_DV8_ACC4", "0") == "1" or not (cols in (256, 512) or cols >= 1024)):
            return False                    # (dv8T_unit has k_dv8's single running sum; Q8R short rows: 8 or 16 units)
        split = Kernels.dv8_plan(ty, rows, cols)[0] & 15
        return split == 1 or (multi and os.environ.get("KINDI_QXG_DV8TSPLIT", "1") != "0")

    @staticmethod
    def dv8Ts_split(ty, rows, cols, T):
        """(split slices S, blocks, partial floats, counters) of a split-warp matrix in a k_dv8mTs list"""
        code, _ = Kernels.dv8T_plan(ty, rows, cols, T)
        S, rpb = code & 15, 8 * (code >> 4)
        groups = (rows + rpb - 1) // rpb
        return S, groups * S, S * T * rows, groups

    def dv8T(self, dev, st, ty, W, rows, cols, rb, X, T, Y):
        """T <= 8 tokens through one matrix on k_dv8T: each token's row has the bits of its own k_dv8 launch"""
        split, rpb = self.dv8T_plan(ty, rows, cols, T)
        if self.dv8T_smem_ok(ty, rows, cols, T):
            self.launch(dev, st, "k_dv8Ts", ((rows + rpb - 1) // rpb,), 256, [("i", ty), ("p", W), ("i", rows),
                        ("i", cols), ("l", rb), ("p", X), ("p", Y), ("i", split), ("i", T)])
            return
        self.launch(dev, st, "k_dv8T", ((rows + rpb - 1) // rpb,), 256,
                    [("i", ty), ("p", W), ("i", rows), ("i", cols), ("l", rb), ("p", X), ("p", Y), ("i", split),
                     ("i", T)])

    def dv8mT(self, dev, st, desc, nm, nblocks, X, T, smem=False):
        """k_dv8m for T <= 8 tokens (desc planned with dv8T_plan; outputs [T][rows]); smem: every matrix of the list
        dv8T_smem_ok (k_dv8mTs)"""
        self.launch(dev, st, "k_dv8mTs" if smem else "k_dv8mT", (nblocks,), 256,
                    [("p", desc), ("i", nm), ("p", X), ("i", T)])

    def dense8m(self, dev, st, desc, nm, nblocks, X, cols=0, dv8=False, dv8i=False):
        """dv8: every matrix of the list is Q8_0 / BF16 / F32, planned with dv8_plan (k_dv8m); dv8i: every one Q8R, on
        k_dv8im (the input quantized once, k_xq16; needs cols)"""
        if dv8 and dv8i:
            keep, xq, xs = self.xq16_buf(dev, st, X, cols)
            self.launch(dev, st, "k_dv8im", (nblocks,), 256, [("p", desc), ("i", nm), ("p", xq), ("p", xs)])
            return
        if dv8:
            self.launch(dev, st, "k_dv8m", (nblocks,), 256, [("p", desc), ("i", nm), ("p", X)])
            return
        if self.IDENSE and not cols:
            raise ValueError("dense8m: IDENSE needs the input's columns")
        keep, xq = self.qx8(dev, st, X, 1, cols)
        self.launch(dev, st, "k_dense8m", (nblocks,), 256, [("p", desc), ("i", nm), ("p", X), ("p", xq)])

    def dense8_1(self, dev, st, ty, W, rows, cols, rb, X, Y, split):
        """one token through one matrix with k_dense8 (split warps a row); Q8_0 / F32 on k_dv8 when dv8_on"""
        if self.dv8_on(ty) and self.dv8_shape_ok(ty, cols):
            if self.dv8i_ok((ty,)):
                keep, xq, xs = self.xq16_buf(dev, st, X, cols)
                self.dense8i_1(dev, st, W, rows, cols, rb, xq, xs, Y)
                return
            split, rpb = self.dv8_plan(ty, rows, cols)                # (split: the plan's code)
            self.launch(dev, st, "k_dv8", ((rows + rpb - 1) // rpb,), 256,
                        [("i", ty), ("p", W), ("i", rows), ("i", cols), ("l", rb), ("p", X), ("p", Y), ("i", split)])
            return
        keep, xq = self.qx8(dev, st, X, 1, cols)
        rpb = 8 // split
        self.launch(dev, st, "k_dense8", ((rows + rpb - 1) // rpb,), 256,
                    [("i", ty), ("p", W), ("i", rows), ("i", cols), ("l", rb), ("p", X), ("p", Y), ("i", split),
                     ("p", xq)])

    def dv8i_ok(self, tys):
        """the one-token products of these matrix types on k_dv8i (every one Q8R, fast mode, CUDA)"""
        return self.dv8i and not is_hip() and all(t == 108 for t in tys)

    def xq16_buf(self, dev, st, X, cols):
        """(buffer, Xq address, Xs address): X [cols] as int16 then a float scale per 32 values (k_xq16). The buffer
        is a PyTorch allocation on the current stream: keep it until the launch"""
        import torch
        buf = torch.empty(2 * cols + 4 * (cols // 32), dtype=torch.uint8, device=torch.device("cuda", dev))
        self.xq16(dev, st, X, cols, buf.data_ptr(), buf.data_ptr() + 2 * cols)
        return buf, buf.data_ptr(), buf.data_ptr() + 2 * cols

    @staticmethod
    def dv8iT_plan(rows, cols):
        """(code, rows per block) of k_dv8iT / k_dv8imT: k_dv8's split with one row a lane group (a Q8R row's bits do
        not depend on RW, so each token's row has the bits of its k_dv8i launch)"""
        code, _ = Kernels.dv8_plan(108, rows, cols)
        split = code & 15
        return split + 16, (8 // split) * (32 // min(32, cols // 32))

    def dv8iT(self, dev, st, W, rows, cols, rb, X, T, Y):
        """T <= 8 tokens (X [T][cols]) through one Q8R matrix on k_dv8iT: each token's row has its k_dv8i bits"""
        keep, xq, xs = self.xq16_buf(dev, st, X, T * cols)
        code, rpb = self.dv8iT_plan(rows, cols)
        self.launch(dev, st, "k_dv8iT", ((rows + rpb - 1) // rpb,), 256,
                    [("p", W), ("i", rows), ("i", cols), ("l", rb), ("p", xq), ("p", xs), ("p", Y), ("i", code),
                     ("i", T)])

    def dv8imT(self, dev, st, desc, nm, nblocks, X, T, cols):
        """k_dv8im for T <= 8 tokens (desc planned with dv8iT_plan, outputs [T][rows])"""
        keep, xq, xs = self.xq16_buf(dev, st, X, T * cols)
        self.launch(dev, st, "k_dv8imT", (nblocks,), 256, [("p", desc), ("i", nm), ("p", xq), ("p", xs), ("i", T)])

    def xq16(self, dev, st, X, cols, Xq, Xs):
        """k_xq16: one token's input (cols floats) to int16 with a float scale per 32 values, for k_dv8i"""
        self.launch(dev, st, "k_xq16", ((cols // 32 * 32 + 255) // 256,), 256,
                    [("p", X), ("i", cols), ("p", Xq), ("p", Xs)])

    def dense8i_1(self, dev, st, W, rows, cols, rb, Xq, Xs, Y):
        """one token through one Q8R matrix on integer products (k_dv8i; the input from xq16): fast mode only"""
        split, rpb = self.dv8_plan(108, rows, cols)
        self.launch(dev, st, "k_dv8i", ((rows + rpb - 1) // rpb,), 256,
                    [("p", W), ("i", rows), ("i", cols), ("l", rb), ("p", Xq), ("p", Xs), ("p", Y), ("i", split)])

    def combine_hot(self, dev, st, nsel, K, w, idx, slotmap, hotp, coldsum, out):
        self.launch(dev, st, "k_combine_hot", ((K + 255) // 256,), 256,
                    [("i", nsel), ("i", K), ("p", w), ("p", idx), ("p", slotmap), ("p", hotp), ("p", coldsum),
                     ("p", out)])

    def pick(self, dev, st, x, n, map_, tok, sel, prob):
        self.launch(dev, st, "k_pick", (1,), 1024,
                    [("p", x), ("i", n), ("p", map_), ("p", tok), ("p", sel), ("p", prob)])

    def deq_row(self, dev, st, ty, W, cols, rb, sel, out):
        self.launch(dev, st, "k_deq_row", ((cols + 255) // 256,), 256,
                    [("i", ty), ("p", W), ("i", cols), ("l", rb), ("p", sel), ("p", out)])

    def deq16(self, dev, st, ty, W, rows, cols, rb, out):
        self._dequantize(dev, st, "k_deq16", ty, W, rows, cols, rb, out)

    def _cublas(self):
        """the cuBLAS library PyTorch loaded (its handle is PyTorch's)"""
        lib = getattr(self, "_cublas_lib", None)
        if lib is None:
            path = None
            if os.name != "nt":
                for line in open("/proc/self/maps"):
                    f = line.split()[-1]
                    if "libcublas.so" in os.path.basename(f) and "Lt" not in os.path.basename(f):
                        path = f
                        break
            if path is None:
                import torch
                hits = sorted(glob.glob(os.path.join(os.path.dirname(torch.__file__), "lib",
                                                     "cublas64_*.dll" if os.name == "nt" else "libcublas.so*")))
                hits = [h for h in hits if "Lt" not in os.path.basename(h)]
                if not hits:
                    raise OSError("cuBLAS not found")
                path = hits[-1]
            lib = self._cublas_lib = ctypes.CDLL(path)
        return lib

    def gemm16(self, st, x16, w16, y, T, rows, cols, ldy=0):
        """y [T, rows] fp32 = x16 [T, cols] fp16 . w16 [rows, cols] fp16 ^T, fp32 accumulation on tensor cores
        (cublasGemmEx on PyTorch's handle of the current card, on stream st); ldy: y's row stride in values (0: rows;
        a row block of a wider output)"""
        import torch
        cb = self._cublas()
        h = ctypes.c_void_p(torch.cuda.current_blas_handle())
        self._chk(cb.cublasSetStream_v2(h, ctypes.c_void_p(st)), "cublasSetStream")
        one, zero = ctypes.c_float(1.0), ctypes.c_float(0.0)
        r = cb.cublasGemmEx(h, 1, 0, rows, T, cols, ctypes.byref(one), ctypes.c_void_p(w16), 2, cols,
                            ctypes.c_void_p(x16), 2, cols, ctypes.byref(zero), ctypes.c_void_p(y), 0, ldy or rows, 68, 99)
        self._chk(r, "cublasGemmEx")

    def deq(self, dev, st, ty, W, rows, cols, rb, out):
        self._dequantize(dev, st, "k_deq", ty, W, rows, cols, rb, out)

    def _cc_major(self, dev):
        """card dev's compute capability major (0 on HIP)"""
        cache = self.__dict__.setdefault("_ccm", {})
        if dev not in cache:
            v = 0
            if not is_hip():
                d, ma = ctypes.c_int(), ctypes.c_int()
                self.cu.cuDeviceGet(ctypes.byref(d), dev)
                self.cu.cuDeviceGetAttribute(ctypes.byref(ma), 75, d)
                v = ma.value
            cache[dev] = v
        return cache[dev]

    def _dequantize(self, dev, st, name, ty, W, rows, cols, rb, out):
        n = rows * cols
        if ty == 108 and cols % 256 == 0 and rb == cols // 256 * 272:
            # KINDI_QXG_DEQ_Q8R (1.2 default: vec4 on NVIDIA compute capability 8.x, where its bits were checked
            # against k_deq16; elsewhere 0; 1: a block a group; 0: the generic k_deq16): the same values. 3080,
            # Qwen4's Q8R dense matrices: the layer's expansions 509 -> 282 us (the 3090's 512-token read spent 15 ms
            # in k_deq16)
            q8r_mode = os.environ.get("KINDI_QXG_DEQ_Q8R") or ("vec4" if self._cc_major(dev) == 8 else "0")
            if q8r_mode == "vec4" and name == "k_deq16" and W % 4 == 0 and out % 8 == 0:
                vectors = n // 4
                self.launch(dev, st, "k_deq16_q8r_vec4", ((vectors + 127) // 128,), 128,
                            [("p", W), ("p", out), ("l", vectors)])
                return
            if q8r_mode in ("1", "vec4"):
                self.launch(dev, st, name + "_q8r", (n // 256,), 256, [("p", W), ("p", out)])
                return
        self.launch(dev, st, name, ((n + 255) // 256,), 256,
                    [("i", ty), ("p", W), ("i", rows), ("i", cols), ("l", rb), ("p", out)])

    # ------------------------------------------------------------ tensor-core dense (1-8 tokens, sm_80+)
    tc_drafting = False        # set by the model when the MTP head is loaded (drafting may run)

    def tc_on(self, dev, T=1):
        """the decode's dense products on tensor cores (cards of compute capability 8.0 and newer)? KINDI_QXG_TC:
        auto (default): on for every decode product when the MTP head is loaded (drafting: a token's numbers must
        not depend on how many drafts were accepted, so single steps and windows use the same kernel), off
        without the head (one token is faster on k_dense8); 1: always; 0: never"""
        mode = os.environ.get("KINDI_QXG_TC", "auto")
        # auto: off since the two-row T-token kernels (D8T2): B30 (3060), the whole model's dense products in a graph:
        # k_dense8 24.0 ms one token, k_dense8T2 26.6 / 27.4 ms at T = 2 / 3, against the tensor-core path's 35.5 /
        # 40.8 (single steps and windows keep each other's bits either way)
        if mode == "0" or (mode == "auto" and (self.D8T2 or not self.tc_drafting)):
            return False
        cache = self.__dict__.setdefault("_tc", {})
        if dev not in cache:
            import torch
            cache[dev] = tensor_cores(dev)
        return cache[dev]

    def dense_tc(self, dev, st, ty, W, rows, cols, rb, X, T, Y):
        self.launch(dev, st, "k_dense_tc", ((rows + 15) // 16,), 256,
                    [("i", ty), ("p", W), ("i", rows), ("i", cols), ("l", rb), ("p", X), ("p", Y), ("i", T)])

    def dense_tcm(self, dev, st, desc, nm, nblocks, X, T):
        self.launch(dev, st, "k_dense_tcm", (nblocks,), 256, [("p", desc), ("i", nm), ("p", X), ("i", T)])

    def t1_on(self, dev):
        """one token through the T-token kernels (k_dense8T2_1, k_dense8mT2_1: each row with k_dense8's bits)?
        KINDI_QXG_D8T1: auto (default) = below sm_70, where they beat k_dense8 (M4000, the whole model's dense
        products: 52 against 87 ms); 1: always; 0: never"""
        cache = self.__dict__.setdefault("_t1", {})
        if dev not in cache:
            mode = os.environ.get("KINDI_QXG_D8T1", "auto")
            if mode == "auto":
                import torch
                # AMD too: k_dense8T reads one-token rows at 58-81 GB/s on the 780M (k_dense8 27-70)
                cache[dev] = is_hip() or torch.cuda.get_device_capability(dev)[0] < 7
            else:
                cache[dev] = mode == "1"
        return cache[dev]

    def dense(self, dev, st, ty, W, rows, cols, rb, X, T, Y):
        mode = os.environ.get("KINDI_QXG_DENSE1", "8")
        if T == 1 and mode != "0" and self.tc_on(dev):
            self.dense_tc(dev, st, ty, W, rows, cols, rb, X, 1, Y)
            return
        if T == 1 and mode != "0" and self.t1_on(dev) and not (self.dv8_on(ty) and self.dv8_shape_ok(ty, cols)):
            self.dense8T(dev, st, ty, W, rows, cols, rb, X, 1, Y)
            return
        if T == 1 and mode != "0":
            # one token: k_dense8 (coalesced, 8 values per lane; the default) or k_dense1 (a sub-block per lane);
            # few rows with long rows: several warps share a row
            nsub = cols // 32
            if mode == "8":
                self.dense8_1(dev, st, ty, W, rows, cols, rb, X, Y, self.dense8_plan(rows, cols)[0])
                return
            else:
                split = 8 if rows < 4096 and nsub >= 256 else 4 if rows < 4096 and nsub >= 128 else 1
                name = "k_dense1"
            rpb = 8 // split
            self.launch(dev, st, name, ((rows + rpb - 1) // rpb,), 256,
                        [("i", ty), ("p", W), ("i", rows), ("i", cols), ("l", rb), ("p", X), ("p", Y), ("i", split)])
            return
        split = 8 if rows < 8192 and cols >= 1024 else 1        # few rows: 8 warps share a row
        rpb = 8 // split
        for t0 in range(0, T, 16):
            n = min(16, T - t0)
            self.launch(dev, st, "k_dense", ((rows + rpb - 1) // rpb,), 256,
                        [("i", ty), ("p", W), ("i", rows), ("i", cols), ("l", rb), ("p", X + 4 * t0 * cols), ("i", n),
                         ("p", Y + 4 * t0 * rows), ("i", rows), ("i", split)])

    def gdn_pre(self, dev, st, x, prev, w, qk, v, state, T, C, kw, cqk, nk, b, a, ssm_a, dtb, beta, g, nv):
        """the prompt's Gated DeltaNet inputs from the projections (k_gdn_conv, k_gdn_state, k_gdn_norm)"""
        n = T * C
        self.launch(dev, st, "k_gdn_conv", ((n + 255) // 256,), 256,
                    [("p", x), ("p", prev), ("p", w), ("p", qk), ("p", v), ("p", state), ("i", T), ("i", C),
                     ("i", kw), ("i", cqk)])
        if state:
            self.launch(dev, st, "k_gdn_state", (((kw - 1) * C + 255) // 256,), 256,
                        [("p", x), ("p", prev), ("p", state), ("i", T), ("i", C), ("i", kw)])
        self.launch(dev, st, "k_gdn_norm", (2 * nk, T), 128,
                    [("p", qk), ("i", nk), ("p", b), ("p", a), ("p", ssm_a), ("p", dtb), ("p", beta), ("p", g),
                     ("i", nv)])

    # KINDI_QXG_GDN4=1: the prompt's recurrence on k_gdn4 (4 blocks a head, the window's sum order; the gate decides)
    GDN4 = os.environ.get("KINDI_QXG_GDN4", "0") == "1"
    GDN8 = os.environ.get("KINDI_QXG_GDN8", "0") == "1"

    # KINDI_QXG_GDN_MAX: the most tokens one recurrence launch steps through (0 = all). The state S carries over
    # between launches, so the outputs are the same bits. AMD default 128: on the 780M (no CWSR) a 2,003-token scan
    # in one launch hung the GPU (MES queue-evict timeout, f10-amd 12-01/02)
    GDN_MAX = int(os.environ.get("KINDI_QXG_GDN_MAX") or (128 if is_hip() else 0))

    def gdn(self, dev, st, T, nk, nv, q, k, v, g, beta, S, out):
        if self.GDN4 and self.GDN8:
            name, grid, threads = "k_gdn8", (nv, 8), 64
        elif self.GDN4:
            name, grid, threads = "k_gdn4", (nv, 4), 128
        else:
            name, grid, threads = "k_gdn", (nv,), 128
        step = self.GDN_MAX if self.GDN_MAX > 0 else max(T, 1)
        for t0 in range(0, max(T, 1), step):
            n = min(step, T - t0) if T > 0 else 0
            self.launch(dev, st, name, grid, threads,
                        [("i", n), ("i", nk), ("i", nv), ("p", q + 4 * t0 * nk * 128), ("p", k + 4 * t0 * nk * 128),
                         ("p", v + 4 * t0 * nv * 128), ("p", g + 4 * t0 * nv), ("p", beta + 4 * t0 * nv), ("p", S),
                         ("p", out + 4 * t0 * nv * 128)])
