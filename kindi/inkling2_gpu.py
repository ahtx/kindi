"""GPU / Hetero planner & launcher for Kindi Inkling-2-Mini (inkling2_loop).

Compiles inkling2_gpu.cu cleanly inside containers without g++ (cc1plus):
  1. Device section (#ifdef __CUDACC__) -> PTX via libnvrtc (cupy.cuda.nvrtc), cached in ~/.cache/kindi/
  2. Host section (#else) -> shared library via gcc -x c -O3 -std=gnu11 -shared -fPIC -lcudart -ldl
Plans expert & layer placement across hetero_k420 / hybrid_multi / gpu_pinned / gpu_full,
and binds C hooks directly into libinkling2_cpu so inference has zero Python overhead per token or layer.
"""
import ctypes
import hashlib
import math
import os
import subprocess

import numpy as np

from .inkling2 import (
    IK_CORE_END,
    IK_CORE_START,
    IK_D,
    IK_GQADIM,
    IK_NE,
    IK_NL_PHYS,
    IK_QDIM,
    IK_V_UNPAD,
    IK_MAXB,
    _BLK_PARAMS,
    TY_NVFP4,
    TY_Q4_0,
    TY_Q5K,
    TY_Q8,
    _IkGpuHooks,
)

HERE = os.path.dirname(os.path.abspath(__file__))
_PrefillProgress = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int)


def _find_libnvrtc():
    for p in (
        "/usr/local/cuda/lib64/libnvrtc.so",
        "/usr/local/cuda-10.2/lib64/libnvrtc.so",
        "/usr/local/cuda/lib64/libnvrtc.so.10.2",
        "libnvrtc.so",
    ):
        try:
            return ctypes.CDLL(p)
        except OSError:
            continue
    raise RuntimeError("libnvrtc.so not found for Inkling2 GPU compilation")


def _compile_ptx_for_cc(src_bytes, src_hash, tbl_bytes, cc, cache_dir):
    """the card's own architecture when this NVRTC knows it (the tensor-core kernels need compute_80+), else compute_75
    or lower (CUDA 10.2's NVRTC stops at 75)"""
    want = max(30, int(cc))
    if want > 75:
        try:
            return _compile_ptx_arch(src_bytes, src_hash, tbl_bytes, want, cache_dir)
        except RuntimeError:
            pass
    return _compile_ptx_arch(src_bytes, src_hash, tbl_bytes, min(75, want), cache_dir)


def _compile_ptx_arch(src_bytes, src_hash, tbl_bytes, eff, cache_dir):
    ptx_path = os.path.join(cache_dir, "inkling2_gpu_compute%d_%s.ptx" % (eff, src_hash))
    if os.path.exists(ptx_path):
        return open(ptx_path, "rb").read()

    nvrtc = _find_libnvrtc()
    prog = ctypes.c_void_p()
    c_hdrs = (ctypes.c_char_p * 1)(tbl_bytes)
    c_names = (ctypes.c_char_p * 1)(b"inkling2_iq2_tables.h")
    rc = nvrtc.nvrtcCreateProgram(
        ctypes.byref(prog),
        ctypes.c_char_p(src_bytes),
        ctypes.c_char_p(b"inkling2_gpu.cu"),
        ctypes.c_int(1), c_hdrs, c_names,
    )
    if rc != 0:
        raise RuntimeError("nvrtcCreateProgram failed (%d)" % rc)
    try:
        opts = [
            ("--gpu-architecture=compute_%d" % eff).encode("utf-8"),
            b"-D__CUDACC__=1",
        ]
        c_opts = (ctypes.c_char_p * len(opts))(*opts)
        rc = nvrtc.nvrtcCompileProgram(prog, ctypes.c_int(len(opts)), c_opts)
        if rc != 0:
            log_sz = ctypes.c_size_t()
            nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
            log_buf = ctypes.create_string_buffer(log_sz.value)
            nvrtc.nvrtcGetProgramLog(prog, log_buf)
            raise RuntimeError("NVRTC compile failed for compute_%d (%d):\n%s" % (
                eff, rc, log_buf.value.decode("utf-8", "replace")))
        ptx_sz = ctypes.c_size_t()
        nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
        ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
        nvrtc.nvrtcGetPTX(prog, ptx_buf)
        ptx_bytes = ptx_buf.raw
    finally:
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

    tmp = ptx_path + ".tmp.%d" % os.getpid()
    with open(tmp, "wb") as f:
        f.write(ptx_bytes)
    os.replace(tmp, ptx_path)
    return ptx_bytes


def _compile_gpu(ccs, *, kepler_e4m3=False, nvfp4_byte_perm=False):
    src_path = os.path.join(HERE, "inkling2_gpu.cu")
    tbl_path = os.path.join(HERE, "inkling2_iq2_tables.h")
    src = open(src_path, "rb").read()
    if kepler_e4m3:
        src = b"#define IK_KEPLER_E4M3_BITS 1\n" + src
    if nvfp4_byte_perm:
        src = b"#define IK_NVFP4_BYTE_PERM 1\n" + src
    tbl = open(tbl_path, "rb").read() if os.path.exists(tbl_path) else b""
    h = hashlib.sha256(src + tbl).hexdigest()[:16]
    cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "kindi")
    os.makedirs(cache_dir, exist_ok=True)

    from . import inkling2_hip
    if inkling2_hip.enabled():
        return _compile_gpu_hip(ccs, src, tbl, h, cache_dir)
    so_path = os.path.join(cache_dir, "inkling2_gpu_host_%s.so" % h)
    if not os.path.exists(so_path):
        tmp = so_path + ".tmp.%d.so" % os.getpid()
        cuda_inc = "/usr/local/cuda/include"
        cuda_lib = "/usr/local/cuda/lib64"
        if not os.path.exists(cuda_inc) and os.path.exists("/usr/local/cuda-10.2/include"):
            cuda_inc = "/usr/local/cuda-10.2/include"
            cuda_lib = "/usr/local/cuda-10.2/lib64"
        cmd = [
            "gcc", "-x", "c", "-O3", "-std=gnu11",
            "-Wall", "-Wextra",
            "-shared", "-fPIC",
            "-I" + HERE,
            "-I" + cuda_inc,
            src_path,
            "-o", tmp,
            "-L" + cuda_lib,
            "-Wl,-rpath," + cuda_lib,
            "-lcudart", "-ldl", "-lm", "-pthread",
        ]
        subprocess.check_call(cmd)
        os.replace(tmp, so_path)

    ptx_map = {}
    for c in ccs:
        ptx_map[int(c)] = _compile_ptx_for_cc(src, h, tbl, int(c), cache_dir)

    return _bind(ctypes.CDLL(so_path)), ptx_map


def _compile_gpu_hip(ccs, src, tbl, h, cache_dir):
    """AMD (ROCm): the host part against libamdhip64 (inkling2_hip_host.h), the kernels by hipRTC for each card's
    gfx target (the code object stands in for the PTX; ccs are the HIP major * 10 + minor numbers of _probe_gpus)"""
    from . import inkling2_hip
    inkling2_hip.hip()                 # the process's HIP runtime first (RTLD_GLOBAL): the host part binds to it
    cflags, ldflags = inkling2_hip.host_flags()
    tag = hashlib.sha256((h + " ".join(cflags + ldflags)).encode()).hexdigest()[:16]
    so_path = os.path.join(cache_dir, "inkling2_gpu_host_hip_%s.so" % tag)
    if not os.path.exists(so_path):
        tmp = so_path + ".tmp.%d.so" % os.getpid()
        subprocess.check_call(["gcc", "-x", "c", "-O3", "-std=gnu11", "-Wall", "-Wextra", "-shared", "-fPIC",
                               "-I" + HERE] + cflags + [os.path.join(HERE, "inkling2_gpu.cu"), "-o", tmp] + ldflags)
        os.replace(tmp, so_path)
    gfx = {g[2]: g[5] for g in inkling2_hip.probe()}
    ptx_map = {}
    for c in ccs:
        arch = gfx[int(c)]
        path = os.path.join(cache_dir, "inkling2_gpu_%s_%s.hsaco" % (arch, h))
        if not os.path.exists(path):
            code = inkling2_hip.compile_code_object(src, tbl, arch)
            tmp = path + ".tmp.%d" % os.getpid()
            with open(tmp, "wb") as f:
                f.write(code)
            os.replace(tmp, path)
        ptx_map[int(c)] = open(path, "rb").read()
    return _bind(ctypes.CDLL(so_path)), ptx_map


def q4mv_modes(ccs, hip=False, env=None):
    """the Q4_0 kernel for decode and verify steps (T <= 8) on each card, for ik_gpu_set_q4mv: 1 = the split-K
    matvec k_q4g16_mv, 0 = k_q4g16_mm. The matvec is the default where it takes its dp4a form (compute capability
    6.1 and later, and AMD); older cards keep k_q4g16_mm until the fp32 form has run on one.
    KINDI_INKLING_Q4MV=0 keeps k_q4g16_mm everywhere; KINDI_INKLING_Q4MV=fp32 (test only) runs the matvec's fp32
    form on every card (2), so that form can be checked against k_q4g16_mm on a newer card."""
    v = (os.environ.get("KINDI_INKLING_Q4MV", "") if env is None else env.get("KINDI_INKLING_Q4MV", "")).strip()
    if v == "0":
        return [0] * len(ccs)
    if v.lower() == "fp32":
        return [2] * len(ccs)
    return [1 if hip or int(c) >= 61 else 0 for c in ccs]


def _bind(lib):
    lib.ik_gpu_init.argtypes = [
        ctypes.c_char_p, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int),
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(_IkGpuHooks),
    ]
    lib.ik_gpu_init.restype = ctypes.c_void_p
    lib.ik_gpu_free.argtypes = [ctypes.c_void_p]
    lib.ik_gpu_set_q4mv.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    lib.ik_gpu_set_q4mv.restype = None
    lib.ik_gpu_free.restype = None
    lib.ik_gpu_set_dspark_targets.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_void_p,
    ]
    lib.ik_gpu_set_dspark_targets.restype = None
    lib.ik_gpu_head_argmax.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
    ]
    lib.ik_gpu_head_argmax.restype = ctypes.c_int
    lib.ik_gpu_head_argmax_val.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.ik_gpu_head_argmax_val.restype = ctypes.c_int
    lib.ik_gpu_ds_init.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    lib.ik_gpu_ds_init.restype = ctypes.c_int
    lib.ik_gpu_ds_free.argtypes = [ctypes.c_void_p]
    lib.ik_gpu_ds_free.restype = None
    lib.ik_gpu_df2_init.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    lib.ik_gpu_df2_init.restype = ctypes.c_int
    lib.ik_gpu_df2_free.argtypes = [ctypes.c_void_p]
    lib.ik_gpu_df2_free.restype = None
    lib.ik_gpu_df2_set_mask.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.ik_gpu_df2_set_mask.restype = ctypes.c_int
    lib.ik_gpu_ds_state.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.ik_gpu_ds_state.restype = ctypes.c_int
    lib.ik_gpu_set_fa.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
    lib.ik_gpu_set_max_batch.argtypes = [ctypes.c_int]
    lib.ik_gpu_set_max_batch.restype = ctypes.c_int
    lib.ik_gpu_df2_margins.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    lib.ik_gpu_df2_margins.restype = ctypes.c_int
    lib.ik_gpu_set_xtile.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                     ctypes.c_void_p]
    lib.ik_gpu_set_xtile.restype = ctypes.c_int
    lib.ik_gpu_set_fa.restype = ctypes.c_int
    lib.ik_gpu_ds_tap.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.ik_gpu_ds_tap.restype = None
    lib.ik_gpu_ds_inject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.ik_gpu_ds_inject.restype = ctypes.c_int
    lib.ik_gpu_ds_draft.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                    ctypes.c_void_p]
    lib.ik_gpu_ds_draft.restype = ctypes.c_int
    lib.ik_gpu_set_graphs.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.ik_gpu_set_graphs.restype = None
    lib.ik_gpu_graph_reset.argtypes = [ctypes.c_void_p]
    lib.ik_gpu_graph_reset.restype = None
    lib.ik_gpu_launch_stats.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    lib.ik_gpu_launch_stats.restype = None
    lib.ik_gpu_set_npass.argtypes = [ctypes.c_int]
    lib.ik_gpu_set_npass.restype = None
    lib.ik_gpu_enable_conv_trace.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.ik_gpu_enable_conv_trace.restype = None
    lib.ik_gpu_rollback_conv.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.ik_gpu_rollback_conv.restype = None
    lib.ik_gpu_save_state.argtypes = [ctypes.c_void_p]
    lib.ik_gpu_save_state.restype = ctypes.c_int
    lib.ik_gpu_load_state.argtypes = [ctypes.c_void_p]
    lib.ik_gpu_load_state.restype = ctypes.c_int
    if hasattr(lib, "ik_gpu_prompt_window_state"):
        lib.ik_gpu_prompt_window_state.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        lib.ik_gpu_prompt_window_state.restype = ctypes.c_int
    if hasattr(lib, "ik_gpu_repeat_state"):
        lib.ik_gpu_repeat_state.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        lib.ik_gpu_repeat_state.restype = ctypes.c_int
    lib.ik_gpu_park_bytes.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.ik_gpu_park_bytes.restype = ctypes.c_size_t
    lib.ik_gpu_park.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.ik_gpu_park.restype = ctypes.c_int
    lib.ik_gpu_unpark.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.ik_gpu_unpark.restype = ctypes.c_int
    lib.ik_gpu_prepare_decode_peer.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.ik_gpu_prepare_decode_peer.restype = ctypes.c_int
    lib.ik_gpu_decode_parallel_launches.argtypes = [ctypes.c_void_p]
    lib.ik_gpu_decode_parallel_launches.restype = ctypes.c_int
    lib.ik_gpu_forward_greedy_batch.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    lib.ik_gpu_forward_greedy_batch.restype = ctypes.c_int
    wavefront_args = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)] + [ctypes.c_int] * 4
    lib.ik_gpu_prefill_wavefront.argtypes = wavefront_args
    lib.ik_gpu_prefill_wavefront.restype = ctypes.c_int
    lib.ik_gpu_prefill_wavefront_report.argtypes = wavefront_args + [_PrefillProgress]
    lib.ik_gpu_prefill_wavefront_report.restype = ctypes.c_int
    lib.ik_gpu_prefill_wavefront_greedy.argtypes = wavefront_args + [
        _PrefillProgress, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_float),
    ]
    lib.ik_gpu_prefill_wavefront_greedy.restype = ctypes.c_int
    checkpoint = getattr(lib, "ik_gpu_prefill_wavefront_checkpoint", None)
    if checkpoint is not None:
        checkpoint.argtypes = wavefront_args + [_PrefillProgress, ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
        checkpoint.restype = ctypes.c_int
    lib.ik_gpu_set_route_mass_budget.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.ik_gpu_set_route_mass_budget.restype = None
    lib.ik_gpu_slot_stats.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.ik_gpu_slot_stats.restype = ctypes.c_int
    lib.ik_gpu_hostcap_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
    lib.ik_gpu_hostcap_stats.restype = ctypes.c_int
    return lib


class _GpuHandle(object):
    def __init__(self, lib, ctx_ptr, engine):
        self.lib = lib
        self.ctx_ptr = ctx_ptr
        self.engine = engine

    def prefill_wavefront(self, ids, width, progress, out_tok=None, out_gap=None, *, full_blocks=False,
                          checkpoint=None, checkpoint_pos=0):
        chunks = len(ids) // width if full_blocks else (len(ids) - 1) // width
        if width < 256 or chunks < 3:
            return 0
        count = len(ids) if out_tok is not None or checkpoint is not None else chunks * width
        tokens = np.ascontiguousarray(ids[:count], dtype=np.intc)
        base = self.ctx_ptr, tokens.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
        issues = []

        @_PrefillProgress
        def notify(done):
            try:
                progress(done)
            except BaseException as exc:
                issues.append(exc)
                return -1
            return 0

        args = (*base, chunks, width, 0, 3)
        if checkpoint is not None:
            checkpoint_fn = getattr(self.lib, "ik_gpu_prefill_wavefront_checkpoint", None)
            if checkpoint_fn is None:
                return 0
            callback = notify if progress is not None else _PrefillProgress()
            status = checkpoint_fn(*base, count, width, 0, 3, callback, checkpoint.ctypes.data,
                                   checkpoint_pos, checkpoint.nbytes)
        elif out_tok is not None:
            callback = notify if progress is not None else _PrefillProgress()
            status = self.lib.ik_gpu_prefill_wavefront_greedy(
                *base, count, width, 0, 3, callback, ctypes.byref(out_tok), ctypes.byref(out_gap),
            )
            if status == -2:
                return self.prefill_wavefront(ids, width, progress)
        elif progress is None:
            status = self.lib.ik_gpu_prefill_wavefront(*args)
        else:
            status = self.lib.ik_gpu_prefill_wavefront_report(*args, notify)
        if issues:
            raise issues[0]
        if status == -2:
            return 0
        if status != 0:
            raise RuntimeError("Inkling-2 pipeline prefill failed (%d)" % status)
        return count

    def close(self):
        if self.engine is not None and self.engine.lib is not None:
            empty = _IkGpuHooks()
            self.engine.lib.ik_set_gpu_hooks(ctypes.byref(empty))
        if self.ctx_ptr is not None and self.lib is not None:
            self.lib.ik_gpu_free(self.ctx_ptr)
            self.ctx_ptr = None


def _rank_experts(spec, usage, layers):
    """Return list of (density, ip, e, eb) sorted highest value/byte first."""
    items = []
    eb_map = getattr(spec, "expert_bytes", None)
    cnt_map = getattr(usage, "counts", None) if usage is not None else None
    for ip in layers:
        eb = int(eb_map[ip]) if isinstance(eb_map, dict) else int(eb_map or 4478976)
        cnts = cnt_map[ip] if cnt_map is not None else None
        for e in range(IK_NE):
            # Profiled counts already accumulate 3 passes for Loop Core [6..17]; fallback usage weights 300 vs 100
            score = float(cnts[e]) + 0.1 if cnts is not None else (300.0 if IK_CORE_START <= ip < IK_CORE_END else 100.0)
            items.append((score / float(eb), ip, e, eb))
    items.sort(reverse=True)
    return items


def _align16_split(full_rows, gpu_frac):
    gpu_rows = (int(full_rows * gpu_frac) // 16) * 16
    if gpu_rows < 0:
        gpu_rows = 0
    if gpu_rows > full_rows:
        gpu_rows = full_rows
    return full_rows - gpu_rows


def _balanced_split(spec, ctx, free_mb, reserve_mb=700, max_batch=IK_MAXB, expert_shards=(),
                    required_split=None):
    """the layer split of the two-card mode: layers 0..s-1 on the first card, s..23 on the second, chosen so that the
    fuller card is as empty as possible. Counts each layer's weights (by its tensors' sizes), its K/V and short-conv
    state at ctx (the loop layers 6-17 run three times) and, on the second card, the output head. Raises with the
    numbers when no split fits, instead of a CUDA allocation error at init."""
    per = [0] * IK_NL_PHYS
    head = 0
    for nm, (ne, ty, _) in spec.tmap.items():
        n = 1
        for x in ne:
            n *= int(x)
        bpe, blk = _BLK_PARAMS.get(int(ty), (4, 1))
        b = (n // blk) * bpe
        if nm.startswith("blk."):
            per[int(nm.split(".")[1])] += b
        elif nm == "output.weight":
            head += b
    for ip in range(IK_NL_PHYS):
        virt = 3 if IK_CORE_START <= ip < IK_CORE_END else 1
        cap = ctx if ip % 6 == 5 else (1024 + max_batch)
        per[ip] += virt * (2 * cap * 1024 * 2 + 3 * 8192 * 4)
    shared = [0] * IK_NL_PHYS
    if expert_shards:
        for ip in range(IK_NL_PHYS):
            pair = (int(spec.l_tys[ip * 42 + 25]), int(spec.l_tys[ip * 42 + 27]))
            if pair in expert_shards:
                shared[ip] = spec.expert_bytes[ip] * (IK_NE // 2)
    common = sum(shared)
    head_a = head // 2 if expert_shards else 0
    best = None
    if required_split is not None and not 1 <= required_split < IK_NL_PHYS:
        raise ValueError("The layer split must leave at least one layer on each GPU")
    splits = range(1, IK_NL_PHYS) if required_split is None else (required_split,)
    for split in splits:
        a = (sum(per[:split]) - 2 * sum(shared[:split]) + common + head_a) >> 20
        b = (sum(per[split:]) - 2 * sum(shared[split:]) + common + head - head_a) >> 20
        worst = max(a / float(max(1, free_mb[0] - reserve_mb)), b / float(max(1, free_mb[1] - reserve_mb)))
        if best is None or worst < best[0]:
            best = (worst, split, a, b)
    worst, split, a, b = best
    if worst > 1.0:
        raise RuntimeError("Inkling-2 two-card mode: the model needs %d + %d MiB at ctx %d on cards with %s MiB free "
                           "(%d reserved each); use a smaller --ctx" % (a, b, ctx, free_mb, reserve_mb))
    return [0] * split + [1] * (IK_NL_PHYS - split), [a, b]


# gpu_pinned: card memory per prompt-chunk token (activation buffers, grouped expert rows), MiB; the 3090 whole-GPU
# figure (Engine.PLAN_PER_TOKEN_MB) also covers a drafter's feature rows
PINNED_PER_CHUNK_TOKEN_MB = 0.9


def pinned_refusal(ctx, ginfo, short_mb):
    """the message for a context that does not fit on a gpu_pinned card even with every expert in host memory"""
    fit = max(0, int(ctx - short_mb * 32) // 1024 * 1024)       # 8 global layers' fp16 K/V: 1/32 MiB per token
    hint = ("start with --ctx %d or less, or free card memory (close other programs on this card)" % fit if fit >= 2048
            else "free card memory (close other programs on this card) or use a card with more memory")
    return ("Inkling: context %d does not fit on GPU%d (%s, %d MiB free): about %d MiB short with every expert in host "
            "memory; %s" % (ctx, ginfo[0], ginfo[1], ginfo[3], short_mb, hint))


def _pinned_place(exp_plan, ranked, budget_mb, host_cap_mb=0, n_ring=64):
    """gpu_pinned: the most used experts that fit budget_mb on the card (2), the rest pinned in host memory (1),
    or when host_cap_mb > 0, hottest cold experts in host RAM (1) up to host_cap_mb - ring and the rest on disk (3)."""
    exp_plan.fill(1)
    budget = int(budget_mb) * (1 << 20)
    cold = []
    max_eb = 0
    for item in ranked:
        _, ip, e, eb = item
        if eb > max_eb:
            max_eb = eb
        if budget >= eb:
            exp_plan[ip, e] = 2
            budget -= eb
        else:
            cold.append(item)
    if host_cap_mb > 0 and cold:
        ent_stride = ((max_eb + 4095) // 4096) * 4096
        ring_eff = min(max(16, int(n_ring)), len(cold))
        ring_bytes = ring_eff * ent_stride
        host_budget = max(0, (int(host_cap_mb) << 20) - ring_bytes - 4096)
        for _, ip, e, eb in cold:
            aligned = ((eb + 15) // 16) * 16
            if host_budget >= aligned:
                exp_plan[ip, e] = 1
                host_budget -= aligned
            else:
                exp_plan[ip, e] = 3


def attach(engine, usage, log=print):
    gpus = engine.gpus
    if not gpus:
        return None
    mode_name = engine.mode
    spec = engine.spec

    # tokens per forward call: the planned chunk, else the CPU build's IK_MAXB (128 on x86): the engine never feeds
    # more, so the activation buffers and sliding-window rings are sized to it (12-13: sizing them for 4,096 on a
    # 12 GB card in gpu_pinned mode cost about 2.5 GB and the start-up ran out of card memory)
    maxb = getattr(engine, "maxb_plan", None)
    if not maxb:
        lib_maxb = getattr(getattr(engine, "lib", None), "ik_max_batch", None)
        maxb = min(IK_MAXB, int(lib_maxb())) if lib_maxb is not None else IK_MAXB
    kv_total_mb = (40 * (1024 + maxb) * 4096 + 8 * engine.ctx * 4096) >> 20
    exp_plan = np.zeros((IK_NL_PHYS, IK_NE), dtype=np.uint8)
    n_dcache = 0
    split_q = IK_QDIM
    split_k = IK_GQADIM
    split_v = IK_GQADIM
    split_g = IK_QDIM
    split_o = IK_D
    split_head = IK_V_UNPAD
    is_q4_head = (int(spec.g_tys[2]) == TY_Q4_0)
    is_q4_dense = (int(spec.l_tys[0]) == TY_Q4_0)
    ctrl_save = 80 if (not is_q4_dense and int(spec.l_tys[6 * 42 + 30]) == 8) else 0
    dense_total_mb = 410 if is_q4_dense else (835 - ctrl_save)
    head_total_mb = 250 if is_q4_head else 495

    if mode_name == "hetero_k420":
        dev_list = [engine.device]
        ccs = [g[2] for g in gpus if g[0] == engine.device] or [gpus[0][2]]
        free_mb = next((g[3] for g in gpus if g[0] == engine.device), gpus[0][3])
        c_mode = 0
        layer_dev = [0] * IK_NL_PHYS
        split_frac = float(os.environ.get("KINDI_K420_SPLIT", "0.10"))
        split_q = _align16_split(IK_QDIM, split_frac)
        split_k = _align16_split(IK_GQADIM, split_frac)
        split_v = _align16_split(IK_GQADIM, split_frac)
        split_g = _align16_split(IK_QDIM, split_frac)
        split_o = _align16_split(IK_D, split_frac)
        head_gpu_rows = (int(IK_V_UNPAD * split_frac) // 16) * 16
        split_head = IK_V_UNPAD - head_gpu_rows

        dense_core_mb = int(round(12 * (14.5 if is_q4_dense else 27.6) * split_frac))
        head_mb = int(round(float(head_total_mb) * (head_gpu_rows / float(IK_V_UNPAD))))
        reserve_mb = 180
        exp_budget_bytes = max(0, free_mb - dense_core_mb - head_mb - reserve_mb) * (1 << 20)
        max_exps = int(os.environ.get("KINDI_K420_MAX_EXPS", "64"))
        n_placed = 0
        for _, ip, e, eb in _rank_experts(spec, usage, range(IK_CORE_START, IK_CORE_END)):
            if max_exps > 0 and n_placed >= max_exps:
                break
            if exp_budget_bytes >= eb:
                exp_plan[ip, e] = 2
                exp_budget_bytes -= eb
                n_placed += 1
        engine.on_gpu.fill(0)
        n_stat = int((exp_plan == 2).sum())
        log("inkling2 hetero_k420: GPU%d (cc%d, %d MiB free), split=%.2f, head_gpu=%d, %d Loop-Core experts in VRAM" % (
            dev_list[0], ccs[0], free_mb, split_frac, head_gpu_rows, n_stat))

    elif mode_name == "gpu_full_multi":
        sel_gpus = sorted(gpus, key=lambda x: x[3], reverse=True)[:2]
        dev_list = [g[0] for g in sel_gpus]
        ccs = [g[2] for g in sel_gpus]
        c_mode = 1
        expert_shards = ()
        if ccs == [35, 35] and os.environ.get("KINDI_INKLING_EXPERT_PARALLEL") == "1":
            expert_shards = ((TY_NVFP4, TY_NVFP4),)
            if os.environ.get("KINDI_INKLING_EXPERT_Q5") == "1":
                expert_shards += ((TY_Q5K, TY_Q8),)
        required_split = None
        if ccs == [35, 35] and not expert_shards:
            layer_boundary = os.environ.get("KINDI_INKLING_LOCAL_LAYER_SPLIT")
            if layer_boundary:
                required_split = int(layer_boundary)
        layer_dev, need = _balanced_split(spec, engine.ctx, [g[3] for g in sel_gpus], max_batch=maxb,
                                          expert_shards=expert_shards, required_split=required_split)
        exp_plan.fill(2)
        engine.on_gpu.fill(2)
        log("inkling2 gpu_full_multi: GPUs %s (cc%s, free %s MiB), all %d experts in VRAM (0 swap), layers 0-%d on the "
            "first card, %d-23 on the second, about %s MiB each" % (
                dev_list, ccs, [g[3] for g in sel_gpus], IK_NL_PHYS * IK_NE, layer_dev.count(0) - 1,
                layer_dev.count(0), need))

    elif mode_name == "hybrid_multi":
        sel_gpus = sorted(gpus, key=lambda x: x[3], reverse=True)[:2]
        dev_list = [g[0] for g in sel_gpus]
        ccs = [g[2] for g in sel_gpus]
        c_mode = 1
        layer_dev = [0] * 12 + [1] * 12
        fixed_mb = (dense_total_mb // 2) + (head_total_mb // 2) + (kv_total_mb // 2) + 150
        reserve_mb = 260
        for d_idx, ginfo in enumerate(sel_gpus):
            free_mb = ginfo[3]
            budget = max(0, free_mb - fixed_mb - reserve_mb) * (1 << 20)
            lays = range(0, 12) if d_idx == 0 else range(12, 24)
            for _, ip, e, eb in _rank_experts(spec, usage, lays):
                if budget >= eb:
                    exp_plan[ip, e] = 2
                    engine.on_gpu[ip, e] = 2
                    budget -= eb
        log("inkling2 hybrid_multi: GPUs %s (cc%s), %d/%d experts in VRAM (0 swap target)" % (
            dev_list, ccs, int((exp_plan == 2).sum()), IK_NL_PHYS * IK_NE))

    elif mode_name == "gpu_pinned":
        ginfo = max(gpus, key=lambda x: x[3])
        dev_list = [ginfo[0]]
        ccs = [ginfo[2]]
        c_mode = 1
        layer_dev = [0] * IK_NL_PHYS
        sc_env = os.environ.get("KINDI_INKLING_SLOT_CACHE", "").strip()
        hc_env = os.environ.get("KINDI_INKLING_HOST_RAM_MB", "").strip()
        host_cap_mb = max(0, int(hc_env)) if hc_env else 0
        n_ring_env = os.environ.get("KINDI_INKLING_HOST_RING", "").strip()
        n_ring = max(16, int(n_ring_env)) if n_ring_env else 64
        slot_cache_on = bool((sc_env and sc_env != "0") or host_cap_mb > 0)
        supports_dc = int(spec.l_tys[25]) in (TY_NVFP4, 13)
        default_dc = ("128" if ginfo[3] >= 7000 else "105") if (supports_dc or slot_cache_on) else "0"
        if slot_cache_on and sc_env and sc_env not in ("0", "1"):
            n_dcache = max(8, int(sc_env))
        else:
            n_dcache = int(os.environ.get("KINDI_INKLING2_DCACHE", default_dc)) if (supports_dc or slot_cache_on) else 0
        # (legacy dcache serves NVFP4 only; unified slot cache serves all gpu_pinned expert formats)
        has_nv = any(int(spec.l_tys[ip * 42 + 25]) == TY_NVFP4 for ip in range(IK_NL_PHYS))
        max_eb_mb = (max(spec.expert_bytes.values()) / float(1 << 20)) if spec.expert_bytes else 4.35
        dcache_mb = int(math.ceil(n_dcache * max_eb_mb)) if slot_cache_on else (int(round(n_dcache * 4.35)) if has_nv else 0)
        # Reserve VRAM for a concrete GPU draft head if the caller plans to attach one
        draft_mb = 0
        pd = getattr(engine, "plan_drafter", None)
        if isinstance(pd, (list, tuple)):
            pd = next((x for x in pd if isinstance(x, str) and x != "auto" and os.path.exists(x)), None)
        if isinstance(pd, str) and pd != "auto" and os.path.exists(pd):
            draft_mb = int(math.ceil(engine._plan_drafter_mb(pd)[0]))
        fixed_mb = (dense_total_mb + head_total_mb + kv_total_mb + 180 + dcache_mb + draft_mb
                    + int(math.ceil(maxb * PINNED_PER_CHUNK_TOKEN_MB)))
        reserve_mb = int(os.environ.get("KINDI_INKLING2_PINNED_RESERVE_MIB", "800"))
        if reserve_mb < 0:
            raise ValueError("KINDI_INKLING2_PINNED_RESERVE_MIB must be nonnegative")
        short = fixed_mb + reserve_mb - ginfo[3]
        if short > 0:
            raise RuntimeError(pinned_refusal(engine.ctx, ginfo, short))
        pinned_ranked = list(_rank_experts(spec, usage, range(IK_NL_PHYS)))
        pinned_free = (ginfo, short)
        _pinned_place(exp_plan, pinned_ranked, max(0, ginfo[3] - fixed_mb - reserve_mb),
                      host_cap_mb=host_cap_mb, n_ring=n_ring)
        # Guarantee prefill chunks can never exceed n_ring disk-tier experts in any single layer
        n_disk_tot = int((exp_plan == 3).sum())
        if n_disk_tot > 0:
            max_disk_layer = int((exp_plan == 3).sum(axis=1).max())
            ring_eff = min(n_ring, n_disk_tot)
            if ring_eff < max_disk_layer:
                hc_maxb = max(1, ring_eff // 8)
                if maxb > hc_maxb:
                    engine._hostcap_maxb = hc_maxb
        engine.on_gpu.fill(2)
        slots_lbl = ("%d in-graph slots" % n_dcache) if slot_cache_on else ("%d DCACHE" % (n_dcache if has_nv else 0))
        cold_lbl = ("%d RAM + %d disk (cap %d MiB, ring %d)" % (
            int((exp_plan == 1).sum()), n_disk_tot, host_cap_mb, min(n_ring, n_disk_tot))) if n_disk_tot else "pinned cold"
        log("inkling2 gpu_pinned: GPU%d (%s, cc%d, %d MiB free), %d static + %s (%d MiB) + %s" % (
            dev_list[0], ginfo[1], ccs[0], ginfo[3], int((exp_plan == 2).sum()), slots_lbl, dcache_mb, cold_lbl))

    elif mode_name == "gpu_full":
        ginfo = max(gpus, key=lambda x: x[4])
        dev_list = [ginfo[0]]
        ccs = [ginfo[2]]
        c_mode = 1
        layer_dev = [0] * IK_NL_PHYS
        exp_plan.fill(2)
        engine.on_gpu.fill(2)
        log("inkling2 gpu_full: GPU%d (%s, cc%d, %d MiB), all %d experts in VRAM" % (
            dev_list[0], ginfo[1], ccs[0], ginfo[3], IK_NL_PHYS * IK_NE))

    else:
        return None

    route_budget = 0
    if (mode_name == "gpu_full_multi" and ccs == [35, 35] and not expert_shards
            and os.environ.get("KINDI_INKLING_PREFILL_WAVEFRONT") == "1"
            and os.environ.get("KINDI_INKLING_ATTN_PARALLEL") != "1"
            and os.environ.get("KINDI_INKLING_SWA_PREFILL_PEER") != "1"):
        route_budget = int(os.environ.get("KINDI_INKLING_WAVEFRONT_ROUTE_BPS", "0"))
        if not 0 <= route_budget <= 3000:
            raise ValueError("KINDI_INKLING_WAVEFRONT_ROUTE_BPS must be between 0 and 3000")
    dual_kepler = mode_name == "gpu_full_multi" and ccs == [35, 35] and not expert_shards
    kepler_e4m3 = (35 in ccs
                   and os.environ.get("KINDI_INKLING_KEPLER_E4M3_BITS", "1" if dual_kepler else "0") == "1")
    from . import inkling2_hip
    nvfp4_byte_perm = (not inkling2_hip.enabled() and any(cc >= 80 for cc in ccs)
                      and os.environ.get("KINDI_INKLING_NVFP4_BYTE_PERM", "0") == "1")
    lib, ptx_map = _compile_gpu(ccs, kepler_e4m3=kepler_e4m3, nvfp4_byte_perm=nvfp4_byte_perm)
    if kepler_e4m3:
        log("inkling2: Kepler NVFP4 scale conversion enabled")
    if nvfp4_byte_perm:
        log("inkling2: CUDA NVFP4 byte permutation enabled")
    n_dev = len(dev_list)
    c_devs = (ctypes.c_int * n_dev)(*dev_list)
    c_ldev = (ctypes.c_int * IK_NL_PHYS)(*layer_dev)
    c_exp = exp_plan.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    c_ptx = (ctypes.c_char_p * n_dev)(*(ptx_map[int(c)] for c in ccs))
    conv_ptr = engine.lib.ik_conv_hist_ptr() if hasattr(engine.lib, "ik_conv_hist_ptr") else None
    moe_fn = ctypes.cast(engine.lib.ik_cpu_moe_slots, ctypes.c_void_p)
    hooks = _IkGpuHooks()

    from . import inkling2_hip
    q4 = q4mv_modes(ccs, hip=inkling2_hip.enabled())
    lib.ik_gpu_set_q4mv(len(q4), (ctypes.c_int * len(q4))(*q4))
    if lib.ik_gpu_set_max_batch(int(maxb)) != 0:
        raise RuntimeError("ik_gpu_set_max_batch(%d) failed" % maxb)
    init = lambda: lib.ik_gpu_init(
        engine.model_path.encode("utf-8"),
        ctypes.c_size_t(spec.data_start),
        spec.g_offs, spec.g_tys,
        spec.l_offs, spec.l_tys,
        ctypes.c_int(engine.ctx), ctypes.c_int(c_mode),
        ctypes.c_int(n_dev), c_devs, c_ldev,
        c_exp, ctypes.c_int(n_dcache),
        ctypes.c_int(split_q), ctypes.c_int(split_k), ctypes.c_int(split_v),
        ctypes.c_int(split_g), ctypes.c_int(split_o), ctypes.c_int(split_head),
        ctypes.c_void_p(conv_ptr), moe_fn,
        c_ptx, ctypes.byref(hooks),
    )
    ctx_ptr = init()
    if not ctx_ptr and mode_name == "gpu_pinned":
        # the estimate fell short (the init frees what it allocated): keep fewer experts on the card, then none
        n_stat = int((exp_plan == 2).sum())
        while not ctx_ptr and n_stat:
            budget_mb = max(0, sum(eb for _, ip, e, eb in pinned_ranked if exp_plan[ip, e] == 2) // (1 << 20) - 2048)
            _pinned_place(exp_plan, pinned_ranked, budget_mb, host_cap_mb=host_cap_mb, n_ring=n_ring)
            n_new = int((exp_plan == 2).sum())
            log("inkling2 gpu_pinned: card memory ran short at start with %d experts on the card; retrying with %d" % (
                n_stat, n_new))
            n_stat = n_new
            ctx_ptr = init()
        if not ctx_ptr:
            ginfo, short = pinned_free
            raise RuntimeError(pinned_refusal(engine.ctx, ginfo, max(256, short + 256)))
    if not ctx_ptr:
        raise RuntimeError("ik_gpu_init failed for mode %s" % mode_name)
    if route_budget:
        lib.ik_gpu_set_route_mass_budget(ctx_ptr, route_budget)
    engine.lib.ik_set_gpu_hooks(ctypes.byref(hooks))
    _attach_fa(lib, ctx_ptr, dev_list, log)
    return _GpuHandle(lib, ctx_ptr, engine)


def _attach_fa(lib, ctx_ptr, dev_list, log):
    """prompt chunks (more than 8 tokens) read attention with the shared tiled kernel (kindi/pf_core, P1) on cards
    that run it (sm_75+); KINDI_INKLING_FA=0 keeps k_attn_table"""
    from . import inkling2_hip
    if inkling2_hip.enabled():
        # AMD: neither. The grouped experts are sm_80 tensor-core kernels (k_xtile_ink_*, empty on HIP), and pf_core
        # brings PyTorch's HIP runtime into a process whose Inkling host part links the system one
        return
    if os.environ.get("KINDI_INKLING_FA", "1") == "0":
        return
    try:
        from . import pf_core
        # the bias band on the tensor cores (k_fa_bh128, sm_80+; 12-02 3090: 11K read +4-5 %, gate 525/528);
        # KINDI_INKLING_FA_BTC=0: the fp32 per-score bias (k_fa_h128)
        btc = os.environ.get("KINDI_INKLING_FA_BTC", "1") != "0"
        on = []
        for i, dev in enumerate(dev_list):
            if not pf_core.attn_ok(dev, 128):
                continue
            use_b = btc and pf_core.bias_tc_ok(dev, 128)
            smem = pf_core.fa_smem(128, bias_tc=use_b)
            f = pf_core.kernel(dev, "k_fa_bh128" if use_b else "k_fa_h128", smem)
            if lib.ik_gpu_set_fa(ctx_ptr, i, ctypes.c_void_p(f), smem) == 0:
                on.append(dev)
        if on:
            log("Inkling: tiled prompt attention on GPU %s" % on)
    except Exception as e:  # noqa: BLE001 - the per-token attention still works
        log("Inkling: tiled prompt attention unavailable (%s); prompt chunks use k_attn_table" % e)
    if os.environ.get("KINDI_INKLING_XT", "1") == "0":
        return
    try:
        from . import pf_core, qx_gpu
        K = None
        on = []
        for i, dev in enumerate(dev_list):
            if pf_core.lib().cc(dev) < (8, 0):
                continue                                   # (the grouped int8 kernel is sm_80+)
            if K is None:
                K = qx_gpu.Kernels()
            fns = K._ctx(dev)
            srt = pf_core.kernel(dev, "k_moe_sort")
            # the NVFP4 experts on pf-cuda's integer-scale path (k_xtile_ink_nvfp4i, MODE 0; 12-02 3090: 11K read
            # 2,282 -> 2,353 tok/s, same tokens, gate 523 + 2 TIE); KINDI_INKLING_XT_I=0: k_xtile_ink_nvfp4 (MODE 4)
            nv = "k_xtile_ink_nvfp4" if os.environ.get("KINDI_INKLING_XT_I", "1") == "0" else "k_xtile_ink_nvfp4i"
            compact = nv == "k_xtile_ink_nvfp4i" and os.environ.get("KINDI_INKLING_XT_NV_COMPACT") == "1"
            if compact:
                nv = "k_xtile_ink_nvfp4i_compact"
            if lib.ik_gpu_set_xtile(ctx_ptr, i, ctypes.c_void_p(srt), fns[nv],
                                    fns["k_xtile_ink_q8"], fns["k_xtile_q5k"]) == 0:
                on.append(dev)
                if compact:
                    log("Inkling: compact NVFP4 expert tiles enabled on GPU %s" % dev)
        if on:
            log("Inkling: grouped tensor-core experts for prompt chunks on GPU %s" % on)
    except Exception as e:  # noqa: BLE001 - the per-expert kernels still work
        log("Inkling: grouped experts unavailable (%s); prompt chunks use the per-expert kernels" % e)
