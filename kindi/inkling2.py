"""Kindi engine for Thinking Machines Inkling-2-Mini (GGUF architecture inkling2_loop).

Provides unified CPU and GPU/heterogeneous execution across:
  - cpu          : AVX2/F16C (or portable SSE) host CPU engine with persistent thread pool
  - hetero_k420  : 2 GB Kepler/small GPU + CPU concurrent split (Loop-Core experts + dense + partial lm_head)
  - hybrid_multi : Multi-GPU (e.g. 2x Quadro K1200) + CPU cold experts with zero host duplicate
  - gpu_full_multi: Multi-GPU full-VRAM split holding 100% of weights across GPUs
  - gpu_pinned   : Single 6-12 GB card + zero-copy pinned host cold experts + dynamic LRU DCACHE
  - gpu_full     : Single card holding the full model in VRAM

Uses zero top-level CuPy dependency so CPU-only and prefill/host-init run without initializing CUDA until needed.
"""
import ctypes
import hashlib
import os
import platform
import subprocess
import sys
import time

import numpy as np

from .cores import physical_cores
from .gguf import GGUF
from .hostram import check as ram_check
from .moe import MoESpec, Usage, plan

IK_NL_PHYS = 24
IK_CORE_START = 6
IK_CORE_END = 18
IK_N_PASS = 3
IK_NL_VIRT = 48
IK_D = 2304
IK_QDIM = 3072
IK_GQADIM = 1024
IK_FF = 1152
IK_FF2 = 2304
IK_NE = 128
IK_NU = 8
IK_V_UNPAD = 200058
IK_MAXB = 4096   # tokens per forward call on the whole-GPU paths (= IK_MAXB of inkling2_gpu.cu): a prompt chunk of
                 # 4,096 gives each expert ~256 tokens (11K read on a 3090: 2,911 -> 3,123 tok/s vs 2,048 chunks)

TY_F32, TY_Q4_0, TY_Q8, TY_Q5K, TY_BF16, TY_NVFP4, TY_IQ2XXS_128, TY_IQ2XS_128 = 0, 2, 8, 13, 30, 40, 116, 117
_BLK_PARAMS = {
    TY_F32: (4, 1),
    TY_Q4_0: (18, 32),
    TY_Q8: (34, 32),
    TY_Q5K: (176, 256),
    TY_BF16: (2, 1),
    TY_NVFP4: (36, 64),
    TY_IQ2XXS_128: (34, 128),
    TY_IQ2XS_128: (38, 128),
}
GT_COUNT = 5
LT_COUNT = 42

HERE = os.path.dirname(os.path.abspath(__file__))

_GLOBAL_NAMES = (
    "token_embd.weight",
    "token_embd_norm.weight",
    "output.weight",
    "output_norm.weight",
    "output_res_query.weight",
)

_LAYER_SUFFIXES = (
    "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
    "attn_gate.weight", "attn_rel.weight", "attn_sink_proj.weight", "attn_q_clip.weight",
    "attn_rel_bias.weight", "attn_rel_clip.weight", "attn_k_conv.weight", "attn_v_conv.weight",
    "attn_post_conv.weight", "ffn_post_conv.weight", "attn_norm.weight",
    "attn_q_inp_norm.weight", "attn_k_inp_norm.weight", "attn_v_inp_norm.weight",
    "attn_k_conv_proj.weight", "attn_v_conv_proj.weight", "attn_res_query.weight",
    "ffn_res_query.weight", "ffn_norm.weight", "ffn_gate_inp.weight", "exp_probs_b.bias",
    "ffn_gate_up_exps.weight", "ffn_gate_up_exps.scale",
    "ffn_down_exps.weight", "ffn_down_exps.scale",
    "loop_msg_query.weight",
    "loop_q_ctrl_down.weight", "loop_q_ctrl_gain.weight", "loop_q_ctrl_forget.weight",
    "loop_k_ctrl_down.weight", "loop_k_ctrl_gain.weight", "loop_k_ctrl_forget.weight",
    "loop_v_ctrl_down.weight", "loop_v_ctrl_gain.weight", "loop_v_ctrl_forget.weight",
    "loop_ffn_ctrl_down.weight", "loop_ffn_ctrl_gain.weight", "loop_ffn_ctrl_forget.weight",
)


class _IkGpuHooks(ctypes.Structure):
    _fields_ = [
        ("ctx", ctypes.c_void_p),
        ("forward_step", ctypes.c_void_p),
        ("qkvg_start", ctypes.c_void_p),
        ("qkvg_wait", ctypes.c_void_p),
        ("o_start", ctypes.c_void_p),
        ("o_wait", ctypes.c_void_p),
        ("moe_start", ctypes.c_void_p),
        ("moe_wait", ctypes.c_void_p),
        ("head_start", ctypes.c_void_p),
        ("head_wait", ctypes.c_void_p),
        ("reset", ctypes.c_void_p),
        ("on_roll", ctypes.c_void_p),
        ("split_q", ctypes.c_int),
        ("split_k", ctypes.c_int),
        ("split_v", ctypes.c_int),
        ("split_g", ctypes.c_int),
        ("split_o", ctypes.c_int),
        ("split_head", ctypes.c_int),
    ]


def _cc():
    """the C compiler: $CC when set, clang on macOS (Xcode command line tools), else gcc"""
    return os.environ.get("CC") or ("clang" if sys.platform == "darwin" else "gcc")


def _arch_flag():
    """-march=native on x86; -mcpu=native on arm64 (Apple silicon, AArch64 Linux), which turns on NEON dotprod/fp16"""
    m = platform.machine().lower()
    return "-mcpu=native" if m in ("arm64", "aarch64") else "-march=native"


def _cpu_has_i8mm():
    """the CPU has the AArch64 int8 matrix multiply (SMMLA): macOS sysctl, else /proc/cpuinfo"""
    if sys.platform == "darwin":
        try:
            return subprocess.run(["sysctl", "-n", "hw.optional.arm.FEAT_I8MM"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                                  timeout=5).stdout.strip() == "1"
        except Exception:  # noqa: BLE001
            return False
    try:
        with open("/proc/cpuinfo") as f:
            return any(line.startswith("Features") and " i8mm" in line for line in f)
    except OSError:
        return False


def _extra_flags(cc, arch):
    """arm64 with i8mm whose compiler does not turn it on for -mcpu=native (Apple clang 16 on M2-M4 does not):
    add the target feature, so the SMMLA prompt kernels are built. [] elsewhere."""
    if arch != "-mcpu=native" or os.environ.get("KINDI_NO_I8MM") == "1" or not _cpu_has_i8mm():
        return []
    try:
        macros = subprocess.run([cc, arch, "-dM", "-E", "-x", "c", os.devnull], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                                timeout=30).stdout
    except Exception:  # noqa: BLE001
        return []
    if "__ARM_FEATURE_MATMUL_INT8" in macros:
        return []
    if "clang" in cc or "__clang__" in macros:
        return ["-Xclang", "-target-feature", "-Xclang", "+i8mm"]
    return []


def _compile_cpu(maxb=None):
    """maxb: the build's IK_MAXB (tokens per forward call; the whole-GPU modes read prompts in chunks of IK_MAXB),
    else the C default (512 on AArch64, 128 elsewhere)"""
    src_path = os.path.join(HERE, "inkling2_cpu.c")
    tbl_path = os.path.join(HERE, "inkling2_iq2_tables.h")
    src = open(src_path, "rb").read()
    tbl = open(tbl_path, "rb").read() if os.path.exists(tbl_path) else b""
    cc, arch = _cc(), _arch_flag()
    extra = _extra_flags(cc, arch) + (["-DIK_MAXB=%d" % int(maxb)] if maxb else [])
    h = hashlib.sha256(src + tbl + " ".join(extra).encode()).hexdigest()[:16]
    cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "kindi")
    os.makedirs(cache_dir, exist_ok=True)
    so_path = os.path.join(cache_dir, "inkling2_cpu_%s.so" % h)
    if not os.path.exists(so_path):
        tmp = so_path + ".tmp.%d" % os.getpid()
        cmd = [cc, "-O3", "-std=gnu11", arch] + extra + ["-Wall", "-Wextra",
               "-I" + HERE, "-shared", "-fPIC", src_path, "-o", tmp, "-pthread", "-lm", "-ldl"]
        subprocess.check_call(cmd)
        os.replace(tmp, so_path)
    lib = ctypes.CDLL(so_path)
    lib.ik_init.argtypes = [
        ctypes.c_char_p, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int),
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
    ]
    lib.ik_init.restype = ctypes.c_int
    lib.ik_set_gpu_hooks.argtypes = [ctypes.POINTER(_IkGpuHooks)]
    lib.ik_set_gpu_hooks.restype = None
    lib.ik_reset.argtypes = []
    lib.ik_reset.restype = None
    lib.ik_state_bytes.argtypes = []
    lib.ik_state_bytes.restype = ctypes.c_size_t
    lib.ik_snapshot.argtypes = [ctypes.c_void_p]
    lib.ik_snapshot.restype = None
    lib.ik_restore.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.ik_restore.restype = None
    lib.ik_get_profile.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_double)]
    lib.ik_get_profile.restype = None
    lib.ik_reset_timers.argtypes = []
    lib.ik_reset_timers.restype = None
    lib.ik_max_batch.argtypes = []
    lib.ik_max_batch.restype = ctypes.c_int
    lib.ik_n_threads.argtypes = []
    lib.ik_n_threads.restype = ctypes.c_int
    lib.ik_conv_hist_ptr.argtypes = []
    lib.ik_conv_hist_ptr.restype = ctypes.c_void_p
    lib.ik_forward.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int,
                               ctypes.POINTER(ctypes.c_float), ctypes.c_int]
    lib.ik_forward.restype = ctypes.c_int
    lib.ik_forward_greedy.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int,
                                      ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_float)]
    lib.ik_forward_greedy.restype = ctypes.c_int
    lib.ik_forward_greedy_batch.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int,
                                            ctypes.POINTER(ctypes.c_int)]
    lib.ik_forward_greedy_batch.restype = ctypes.c_int
    lib.ik_enable_conv_trace.argtypes = [ctypes.c_int]
    lib.ik_enable_conv_trace.restype = None
    lib.ik_rollback_conv.argtypes = [ctypes.c_int]
    lib.ik_rollback_conv.restype = None
    lib.ik_get_tok_embd_normed.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
    lib.ik_get_tok_embd_normed.restype = None
    lib.ik_head_argmax.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int)]
    lib.ik_head_argmax.restype = ctypes.c_int
    lib.ik_head_argmax_val.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
    lib.ik_head_argmax_val.restype = ctypes.c_int
    lib.ik_set_dspark_targets.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    lib.ik_set_dspark_targets.restype = None
    lib.ik_get_dspark_features.argtypes = []
    lib.ik_get_dspark_features.restype = ctypes.c_void_p
    lib.ik_get_tok_embd_ptr.argtypes = []
    lib.ik_get_tok_embd_ptr.restype = ctypes.c_void_p
    lib.ik_get_tok_norm_ptr.argtypes = []
    lib.ik_get_tok_norm_ptr.restype = ctypes.c_void_p
    lib.ik_get_output_head_ptr.argtypes = []
    lib.ik_get_output_head_ptr.restype = ctypes.c_void_p
    lib.ik_imatrix_start.argtypes = []
    lib.ik_imatrix_start.restype = None
    lib.ik_imatrix_stop_and_save.argtypes = [ctypes.c_char_p]
    lib.ik_imatrix_stop_and_save.restype = ctypes.c_int
    lib.ik_free.argtypes = []
    lib.ik_free.restype = None
    return lib


class Spec(object):
    """Inkling-2-Mini dimensions and tensor offset/type tables parsed from GGUF."""

    def __init__(self, g):
        kv = g.kv
        a = kv["general.architecture"]
        if a != "inkling2_loop":
            raise ValueError("expected inkling2_loop architecture, got %r" % a)
        self.n_layer = int(kv[a + ".block_count"])
        self.n_embd = int(kv[a + ".embedding_length"])
        self.ff = int(kv[a + ".expert_feed_forward_length"])
        self.n_exp = int(kv[a + ".expert_count"])
        self.n_used = int(kv[a + ".expert_used_count"])
        self.vocab_padded = int(kv[a + ".vocab_size"])
        self.vocab = int(kv[a + ".vocab_size_unpadded"])
        self.core_start = int(kv[a + ".loop.start"])
        self.core_end = int(kv[a + ".loop.end"])
        self.n_passes = int(kv[a + ".loop.count"])
        self.swa = int(kv[a + ".attention.sliding_window"])
        self.swa_pattern = [bool(x) for x in kv[a + ".attention.sliding_window_pattern"]]
        shape = (self.n_layer, self.n_embd, self.ff, self.n_exp, self.n_used, self.vocab,
                 self.core_start, self.core_end, self.n_passes, self.swa)
        expected = (IK_NL_PHYS, IK_D, IK_FF, IK_NE, IK_NU, IK_V_UNPAD,
                    IK_CORE_START, IK_CORE_END, IK_N_PASS, 1024)
        if shape != expected:
            raise ValueError("Inkling 2 Mini native kernels require dimensions %r, got %r" % (expected, shape))
        self.data_start = int(g.data_start)

        tmap = {nm: (ne, int(ty), int(off)) for nm, ne, ty, off in g.tensors}
        self.tmap = tmap
        self.g_offs = (ctypes.c_uint64 * GT_COUNT)()
        self.g_tys = (ctypes.c_int * GT_COUNT)()
        for i, nm in enumerate(_GLOBAL_NAMES):
            if nm in tmap:
                self.g_offs[i] = tmap[nm][2]
                self.g_tys[i] = tmap[nm][1]
            else:
                self.g_offs[i] = 0
                self.g_tys[i] = -1

        self.l_offs = (ctypes.c_uint64 * (self.n_layer * LT_COUNT))()
        self.l_tys = (ctypes.c_int * (self.n_layer * LT_COUNT))()
        for ip in range(self.n_layer):
            for j, suf in enumerate(_LAYER_SUFFIXES):
                nm = "blk.%d.%s" % (ip, suf)
                idx = ip * LT_COUNT + j
                if nm in tmap:
                    self.l_offs[idx] = tmap[nm][2]
                    self.l_tys[idx] = tmap[nm][1]
                else:
                    self.l_offs[idx] = 0
                    self.l_tys[idx] = -1

        self.expert_bytes = {}
        for ip in range(self.n_layer):
            gu_ty = int(self.l_tys[ip * LT_COUNT + 25])
            dn_ty = int(self.l_tys[ip * LT_COUNT + 27])
            g_bpe, g_blk = _BLK_PARAMS[gu_ty]
            d_bpe, d_blk = _BLK_PARAMS[dn_ty]
            gu_b = self.ff * 2 * (self.n_embd // g_blk) * g_bpe
            dn_b = self.n_embd * (self.ff // d_blk) * d_bpe
            self.expert_bytes[ip] = gu_b + dn_b

    def vram_weight_bytes(self):
        """Return exact GPU-resident model weight bytes (all tensors except CPU token_embd)."""
        tot = 0
        for nm, (ne, ty, _) in self.tmap.items():
            if nm in ("token_embd.weight", "token_embd_norm.weight"):
                continue
            elems = 1
            for d in ne:
                elems *= int(d)
            bpe, blk = _BLK_PARAMS[int(ty)]
            tot += (elems // blk) * bpe
        return tot


def _probe_gpus():
    """Return list of (index, name, cc_int, free_mb, total_mb) without top-level cupy import."""
    if os.environ.get("KINDI_DEVICE", "gpu").lower() == "cpu":
        return []
    if os.environ.get("KINDI_INKLING2_MODE", "").strip().lower() == "cpu":
        return []
    from . import inkling2_hip
    if inkling2_hip.enabled():         # AMD (ROCm): the HIP runtime through ctypes, no CuPy
        try:
            return [g[:5] for g in inkling2_hip.probe()]
        except Exception:
            return []
    try:
        import cupy as cp
        out = []
        cur = cp.cuda.runtime.getDevice()
        try:
            n = cp.cuda.runtime.getDeviceCount()
            for i in range(n):
                cp.cuda.Device(i).use()
                p = cp.cuda.runtime.getDeviceProperties(i)
                name = p["name"].decode() if isinstance(p["name"], bytes) else str(p["name"])
                cc = int(p["major"]) * 10 + int(p["minor"])
                fr, tot = cp.cuda.runtime.memGetInfo()
                out.append((i, name, cc, fr >> 20, tot >> 20))
        finally:
            cp.cuda.Device(cur).use()
        return out
    except Exception:
        return []


def _choose_mode(gpus, vram_mb=None):
    forced = os.environ.get("KINDI_INKLING2_MODE", "").strip().lower()
    if forced:
        return forced
    if not gpus:
        return "cpu"
    frees = sorted((g[3] for g in gpus), reverse=True)
    tots = sorted((g[4] for g in gpus), reverse=True)
    if vram_mb is not None:
        if frees[0] >= vram_mb + 450:
            return "gpu_full"
        if len(gpus) >= 2 and frees[0] >= vram_mb / 2.0 + 260 and frees[1] >= vram_mb / 2.0 + 260:
            return "gpu_full_multi"
    if tots[0] >= 18000:
        return "gpu_full"
    if len(gpus) >= 2 and tots[0] >= 3500 and tots[1] >= 3500 and (tots[0] + tots[1]) >= 6500:
        return "hybrid_multi"
    if tots[0] >= 6000:
        return "gpu_pinned"
    if tots[0] >= 1400:
        return "hetero_k420"
    return "cpu"


def _load_usage(spec):
    """Load inkling2-experts.json if present, else return loop-weighted synthetic usage prioritizing core [6..17]."""
    upath = os.path.join(HERE, "inkling2-experts.json")
    if os.path.exists(upath):
        return Usage.load(MoESpec(range(spec.n_layer), spec.n_exp, spec.n_used, spec.expert_bytes), upath)
    ms = MoESpec(range(spec.n_layer), spec.n_exp, spec.n_used, spec.expert_bytes)
    # Without profiled counts, prioritize Loop Core [6..17] (3x picks/tok vs 1x outside core)
    counts = {}
    for ip in range(spec.n_layer):
        w = 300 if IK_CORE_START <= ip < IK_CORE_END else 100
        counts[ip] = [w] * spec.n_exp
    return Usage(ms, counts=counts)


class Engine(object):
    def __init__(self, model_path, ctx=4096, device=None, log=print):
        self.model_path = os.path.abspath(model_path)
        self.ctx = max(512, int(ctx))
        self.log = log
        t0 = time.time()
        self.gguf = GGUF(self.model_path)
        self.spec = Spec(self.gguf)
        self.gpus = _probe_gpus()
        vram_mb = self.spec.vram_weight_bytes() / float(1 << 20)
        self.mode = _choose_mode(self.gpus, vram_mb)
        self.device = 0 if device is None else int(device)

        env_th = os.environ.get("KINDI_THREADS") or os.environ.get("OMP_NUM_THREADS")
        n_threads = int(env_th) if env_th else physical_cores()   # one thread per physical core (kindi.cores)
        self.n_threads = n_threads

        # the whole-GPU modes: tokens per prompt chunk sized to the card's free memory (and the context clamped to it)
        plan_pinned = self.mode == "gpu_pinned" and bool(os.environ.get("KINDI_INKLING_CHUNK"))
        self.maxb_plan = self._plan_chunk(vram_mb) if self.mode in ("gpu_full", "gpu_full_multi") or plan_pinned else None
        self.lib = _compile_cpu(self.maxb_plan)
        self.on_gpu = np.zeros((IK_NL_PHYS, IK_NE), dtype=np.uint8)
        self.gpu_ctx = None
        zero_copy_gpu_mem = 0

        # Placement policy when GPUs are active (GPU hooks attached below once inkling2_gpu is ready)
        if self.mode in ("gpu_full", "gpu_full_multi"):
            self.on_gpu.fill(2)
            zero_copy_gpu_mem = 1
            host_need = 2 << 30
        elif self.mode == "gpu_pinned":
            # GPU drives full forward with zero-copy pinned cold experts
            zero_copy_gpu_mem = 1
            host_need = 10 << 30
        elif self.mode == "hybrid_multi":
            zero_copy_gpu_mem = 1
            host_need = 2 << 30
        elif self.mode == "hetero_k420":
            host_need = 4 << 30
        else:
            host_need = 4 << 30

        # If GPU runtime module is unavailable in current env (e.g. non-GPU test), fall back cleanly to CPU
        gpu_mod = None
        if self.mode != "cpu":
            try:
                from . import inkling2_gpu as _ik_gpu
                gpu_mod = _ik_gpu
            except ImportError:
                gpu_mod = None
            if gpu_mod is None or not self.gpus:
                # no GPU library or no card found (e.g. cupy missing): a GPU placement with no card attached
                # crashed the CPU forward pass, so the whole model runs on the CPU instead
                if gpu_mod is not None:
                    log("Inkling-2: mode %s asked for, but no CUDA card was found (is cupy installed?); "
                        "running on the CPU" % self.mode)
                gpu_mod = None
                self.mode = "cpu"
                self.on_gpu.fill(0)
                zero_copy_gpu_mem = 0
                host_need = 4 << 30

        ram_check(host_need, "Inkling-2-Mini (%s)" % self.mode, log=log)

        rc = self.lib.ik_init(
            self.model_path.encode("utf-8"),
            ctypes.c_size_t(self.spec.data_start),
            self.spec.g_offs, self.spec.g_tys,
            self.spec.l_offs, self.spec.l_tys,
            ctypes.c_int(self.ctx),
            self.on_gpu.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_int(zero_copy_gpu_mem),
            ctypes.c_int(self.n_threads),
        )
        if rc != 0:
            raise RuntimeError("ik_init failed (%d)" % rc)

        if gpu_mod is not None:
            usage = _load_usage(self.spec)
            self.gpu_ctx = gpu_mod.attach(self, usage, log=log)

        self.pos = 0
        # tokens per forward call: the C build's IK_MAXB (512 on AArch64; the whole-GPU modes build it with 512), at
        # most what the GPU paths are sized for whenever a GPU takes part
        self.maxb = int(self.lib.ik_max_batch()) if self.gpu_ctx is None else min(IK_MAXB, int(self.lib.ik_max_batch()))
        self._state_sz = int(self.lib.ik_state_bytes())
        self.dspark = None
        self.dspark_path = None
        self.ds_gpu = None
        self._dspark_feat_buf = None
        self._embd_buf = (ctypes.c_float * IK_D)()
        self._is_full_gpu = (self.gpu_ctx is not None and self.mode not in ("cpu", "hetero_k420"))
        self._prompt_window_state = None
        prompt_window = os.environ.get("KINDI_INKLING_PRELAST_WINDOW", "auto")
        auto_window = self.mode == "gpu_full" and len(self.gpus) == 1 and self.gpus[0][2] == 86
        if self._is_full_gpu and (prompt_window == "1" or prompt_window == "auto" and auto_window):
            self._prompt_window_state = getattr(self.gpu_ctx.lib, "ik_gpu_prompt_window_state", None)
            if self._prompt_window_state is not None and log:
                log("Inkling: pre-last prompt checkpoint saves live sliding-window rows")
        self.log("loaded Inkling-2-Mini (%s, %d CPU threads, ctx %d) in %.1f s" % (
            self.mode, self.lib.ik_n_threads(), self.ctx, time.time() - t0))

    # the card memory a whole-GPU engine needs, in MiB (12-03 3090 measurements: an 11,323-token read at ctx 16,384 and
    # 4,096-token chunks peaked at 20,370 MiB without a drafter): per chunk token ~0.9 (activation buffers, the grouped
    # expert rows, the sliding-window ring slack of 40 layers, the drafter's feature rows), per context token 1/32 (the
    # 8 global layers' fp16 K/V), the rings' 1,024 base slots, the CUDA context and kernel modules, a drafter
    PLAN_PER_TOKEN_MB = 0.9
    PLAN_RESERVE_MB = 2000
    PLAN_DRAFTER_MB = 1000

    def _plan_chunk(self, vram_mb):
        """the largest prompt chunk (4,096 .. 128 tokens) that fits next to the weights, the context's K/V and a
        drafter on the card; when even 128 does not fit, the context shrinks. KINDI_INKLING_CHUNK forces a size."""
        forced = os.environ.get("KINDI_INKLING_CHUNK")
        if forced:
            return max(16, min(IK_MAXB, int(forced)))
        if not self.gpus:
            return IK_MAXB
        if self.mode == "gpu_full_multi":
            return 1024                  # (two cards share the weights; the split leaves less room per card)
        free = next((g[3] for g in self.gpus if g[0] == self.device), self.gpus[0][3])
        fixed = vram_mb + self.PLAN_RESERVE_MB + self.PLAN_DRAFTER_MB + 40 * 1024 * 4096 / float(1 << 20)
        for mb in (4096, 2048, 1024, 512, 256, 128):
            if mb > IK_MAXB:
                continue
            if fixed + mb * self.PLAN_PER_TOKEN_MB + self.ctx / 32.0 <= free:
                self.log("Inkling: prompt chunks of %d tokens (card %d MiB free, ctx %d)" % (mb, free, self.ctx))
                return mb
        room = free - fixed - 128 * self.PLAN_PER_TOKEN_MB
        ctx_fit = max(512, int(room * 32) // 1024 * 1024)
        if ctx_fit < self.ctx:
            self.log("Inkling: context %d does not fit next to the weights on this card (%d MiB free); using %d" % (
                self.ctx, free, ctx_fit))
            self.ctx = ctx_fit
        return 128

    def attach_dspark(self, gguf_path, threads=None):
        """Attach a CPU DSpark drafter (Q8_0, zero VRAM) to accelerate greedy decoding."""
        from .inkling2_dspark import DSparkDrafter
        if self.dspark is not None:
            try:
                self.dspark.close()
            except Exception:
                pass
            self.dspark = None
        thr = int(threads or self.n_threads)
        self.dspark = DSparkDrafter(gguf_path, max_ctx=max(self.ctx + 16, 4096), threads=thr)
        self.dspark_path = os.path.abspath(gguf_path)
        self._dspark_feat_buf = np.empty((IK_MAXB, 4, IK_D), dtype=np.float32)
        self.log("attached DSpark drafter %s (%d CPU threads, layers=%s, block=%d)" % (
            os.path.basename(self.dspark_path), thr, self.dspark.target_layers, self.dspark.block_size))
        return self.dspark

    def reset(self):
        self.lib.ik_reset()
        self.pos = 0

    @property
    def edit_prefix(self):
        if not self._plain_kepler_pair():
            return False
        mode = os.environ.get("KINDI_INKLING_EDIT_PREFIX", "auto")
        return mode == "1" or (mode == "auto" and self._edit_wavefront_available())

    def _plain_kepler_pair(self):
        return (self._is_full_gpu and self.mode == "gpu_full_multi" and self.ds_gpu is None
                and len(self.gpus) == 2 and all(g[2] == 35 for g in self.gpus))

    def _wavefront_tail_enabled(self):
        mode = os.environ.get("KINDI_INKLING_PREFILL_PIPE_TAIL", "auto")
        return mode == "1" or (mode == "auto" and self._plain_kepler_pair())

    def _edit_wavefront_available(self):
        return (os.environ.get("KINDI_INKLING_EDIT_WAVEFRONT", "1") == "1"
                and os.environ.get("KINDI_INKLING_PREFILL_WAVEFRONT") == "1"
                and self._wavefront_tail_enabled()
                and getattr(self.gpu_ctx.lib, "ik_gpu_prefill_wavefront_checkpoint", None) is not None)

    def snapshot(self, slot=None):
        """the state at the current position that the positions alone do not give back (the short-conv history and
        the sliding-window KV rings); restore() goes back to it after later tokens. On a card that runs the whole
        forward pass the copy is kept by the GPU library (one copy: a new snapshot replaces it)."""
        if slot == "early" and self.edit_prefix:
            return self.park(rings_only=True), self.pos
        if self._is_full_gpu:
            gpu = self.gpu_ctx
            if self._prompt_window_state is not None:
                status = self._prompt_window_state(gpu.ctx_ptr, self.pos, 1)
            else:
                status = gpu.lib.ik_gpu_save_state(gpu.ctx_ptr)
            if status != 0:
                raise RuntimeError("Inkling-2: the state copy failed")
            if getattr(self, "ds_gpu", None) is not None:
                self.gpu_ctx.lib.ik_gpu_ds_state(self.gpu_ctx.ctx_ptr, 1)   # (the draft head's rings too)
            return None, self.pos
        buf = (ctypes.c_uint8 * self._state_sz)()
        self.lib.ik_snapshot(buf)
        return bytes(buf), self.pos

    def restore(self, snap):
        state, pos = snap
        if isinstance(state, np.ndarray):
            self.unpark(state, pos, rings_only=True)
        elif self._is_full_gpu:
            gpu = self.gpu_ctx
            if self._prompt_window_state is not None:
                status = self._prompt_window_state(gpu.ctx_ptr, int(pos), 0)
            else:
                status = gpu.lib.ik_gpu_load_state(gpu.ctx_ptr)
            if status != 0:
                raise RuntimeError("Inkling-2: no state copy to restore")
            if getattr(self, "ds_gpu", None) is not None:
                self.gpu_ctx.lib.ik_gpu_ds_state(self.gpu_ctx.ctx_ptr, 0)
        else:
            buf = ctypes.create_string_buffer(state, self._state_sz)
            self.lib.ik_restore(buf, ctypes.c_int(pos))
        self.pos = int(pos)

    def repeat_checkpoint_available(self, *, automatic=False):
        from . import inkling2_hip
        if inkling2_hip.enabled() or not self._is_full_gpu or not hasattr(self.gpu_ctx.lib, "ik_gpu_repeat_state"):
            return False
        single_cuda = len(self.gpus) == 1 and self.gpus[0][2] >= 80
        if automatic:
            return (single_cuda and self.gpus[0][2] == 86 and self.mode == "gpu_full" and self.ctx <= 12288)
        return single_cuda or self._plain_kepler_pair()

    def repeat_checkpoint(self, pos, save):
        if self.gpu_ctx.lib.ik_gpu_repeat_state(self.gpu_ctx.ctx_ptr, pos, int(save)) != 0:
            return False
        if not save:
            self.pos = pos
        return True

    # ---- parked conversations (inkling2_gen.InklingBackend keeps several): the state in a host buffer, and back
    def can_park(self):
        return bool(self._is_full_gpu)

    def park_bytes(self, pos, rings_only=False):
        return int(self.gpu_ctx.lib.ik_gpu_park_bytes(self.gpu_ctx.ctx_ptr, int(pos), int(bool(rings_only))))

    def park(self, pos=None, rings_only=False):
        """-> a numpy buffer with the whole state at position pos (default: now): short-conv history, sliding-window
        rings and the global-attention K/V rows 0 .. pos - 1 (not with rings_only)"""
        pos = self.pos if pos is None else int(pos)
        buf = np.empty(self.park_bytes(pos, rings_only), dtype=np.uint8)
        if self.gpu_ctx.lib.ik_gpu_park(self.gpu_ctx.ctx_ptr, buf.ctypes.data, pos, int(bool(rings_only))) != 0:
            raise RuntimeError("Inkling-2: the state could not be copied to the host")
        return buf

    def unpark(self, buf, pos, rings_only=False):
        """put a park() buffer back; the engine is then at position pos"""
        if self.gpu_ctx.lib.ik_gpu_unpark(self.gpu_ctx.ctx_ptr, buf.ctypes.data, int(pos), int(bool(rings_only))) != 0:
            raise RuntimeError("Inkling-2: the state could not be copied back to the card")
        self.pos = int(pos)

    def prepare_decode_peer(self):
        """Stage the stable KV prefix for two-card decode when enabled."""
        if not self._is_full_gpu or self.pos < 49152:
            return 0
        return self.gpu_ctx.lib.ik_gpu_prepare_decode_peer(self.gpu_ctx.ctx_ptr, self.pos)

    def prefill_checkpoint(self, ids, pos=None, progress=None):
        """Advance to a complete prompt chunk boundary before saving an editing checkpoint."""
        self.prefill(ids, pos, progress=progress, _prefix_only=True)

    def prefill_with_checkpoint(self, ids, start, prefix, progress=None):
        """Read the prompt and return its earlier edit snapshot, using one wavefront when supported."""
        if start == 0 and self.edit_prefix and self._edit_wavefront_available():
            self.reset()
            state = np.empty(self.park_bytes(prefix, rings_only=True), dtype=np.uint8)
            try:
                count = self.gpu_ctx.prefill_wavefront(ids, self.maxb, progress,
                                                       checkpoint=state, checkpoint_pos=prefix)
            except BaseException:
                self.reset()
                raise
            if count:
                self.pos = count
                self.prepare_decode_peer()
                self.log("Inkling: saved the %d-token edit checkpoint during wavefront prefill" % prefix)
                return state, prefix
        if os.environ.get("KINDI_INKLING_EDIT_PREFIX", "auto") != "1":
            self.prefill(ids, start, progress=progress)
            return None
        self.prefill_checkpoint(ids[:prefix], start, progress)
        state = self.snapshot("early")
        tail_progress = (lambda n: progress(prefix + n)) if progress is not None else None
        self.prefill(ids[prefix:], start + prefix, progress=tail_progress)
        return state

    def prefill(self, ids, pos=None, return_gap=False, progress=None, *, _prefix_only=False):
        if pos is not None and pos != self.pos:
            self.pos = int(pos)
        n = len(ids)
        assert self.pos + n <= self.ctx, "prompt exceeds ctx %d" % self.ctx
        out_tok = ctypes.c_int()
        out_gap = ctypes.c_float()
        c0 = 0
        if self.pos == 0 and self.mode == "gpu_full_multi" and os.environ.get("KINDI_INKLING_PREFILL_WAVEFRONT") == "1":
            wavefront = getattr(self.gpu_ctx, "prefill_wavefront", None)
            if wavefront is not None and (n > 3 * self.maxb or _prefix_only and n == 3 * self.maxb):
                self.reset()

                def report(done):
                    self.pos = done
                    progress(done)

                try:
                    callback = report if progress is not None else None
                    if _prefix_only:
                        c0 = wavefront(ids, self.maxb, callback, full_blocks=True)
                    elif self._wavefront_tail_enabled():
                        c0 = wavefront(ids, self.maxb, callback, out_tok, out_gap)
                    else:
                        c0 = wavefront(ids, self.maxb, callback)
                except BaseException:
                    self.reset()
                    raise
                self.pos = c0
        while c0 < n:
            part = ids[c0:c0 + self.maxb]
            T = len(part)
            arr = (ctypes.c_int * T)(*[int(x) for x in part])
            last = (c0 + T == n)
            if last and not _prefix_only:
                rc = self.lib.ik_forward_greedy(arr, T, self.pos, ctypes.byref(out_tok), ctypes.byref(out_gap))
            else:
                rc = self.lib.ik_forward(arr, T, self.pos, None, 0)
            if rc != 0:
                raise RuntimeError("ik_forward failed (%d)" % rc)
            self.pos += T
            c0 += T
            if progress is not None:
                progress(c0)                       # tokens of ids read so far (/health)
        self.prepare_decode_peer()
        if return_gap:
            return int(out_tok.value), float(out_gap.value)
        return int(out_tok.value)

    def step(self, tok, return_gap=False):
        assert self.pos < self.ctx, "context full (%d)" % self.ctx
        arr = (ctypes.c_int * 1)(int(tok))
        out_tok = ctypes.c_int()
        out_gap = ctypes.c_float()
        rc = self.lib.ik_forward_greedy(arr, 1, self.pos, ctypes.byref(out_tok), ctypes.byref(out_gap))
        if rc != 0:
            raise RuntimeError("ik_forward_greedy failed (%d)" % rc)
        self.pos += 1
        if return_gap:
            return int(out_tok.value), float(out_gap.value)
        return int(out_tok.value)

    def forward_logits(self, ids, pos=None):
        """Run forward on ids[0..T-1] returning float32 numpy array [T, vocab]."""
        if pos is not None:
            self.pos = int(pos)
        T = len(ids)
        out = np.empty((T, IK_V_UNPAD), dtype=np.float32)
        c0 = 0
        while c0 < T:
            part = ids[c0:c0 + self.maxb]
            tlen = len(part)
            arr = (ctypes.c_int * tlen)(*[int(x) for x in part])
            lptr = out[c0:c0 + tlen].ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            rc = self.lib.ik_forward(arr, tlen, self.pos, lptr, 1)
            if rc != 0:
                raise RuntimeError("ik_forward logits failed (%d)" % rc)
            self.pos += tlen
            c0 += tlen
        return out

    def generate(self, ids, max_new, stop=(), return_gaps=False):
        self.reset()
        nxt, gap = self.prefill(ids, pos=0, return_gap=True)
        out, gaps = [], []
        stop_set = set(stop)
        for _ in range(max_new):
            out.append(nxt)
            gaps.append(gap)
            if nxt in stop_set or len(out) >= max_new or self.pos >= self.ctx:
                break
            nxt, gap = self.step(nxt, return_gap=True)
        return (out, gaps) if return_gaps else out

    def generate_dspark(self, ids, max_new, stop=(), return_stats=False):
        """Experimental greedy speculative generation using the DSpark drafter."""
        empty_stats = {"passes": 0, "drafted": 0, "accepted": 0, "mean_step": 0.0, "accept_rate": 0.0}
        if self.dspark is None:
            out = self.generate(ids, max_new, stop=stop)
            return (out, empty_stats) if return_stats else out
        if max_new <= 0:
            return ([], empty_stats) if return_stats else []

        from .inkling2_dspark import DS_HEAD_ARGMAX_CB
        self.reset()
        self.dspark.reset()
        stop_set = set(stop)
        n = len(ids)
        assert n <= self.ctx, "prompt exceeds ctx %d" % self.ctx

        tids = (ctypes.c_int * 4)(*[int(x) for x in self.dspark.target_layers])
        if self._is_full_gpu:
            g_lib = self.gpu_ctx.lib
            g_ctx = self.gpu_ctx.ctx_ptr
            if self._dspark_feat_buf is None:
                self._dspark_feat_buf = np.empty((IK_MAXB, 4, IK_D), dtype=np.float32)
            feat_ptr = int(self._dspark_feat_buf.ctypes.data)
            g_lib.ik_gpu_set_dspark_targets(g_ctx, 4, tids, ctypes.c_void_p(feat_ptr))
            head_cb = ctypes.cast(g_lib.ik_gpu_head_argmax_val, DS_HEAD_ARGMAX_CB)
            head_user = g_ctx
        else:
            self.lib.ik_set_dspark_targets(4, tids)
            feat_ptr = int(self.lib.ik_get_dspark_features())
            head_cb = ctypes.cast(self.lib.ik_head_argmax_val, DS_HEAD_ARGMAX_CB)
            head_user = 0

        out = []
        passes = 0
        drafted_tot = 0
        accepted_tot = 0
        emitted_tot = 0

        try:
            out_tok = ctypes.c_int()
            out_gap = ctypes.c_float()
            c0 = 0
            while c0 < n:
                part = ids[c0:c0 + self.maxb]
                T = len(part)
                p0 = self.pos
                arr = (ctypes.c_int * T)(*[int(x) for x in part])
                if c0 + T == n:
                    rc = self.lib.ik_forward_greedy(arr, T, p0, ctypes.byref(out_tok), ctypes.byref(out_gap))
                else:
                    rc = self.lib.ik_forward(arr, T, p0, None, 0)
                if rc != 0:
                    raise RuntimeError("dspark prefill failed (%d)" % rc)
                self.dspark.inject(p0, T, feat_ptr)
                self.pos += T
                c0 += T

            anchor = int(out_tok.value)
            out.append(anchor)
            if anchor not in stop_set and len(out) < max_new and self.pos < self.ctx:
                if self._is_full_gpu:
                    g_lib.ik_gpu_enable_conv_trace(g_ctx, 1)
                else:
                    self.lib.ik_enable_conv_trace(1)

                bsz = int(self.dspark.block_size)
                in_arr = (ctypes.c_int * bsz)()
                out_arr = (ctypes.c_int * bsz)()

                while len(out) < max_new and self.pos < self.ctx:
                    remain = max_new - len(out)
                    ctx_room = self.ctx - self.pos
                    if remain == 1 or ctx_room < 2:
                        nxt = self.step(anchor)
                        out.append(nxt)
                        break

                    n_draft = min(bsz - 1, ctx_room - 1, remain - 1)
                    self.lib.ik_get_tok_embd_normed(int(anchor), self._embd_buf)
                    drafts = self.dspark.draft(
                        anchor, self.pos, n_draft, ctypes.addressof(self._embd_buf), head_cb, head_user,
                    )

                    T = 1 + n_draft
                    in_arr[0] = int(anchor)
                    for i in range(n_draft):
                        in_arr[i + 1] = int(drafts[i])

                    pos0 = self.pos
                    if self._is_full_gpu:
                        rc = g_lib.ik_gpu_forward_greedy_batch(g_ctx, T, pos0, in_arr, out_arr)
                    else:
                        rc = self.lib.ik_forward_greedy_batch(in_arr, T, pos0, out_arr)
                    if rc != 0:
                        raise RuntimeError("dspark verify forward failed (%d)" % rc)

                    m = n_draft
                    for i in range(n_draft):
                        if int(out_arr[i]) != int(drafts[i]):
                            m = i
                            break
                    k_acc = m + 1

                    if self._is_full_gpu:
                        g_lib.ik_gpu_rollback_conv(g_ctx, k_acc)
                    else:
                        self.lib.ik_rollback_conv(k_acc)

                    self.dspark.inject(pos0, k_acc, feat_ptr)
                    self.pos = pos0 + k_acc
                    anchor = int(out_arr[m])

                    passes += 1
                    drafted_tot += n_draft
                    accepted_tot += m
                    emitted_tot += k_acc

                    hit_stop = False
                    for i in range(k_acc):
                        tk = int(out_arr[i])
                        out.append(tk)
                        if tk in stop_set or len(out) >= max_new:
                            hit_stop = True
                            break
                    if hit_stop:
                        break
        finally:
            if self._is_full_gpu:
                self.gpu_ctx.lib.ik_gpu_enable_conv_trace(self.gpu_ctx.ctx_ptr, 0)
                self.gpu_ctx.lib.ik_gpu_set_dspark_targets(self.gpu_ctx.ctx_ptr, 0, None, None)
            else:
                self.lib.ik_enable_conv_trace(0)
                self.lib.ik_set_dspark_targets(0, None)

        stats = {
            "passes": passes,
            "drafted": drafted_tot,
            "accepted": accepted_tot,
            "mean_step": (emitted_tot / float(passes)) if passes else 0.0,
            "accept_rate": (accepted_tot / float(drafted_tot)) if drafted_tot else 0.0,
        }
        return (out, stats) if return_stats else out

    # ---- DSpark drafting on the GPU (k09-inkling): the official draft head next to the model on one card
    def _tok_embd(self, tok, out):
        """the embedding of tok as the drafter reads it, into the float buffer out: the target's normed input
        embedding (default) or, with KINDI_DF2_EMBED=raw, the token_embd row alone"""
        mode = getattr(self, "_df2_embed", "normed")
        if mode == "normed":
            self.lib.ik_get_tok_embd_normed(int(tok), out)
            return
        ne, ty, off = self.spec.tmap["token_embd.weight"]
        nb = IK_D // 32
        row = np.frombuffer(self._gguf_mm(), dtype=np.uint8, count=nb * 34, offset=self.spec.data_start + off + int(tok) * nb * 34)
        blk = row.reshape(nb, 34)
        d = blk[:, :2].copy().view(np.float16).astype(np.float32)
        q = blk[:, 2:].view(np.int8).astype(np.float32)
        v = (q * d).reshape(-1).astype(np.float32)
        if mode == "unit":                       # (measurement: the raw row at unit rms, no norm weight)
            v = (v / np.sqrt(np.mean(v * v) + 1e-6)).astype(np.float32)
        elif mode.startswith("x"):               # (measurement: the raw row times a constant, e.g. x48)
            v = (v * float(mode[1:])).astype(np.float32)
        ctypes.memmove(ctypes.addressof(out), v.ctypes.data, IK_D * 4)

    def _gguf_mm(self):
        if getattr(self, "_mm", None) is None:
            import mmap
            self._mm_f = open(self.model_path, "rb")
            self._mm = mmap.mmap(self._mm_f.fileno(), 0, access=mmap.ACCESS_READ)
        return self._mm

    def attach_dspark_gpu(self, gguf_path):
        """Load a GGUF DSpark head for whole-GPU execution, including layer splits."""
        from .inkling2_dspark import DSparkDrafter
        if self.mode not in ("gpu_full", "gpu_full_multi") or self.gpu_ctx is None:
            raise RuntimeError("the GPU drafter needs whole-GPU execution (got %s)" % self.mode)
        if os.path.isdir(gguf_path):
            if self.mode != "gpu_full":
                raise RuntimeError("the DFlash 2 drafter needs mode gpu_full")
            return self._attach_df2(gguf_path)
        dr = DSparkDrafter(gguf_path, max_ctx=self.ctx + 16, cpu=False)
        try:
            g = self.gpu_ctx
            rc = g.lib.ik_gpu_ds_init(g.ctx_ptr, ctypes.byref(dr.spec), int(self.ctx + 16))
            layers, block = list(dr.target_layers), int(dr.block_size)
        finally:
            dr.close()
        if rc != 0:
            raise RuntimeError("ik_gpu_ds_init failed (%d)" % rc)
        self.ds_gpu = {"path": os.path.abspath(gguf_path), "layers": layers, "block": block}
        self._ds_tids = (ctypes.c_int * 4)(*layers)
        self._ds_in = (ctypes.c_int * IK_MAXB)()
        self._ds_out = (ctypes.c_int * IK_MAXB)()
        self._ds_drafts = (ctypes.c_int * 8)()
        self.log("DSpark drafter on the GPU (%s, block %d, taps %s)" % (os.path.basename(gguf_path), block, layers))

    def _attach_df2(self, folder):
        from .inkling2_df2 import DFlash2
        g = self.gpu_ctx
        t0 = time.time()
        dr = DFlash2(folder)
        try:
            rc = g.lib.ik_gpu_df2_init(g.ctx_ptr, ctypes.byref(dr.spec), int(self.ctx + 16))
            layers, block, mask_tok = list(dr.target_layers), int(dr.block), int(dr.mask_token)
            scm = dr.softcap_mode
        finally:
            dr.close()
        if rc != 0:
            raise RuntimeError("ik_gpu_df2_init failed (%d)" % rc)
        # the drafter's input embeddings: the target's normed embeddings (default); raw / unit / x<scale> for
        # measurement (KINDI_DF2_EMBED)
        self._df2_embed = os.environ.get("KINDI_DF2_EMBED", "normed").strip().lower()
        # a tap id L is the input of virtual layer L here (L = 48: the final normed state); KINDI_DF2_TAPS overrides
        # the drafter's own list (measurement only)
        env_taps = os.environ.get("KINDI_DF2_TAPS", "").strip()
        if env_taps:
            layers = [int(x) for x in env_taps.split(",")]
        m = (ctypes.c_float * IK_D)()
        self._tok_embd(mask_tok, m)
        g.lib.ik_gpu_df2_set_mask(g.ctx_ptr, m)
        self.ds_gpu = {"path": os.path.abspath(folder), "layers": layers, "block": block, "kind": "dflash2"}
        self._ds_tids = (ctypes.c_int * 4)(*layers)
        self._ds_in = (ctypes.c_int * IK_MAXB)()
        self._ds_out = (ctypes.c_int * IK_MAXB)()
        self._ds_drafts = (ctypes.c_int * 8)()
        self.log("DFlash 2 drafter on the GPU (%s, block %d, taps %s, %s embeddings, softcap %s the selector) in %.1f s" % (
            os.path.basename(folder.rstrip("/")), block, layers, self._df2_embed, scm,
            time.time() - t0))

    def _ds_taps(self, on):
        g = self.gpu_ctx
        if on:
            g.lib.ik_gpu_set_dspark_targets(g.ctx_ptr, 4, self._ds_tids, None)
        else:
            g.lib.ik_gpu_set_dspark_targets(g.ctx_ptr, 0, None, None)
        g.lib.ik_gpu_ds_tap(g.ctx_ptr, 1 if on else 0)

    def ds_prefill(self, ids, pos=None, progress=None):
        """prefill that also fills the drafter's cache; returns the greedy next token"""
        g = self.gpu_ctx
        if pos is not None:
            self.pos = int(pos)
        n = len(ids)
        assert self.pos + n <= self.ctx, "prompt exceeds ctx %d" % self.ctx
        out_tok, out_gap = ctypes.c_int(), ctypes.c_float()
        self._ds_taps(True)
        try:
            c0 = 0
            while c0 < n:
                part = ids[c0:c0 + self.maxb]
                T = len(part)
                arr = (ctypes.c_int * T)(*[int(x) for x in part])
                if c0 + T == n:
                    rc = self.lib.ik_forward_greedy(arr, T, self.pos, ctypes.byref(out_tok), ctypes.byref(out_gap))
                else:
                    rc = self.lib.ik_forward(arr, T, self.pos, None, 0)
                if rc != 0:
                    raise RuntimeError("ik_forward failed (%d)" % rc)
                if g.lib.ik_gpu_ds_inject(g.ctx_ptr, self.pos, T) != 0:
                    raise RuntimeError("ik_gpu_ds_inject failed")
                self.pos += T
                c0 += T
                if progress is not None:
                    progress(c0)
        finally:
            self._ds_taps(False)
        self.prepare_decode_peer()
        return int(out_tok.value)

    def ds_tokens(self, anchor, max_new, k=7, stats=None, fed=None):
        """greedy speculative decoding as a generator: yields anchor (the chosen token for self.pos), then each
        verified token, the same tokens as step() one at a time, up to max_new. fed (a list) gets the tokens whose
        K/V the engine holds, in order. Closing the generator early is safe."""
        g, c = self.gpu_ctx.lib, self.gpu_ctx.ctx_ptr
        st = stats if stats is not None else {}
        for key in ("passes", "drafted", "accepted", "draft_s", "verify_s"):
            st.setdefault(key, 0)
        fed = fed if fed is not None else []
        k = max(1, min(int(k), self.ds_gpu["block"] - 1))
        # adaptive draft length (DFlash 2): verify the drafts up to the first position whose selector margin is below
        # KINDI_DF2_ADAPT (default 4; 0 = fixed k), at least KINDI_DF2_KMIN (default 2) of the whole block of 7.
        # 12-03 3090 (k=3 base): code 137 -> 142, prose 123 -> 128, code8k 107 -> 116 tok/s
        adapt = float(os.environ.get("KINDI_DF2_ADAPT", "4") or 0) if self.ds_gpu.get("kind") == "dflash2" else 0.0
        kmin = int(os.environ.get("KINDI_DF2_KMIN", "2") or 0) or k
        if adapt > 0 and not hasattr(self, "_ds_marg"):
            self._ds_marg = (ctypes.c_float * 8)()
        n_out = 1
        yield int(anchor)
        self._ds_taps(True)
        g.ik_gpu_enable_conv_trace(c, 1)
        try:
            while n_out < max_new and self.pos < self.ctx:
                remain, room = max_new - n_out, self.ctx - self.pos
                nd = min(k, room - 1, remain - 1)
                pos0 = self.pos
                t0 = time.perf_counter()
                if nd >= 1:
                    self._tok_embd(int(anchor), self._embd_buf)
                    if adapt > 0:                          # (draft the whole block, verify only the confident prefix)
                        nd = min(self.ds_gpu["block"] - 1, room - 1, remain - 1)
                    nd = g.ik_gpu_ds_draft(c, int(anchor), pos0, nd, ctypes.addressof(self._embd_buf), self._ds_drafts)
                    if nd < 0:
                        raise RuntimeError("ik_gpu_ds_draft failed (%d)" % nd)
                    if adapt > 0 and nd > 1:
                        g.ik_gpu_df2_margins(c, ctypes.addressof(self._ds_marg), nd)
                        n_ok = 0
                        while n_ok < nd and self._ds_marg[n_ok] >= adapt:
                            n_ok += 1
                        nd = max(min(kmin, nd), n_ok)
                t1 = time.perf_counter()
                T = 1 + max(nd, 0)
                self._ds_in[0] = int(anchor)
                for i in range(T - 1):
                    self._ds_in[i + 1] = self._ds_drafts[i]
                if g.ik_gpu_forward_greedy_batch(c, T, pos0, self._ds_in, self._ds_out) != 0:
                    raise RuntimeError("verify forward failed")
                m = T - 1
                for i in range(T - 1):
                    if self._ds_out[i] != self._ds_in[i + 1]:
                        m = i
                        break
                acc = m + 1
                g.ik_gpu_rollback_conv(c, acc)
                if g.ik_gpu_ds_inject(c, pos0, acc) != 0:
                    raise RuntimeError("ik_gpu_ds_inject failed")
                st["verify_s"] += time.perf_counter() - t1
                st["draft_s"] += t1 - t0
                st["passes"] += 1
                st["drafted"] += T - 1
                st["accepted"] += m
                self.pos = pos0 + acc
                fed.extend(int(self._ds_in[i]) for i in range(acc))
                anchor = int(self._ds_out[m])
                outs = [int(self._ds_out[i]) for i in range(acc)]
                for tk in outs:
                    if n_out >= max_new:
                        break
                    n_out += 1
                    yield tk
        finally:
            g.ik_gpu_enable_conv_trace(c, 0)
            self._ds_taps(False)

    def ds_decode(self, anchor, max_new, stop=(), k=7, stats=None, emit=None):
        """the tokens of ds_tokens as a list (anchor first), ending at a stop token or when emit(tok) is True"""
        stop_set = set(stop)
        out = []
        it = self.ds_tokens(anchor, max_new, k=k, stats=stats)
        try:
            for tk in it:
                out.append(tk)
                if (emit is not None and emit(tk)) or tk in stop_set:
                    break
        finally:
            it.close()
        return out

    def generate_spec_gpu(self, ids, max_new, stop=(), k=7, return_stats=False):
        """greedy generation with the GPU drafter; the same tokens as generate()"""
        self.reset()
        st = {}
        first = self.ds_prefill(ids, 0)
        out = self.ds_decode(first, max_new, stop=stop, k=k, stats=st)
        return (out, st) if return_stats else out

    def profile(self, reset=False):
        cnt = np.zeros((IK_NL_PHYS, IK_NE), dtype=np.uint64)
        tm = (ctypes.c_double * 6)()
        self.lib.ik_get_profile(cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), tm)
        d = {"emb": tm[0], "attn": tm[1], "dense": tm[2], "moe": tm[3], "head": tm[4], "total": tm[5]}
        if reset:
            self.lib.ik_reset_timers()
        return cnt, d

    def save_usage(self, out_path):
        cnt, _ = self.profile()
        ms = MoESpec(range(self.spec.n_layer), self.spec.n_exp, self.spec.n_used, self.spec.expert_bytes)
        counts = {ip: [int(x) for x in cnt[ip]] for ip in range(self.spec.n_layer)}
        u = Usage(ms, counts=counts)
        u.save(out_path)
        return u

    def close(self):
        if getattr(self, "ds_gpu", None) is not None and self.gpu_ctx is not None:
            try:
                if self.ds_gpu.get("kind") == "dflash2":
                    self.gpu_ctx.lib.ik_gpu_df2_free(self.gpu_ctx.ctx_ptr)
                else:
                    self.gpu_ctx.lib.ik_gpu_ds_free(self.gpu_ctx.ctx_ptr)
            except Exception:
                pass
            self.ds_gpu = None
        if getattr(self, "dspark", None) is not None:
            try:
                self.dspark.close()
            except Exception:
                pass
            self.dspark = None
        if self.gpu_ctx is not None:
            try:
                self.gpu_ctx.close()
            except Exception:
                pass
            self.gpu_ctx = None
        if self.lib is not None:
            self.lib.ik_free()
            self.lib = None
