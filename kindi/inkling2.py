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
import shutil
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
IK_MAXB = 128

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
    # the shipped files' own formats (decoded by kindi/inkling2_deq.h, verified against gguf.quants)
    1: (2, 1),        # F16
    6: (22, 32),      # Q5_0
    12: (144, 256),   # Q4_K
    14: (210, 256),   # Q6_K
    16: (66, 256),    # IQ2_XXS
    17: (74, 256),    # IQ2_XS
    18: (98, 256),    # IQ3_XXS
    19: (50, 256),    # IQ1_S
    20: (18, 32),     # IQ4_NL
    21: (110, 256),   # IQ3_S
    22: (82, 256),    # IQ2_S
    23: (136, 256),   # IQ4_XS
    39: (17, 32),     # MXFP4
    42: (18, 64),     # Q2_0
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
            return subprocess.run(["sysctl", "-n", "hw.optional.arm.FEAT_I8MM"], capture_output=True, text=True,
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
        macros = subprocess.run([cc, arch, "-dM", "-E", "-x", "c", os.devnull], capture_output=True, text=True,
                                timeout=30).stdout
    except Exception:  # noqa: BLE001
        return []
    if "__ARM_FEATURE_MATMUL_INT8" in macros:
        return []
    if "clang" in cc or "__clang__" in macros:
        return ["-Xclang", "-target-feature", "-Xclang", "+i8mm"]
    return []


_dll_dirs = []


def _compile_cpu():
    src_path = os.path.join(HERE, "inkling2_cpu.c")
    # every header the build includes goes into the cache key (the decoder tables are 120 KB of grids)
    hdrs = ("inkling2_iq2_tables.h", "inkling2_deq.h", "inkling2_grids.h", "windows_port.h")
    src = open(src_path, "rb").read()
    tbl = b"".join(open(os.path.join(HERE, h), "rb").read() for h in hdrs if os.path.exists(os.path.join(HERE, h)))
    cc, arch = _cc(), _arch_flag()
    extra = _extra_flags(cc, arch)
    h = hashlib.sha256(src + tbl + " ".join(extra).encode()).hexdigest()[:16]
    cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "kindi")
    os.makedirs(cache_dir, exist_ok=True)
    win = sys.platform == "win32"
    so_path = os.path.join(cache_dir, "inkling2_cpu_%s%s" % (h, ".dll" if win else ".so"))
    if not os.path.exists(so_path):
        tmp = so_path + ".tmp.%d" % os.getpid()
        cmd = [cc, "-O3", "-std=gnu11", "-fopenmp", "-mstackrealign", arch] + extra + ["-Wall", "-Wextra", "-I" + HERE, "-shared"]
        if not win:                      # MinGW links a DLL directly; -fPIC/-pthread/-ldl are Unix-only
            cmd += ["-fPIC"]
        cmd += [src_path, "-o", tmp, "-lm"]
        if not win:
            cmd += ["-pthread", "-ldl"]
        subprocess.check_call(cmd)
        os.replace(tmp, so_path)
    if win:
        # a MinGW-built DLL needs its runtime (libwinpthread, libgcc_s) on the search path
        bin_dir = os.path.dirname(shutil.which(cc) or "")
        if bin_dir and bin_dir not in _dll_dirs:
            try:
                os.add_dll_directory(bin_dir)
                _dll_dirs.append(bin_dir)
            except (AttributeError, OSError):
                pass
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
    # test hook: a grid format's SIMD 256-value expander against the verified row decoder
    lib.ik_selftest_row.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    lib.ik_selftest_row.restype = ctypes.c_int
    lib.ik_selftest_rowdot.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    lib.ik_selftest_rowdot.restype = ctypes.c_int
    lib.ik_bench_group.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.ik_bench_group.restype = ctypes.c_double
    lib.ik_get_moe_split.argtypes = [ctypes.POINTER(ctypes.c_double)]
    lib.ik_get_moe_split.restype = None
    lib.ik_get_dense_split.argtypes = [ctypes.POINTER(ctypes.c_double)]
    lib.ik_get_dense_split.restype = None
    lib.ik_max_batch.argtypes = []
    lib.ik_max_batch.restype = ctypes.c_int
    lib.ik_set_n_passes.argtypes = [ctypes.c_int]
    lib.ik_set_n_passes.restype = None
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
    lib.ik_get_tok_embd_raw.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
    lib.ik_get_tok_embd_raw.restype = None
    lib.ik_head_argmax.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int)]
    lib.ik_head_argmax.restype = ctypes.c_int
    lib.ik_head_argmax_val.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
    lib.ik_head_argmax_val.restype = ctypes.c_int
    lib.ik_head_bias_argmax_val.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
    lib.ik_head_bias_argmax_val.restype = ctypes.c_int
    lib.ik_head_logits_val.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
    lib.ik_head_logits_val.restype = ctypes.c_int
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
        self.varying = bool(kv.get(a + ".loop.varying", False))
        self.n_slots = self.n_layer + (self.n_passes - 1) * (self.core_end - self.core_start)
        self.swa = int(kv[a + ".attention.sliding_window"])
        self.swa_pattern = [bool(x) for x in kv[a + ".attention.sliding_window_pattern"]]
        shape = (self.n_layer, self.n_embd, self.ff, self.n_exp, self.n_used, self.vocab,
                 self.core_start, self.core_end, self.swa)
        expected = (IK_NL_PHYS, IK_D, IK_FF, IK_NE, IK_NU, IK_V_UNPAD,
                    IK_CORE_START, IK_CORE_END, 1024)
        if shape != expected:
            raise ValueError("Inkling 2 Mini native kernels require dimensions %r, got %r" % (expected, shape))
        if not (1 <= self.n_passes <= IK_N_PASS):
            raise ValueError("loop.count must be 1..%d, got %d" % (IK_N_PASS, self.n_passes))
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


class DFlashSpec(object):
    """dflash drafter (DSpark f_rnn layout) dimensions and tensor table."""

    def __init__(self, g):
        kv = g.kv
        a = kv["general.architecture"]
        if a != "dflash":
            raise ValueError("expected dflash architecture, got %r" % a)
        self.n_layer = int(kv[a + ".block_count"])
        self.n_embd = int(kv[a + ".embedding_length"])
        self.ff = int(kv[a + ".feed_forward_length"])
        self.n_head = int(kv[a + ".attention.head_count"])
        self.n_kv = int(kv[a + ".attention.head_count_kv"])
        self.head_dim = int(kv[a + ".attention.key_length"])
        self.ctx_len = int(kv[a + ".context_length"])
        self.rope_dim = int(kv[a + ".rope.dimension_count"])
        self.rope_base = float(kv[a + ".rope.freq_base"])
        self.rms_eps = float(kv[a + ".attention.layer_norm_rms_epsilon"])
        self.swa = int(kv[a + ".attention.sliding_window"])
        self.swa_pattern = [bool(x) for x in kv[a + ".attention.sliding_window_pattern"]]
        self.logit_cap = float(kv[a + ".final_logit_softcapping"])
        self.block_size = int(kv[a + ".block_size"])
        self.target_layers = [int(x) for x in kv[a + ".target_layers"]]
        self.has_markov = bool(kv[a + ".has_markov_context"])
        self.sample_from_anchor = bool(kv[a + ".sample_from_anchor"])
        self.data_start = int(g.data_start)
        self.tmap = {nm: (tuple(int(x) for x in ne), int(ty), int(off)) for nm, ne, ty, off in g.tensors}
        # markov_w2.weight is [rank, vocab] (ne[0] contiguous), so the vocabulary is ne[1]
        self.vocab = int(self.tmap["markov_w2.weight"][0][1])
        self.vocab_unpadded = self.vocab


DFLASH_GLOBAL_ORDER = (
    "token_embd_norm.weight", "output_norm.weight",
    "joint_proj.weight", "joint_proj.bias",
    "markov_ctx_mix.weight", "markov_ctx_norm.weight",
    "markov_w1.weight", "markov_w2.weight", "markov_w2.bias",
    "mask_embd.weight",
)

DFLASH_LAYER_ORDER = (
    "attn_norm.weight",
    "attn_q.weight", "attn_q_norm.weight",
    "attn_k.weight", "attn_k_norm.weight",
    "attn_k_ctx.weight", "attn_k_ctx_norm.weight",
    "attn_v.weight", "attn_v_ctx.weight",
    "attn_output.weight",
    "ctx_mix.weight", "ctx_norm.weight",
    "ffn_norm.weight",
    "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
)

# expected GGUF ne (ne[0] = contiguous columns), and GGML type (0 F32, 8 Q8_0, 30 BF16)
DFLASH_GLOBAL_SHAPES = {
    "token_embd_norm.weight": ((2304,), 0),
    "output_norm.weight": ((2304,), 0),
    "joint_proj.weight": ((5120, 768), 30),
    "joint_proj.bias": ((768,), 0),
    "markov_ctx_mix.weight": ((4,), 0),
    "markov_ctx_norm.weight": ((2304,), 0),
    "markov_w1.weight": ((256, 200058), 30),
    "markov_w2.weight": ((256, 200058), 30),
    "markov_w2.bias": ((200058,), 0),
    "mask_embd.weight": ((2304, 7), 0),
}

DFLASH_LAYER_SHAPES = {
    "attn_norm.weight": ((2304,), 0),
    "attn_q.weight": ((2304, 3072), 8),
    "attn_q_norm.weight": ((128,), 0),
    "attn_k.weight": ((2304, 1024), 8),
    "attn_k_norm.weight": ((128,), 0),
    "attn_k_ctx.weight": ((2304, 1024), 8),
    "attn_k_ctx_norm.weight": ((128,), 0),
    "attn_v.weight": ((2304, 1024), 8),
    "attn_v_ctx.weight": ((2304, 1024), 8),
    "attn_output.weight": ((3072, 2304), 8),
    "ctx_mix.weight": ((4,), 0),
    "ctx_norm.weight": ((2304,), 0),
    "ffn_norm.weight": ((2304,), 0),
    "ffn_gate.weight": ((2304, 9216), 8),
    "ffn_up.weight": ((2304, 9216), 8),
    "ffn_down.weight": ((9216, 2304), 8),
}

DF_HEAD_BIAS_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p,
                                   ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float))
DF_HEAD_BATCH_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p,
                                    ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.POINTER(ctypes.c_float))


def _compile_dflash():
    src_path = os.path.join(HERE, "inkling2_dflash.c")
    hdrs = ("windows_port.h",)
    src = open(src_path, "rb").read()
    tbl = b"".join(open(os.path.join(HERE, h), "rb").read() for h in hdrs if os.path.exists(os.path.join(HERE, h)))
    cc, arch = _cc(), _arch_flag()
    extra = _extra_flags(cc, arch)
    h = hashlib.sha256(src + tbl + " ".join(extra).encode()).hexdigest()[:16]
    cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "kindi")
    os.makedirs(cache_dir, exist_ok=True)
    win = sys.platform == "win32"
    so_path = os.path.join(cache_dir, "inkling2_dflash_%s%s" % (h, ".dll" if win else ".so"))
    if not os.path.exists(so_path):
        tmp = so_path + ".tmp.%d" % os.getpid()
        cmd = [cc, "-O3", "-std=gnu11", "-fopenmp", "-mstackrealign", arch] + extra + ["-Wall", "-Wextra", "-I" + HERE, "-shared"]
        if not win:
            cmd += ["-fPIC"]
        cmd += [src_path, "-o", tmp, "-lm"]
        if not win:
            cmd += ["-pthread", "-ldl"]
        subprocess.check_call(cmd)
        os.replace(tmp, so_path)
    if win:
        bin_dir = os.path.dirname(shutil.which(cc) or "")
        if bin_dir and bin_dir not in _dll_dirs:
            try:
                os.add_dll_directory(bin_dir)
                _dll_dirs.append(bin_dir)
            except (AttributeError, OSError):
                pass
    return ctypes.CDLL(so_path)


class DFlashEngine(object):
    """dflash/DSpark drafter (new upstream f_rnn layout, Q8_0 attention/FFN) for speculative decoding."""

    def __init__(self, path, ctx=1024, threads=None, log=None):
        import mmap
        self.path = path
        self.model_path = path
        self.log = log or (lambda m: None)
        self.gguf = GGUF(path)
        self.spec = DFlashSpec(self.gguf)
        self.ctx = int(ctx)
        self.target_layers = list(self.spec.target_layers)
        self.block_size = int(self.spec.block_size)
        self.raw_anchor = True     # the drafter applies its own token_embd_norm
        self.bias_head = True      # head callback gets the markov W2 bias
        self._fh = open(path, "rb")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        self._buf = np.frombuffer(self._mm, dtype=np.uint8)
        self._base = int(self._buf.ctypes.data) + self.spec.data_start

        tm = self.spec.tmap
        for nm, (shape, ty) in DFLASH_GLOBAL_SHAPES.items():
            self._need(nm, shape, ty)
        for l in range(self.spec.n_layer):
            for suf, (shape, ty) in DFLASH_LAYER_SHAPES.items():
                self._need("blk.%d.%s" % (l, suf), shape, ty)

        self.lib = _compile_dflash()
        self.lib.ik_dflash_init.argtypes = [ctypes.c_int, ctypes.c_int]
        self.lib.ik_dflash_init.restype = ctypes.c_int
        self.lib.ik_dflash_bind_global.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        self.lib.ik_dflash_bind_global.restype = ctypes.c_int
        self.lib.ik_dflash_bind_layer.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        self.lib.ik_dflash_bind_layer.restype = ctypes.c_int
        self.lib.ik_dflash_inject.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
        self.lib.ik_dflash_inject.restype = ctypes.c_int
        self.lib.ik_dflash_draft.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float),
                                             ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        self.lib.ik_dflash_draft.restype = ctypes.c_int
        self.lib.ik_dflash_reset.argtypes = []
        self.lib.ik_dflash_reset.restype = None
        self.lib.ik_dflash_free.argtypes = []
        self.lib.ik_dflash_free.restype = None

        n_thr = int(threads or 1)
        rc = self.lib.ik_dflash_init(self.ctx, n_thr)
        if rc != 0:
            raise RuntimeError("ik_dflash_init failed (%d)" % rc)
        line = self._addr_ty(DFLASH_GLOBAL_ORDER)
        rc = self.lib.ik_dflash_bind_global(line[0], line[1], len(DFLASH_GLOBAL_ORDER))
        if rc != 0:
            raise RuntimeError("ik_dflash_bind_global failed (%d)" % rc)
        for l in range(self.spec.n_layer):
            names = ["blk.%d.%s" % (l, suf) for suf in DFLASH_LAYER_ORDER]
            line = self._addr_ty(names)
            rc = self.lib.ik_dflash_bind_layer(l, line[0], line[1], len(names))
            if rc != 0:
                raise RuntimeError("ik_dflash_bind_layer(%d) failed (%d)" % (l, rc))
        self._out = (ctypes.c_int * 8)()
        self.log("dflash drafter loaded: %d layers, vocab %d, block %d, taps %s" % (
            self.spec.n_layer, self.spec.vocab, self.spec.block_size, self.spec.target_layers))

    def _need(self, name, shape, ty):
        if name not in self.spec.tmap:
            raise RuntimeError("dflash drafter missing tensor %s" % name)
        ne, t, _ = self.spec.tmap[name]
        ok_ty = (t == ty) or (name == "mask_embd.weight" and t in (0, 30))
        if ne != shape or not ok_ty:
            raise RuntimeError("dflash tensor %s: expected %s type %d, got %s type %d" % (name, shape, ty, ne, t))

    def _addr_ty(self, names):
        addr = (ctypes.c_uint64 * len(names))()
        tys = (ctypes.c_int * len(names))()
        for i, nm in enumerate(names):
            ne, ty, off = self.spec.tmap[nm]
            addr[i] = self._base + off
            tys[i] = ty
        return addr, tys

    def inject(self, pos0, T, feats_ptr):
        if T <= 0:
            return
        rc = self.lib.ik_dflash_inject(int(pos0), int(T), ctypes.cast(feats_ptr, ctypes.POINTER(ctypes.c_float)))
        if rc != 0:
            raise RuntimeError("dflash inject failed rc=%d (pos0=%d T=%d)" % (rc, pos0, T))

    def draft(self, anchor_tok, pos0, n_draft, anchor_embd_ptr, head_cb, head_user=0):
        rc = self.lib.ik_dflash_draft(
            int(anchor_tok), int(pos0), int(n_draft),
            ctypes.cast(anchor_embd_ptr, ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(head_cb, ctypes.c_void_p), ctypes.c_void_p(int(head_user or 0)), self._out)
        if rc < 0:
            raise RuntimeError("dflash draft failed rc=%d" % rc)
        return [int(self._out[i]) for i in range(rc)]

    def reset(self):
        self.lib.ik_dflash_reset()

    def close(self):
        if getattr(self, "lib", None) is not None:
            self.lib.ik_dflash_free()
            self.lib = None
        if getattr(self, "_mm", None) is not None:
            self._buf = None
            try:
                self._mm.close()
                self._fh.close()
            except Exception:
                pass
            self._mm = None
            self._fh = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def _probe_gpus():
    """Return list of (index, name, cc_int, free_mb, total_mb) without top-level cupy import."""
    if os.environ.get("KINDI_DEVICE", "gpu").lower() == "cpu":
        return []
    if os.environ.get("KINDI_INKLING2_MODE", "").strip().lower() == "cpu":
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


def _auto_mode(gpus, vram_mb=None):
    if not gpus:
        return "cpu"
    frees = sorted((g[3] for g in gpus), reverse=True)
    tots = sorted((g[4] for g in gpus), reverse=True)
    if vram_mb is not None:
        # Same measured margin as _choose_mode: the weights alone fitting is not
        # enough, init also allocates KV, workspaces and staging afterwards.
        if frees[0] >= vram_mb + 4096:
            return "gpu_full"
        if len(gpus) >= 2 and frees[0] >= vram_mb / 2.0 + 2048 and frees[1] >= vram_mb / 2.0 + 2048:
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


def _choose_mode(gpus, vram_mb=None):
    """The placement mode: an explicit KINDI_INKLING2_MODE wins, but gpu_full
    is honoured only when the whole weight set actually fits.

    `gpu_full` puts every expert in VRAM. On a card that cannot hold the file
    the driver does not report an out-of-memory: the first large allocation
    wedges the queue (PAL 'failed to submit CMD', then hipSetDevice returning
    hipErrorLaunchFailure and every later call failing with it), and the run
    dies inside ik_gpu_init with 'unspecified launch failure'. Measured on the
    12 GiB RX 6700 XT with all three Inkling files, in every forced mode that
    shared that init. So a forced gpu_full that does not fit is downgraded to
    what the auto chooser would pick, and says so - the alternative was a
    driver-level failure with no mention of memory.
    """
    forced = os.environ.get("KINDI_INKLING2_MODE", "").strip().lower()
    auto = _auto_mode(gpus, vram_mb)
    if not forced:
        return auto
    if forced in ("gpu_full", "gpu_full_multi") and gpus and vram_mb is not None:
        frees = sorted((g[3] for g in gpus), reverse=True)
        # The margin is measured, not guessed. On a 12 GiB card with 12,130 MiB
        # free: 7.4 GB of weights in gpu_full works (124 tok/s, reference chain
        # match), 8.5 GB and 10.6 GB both wedge the driver. The old 450 MiB
        # margin let all three through because the weights alone do fit - it
        # counts nothing for the KV cache, the workspaces and the staging
        # buffers that init allocates afterwards. 4 GiB of headroom separates
        # every case that worked from every case that failed, and the downgrade
        # is only ever towards a mode that keeps the experts in host RAM.
        need = vram_mb + 4096
        if frees[0] < need:
            print("inkling2: %s needs about %.0f MiB of VRAM (weights plus working room), "
                  "the best card has %.0f MiB free -> %s (a mode that cannot fit wedges "
                  "the driver instead of reporting an allocation failure)"
                  % (forced, need, frees[0], auto), flush=True)
            return auto
    return forced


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

        self.lib = _compile_cpu()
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
        self.lib.ik_set_n_passes(int(self.spec.n_passes))

        if gpu_mod is not None:
            usage = _load_usage(self.spec)
            self.gpu_ctx = gpu_mod.attach(self, usage, log=log)

        self.pos = 0
        # tokens per forward call: the C build's IK_MAXB (512 on AArch64) on the CPU path; 128, what the GPU paths
        # are sized for, whenever a GPU takes part
        self.maxb = int(self.lib.ik_max_batch()) if self.gpu_ctx is None else IK_MAXB
        self._state_sz = int(self.lib.ik_state_bytes())
        self.dspark = None
        self.dspark_path = None
        self.ds_gpu = None
        self._dspark_feat_buf = None
        self.hip_moe = None
        self._embd_buf = (ctypes.c_float * IK_D)()
        self._is_full_gpu = (self.gpu_ctx is not None and self.mode not in ("cpu", "hetero_k420"))
        self.log("loaded Inkling-2-Mini (%s, %d CPU threads, ctx %d) in %.1f s" % (
            self.mode, self.lib.ik_n_threads(), self.ctx, time.time() - t0))
        if os.environ.get("KINDI_HIP_MOE", "").strip().lower() in ("1", "on", "yes", "true"):
            try:
                self.attach_hip_moe()
            except Exception as e:  # noqa: BLE001
                self.log("HIP MoE attach failed: %s" % e)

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

    def attach_hip_moe(self, layers=None, log=None):
        """Run the expert stage on the RX 6700 XT with the native HIP kernels (weights stay compressed)."""
        if self.hip_moe is not None:
            return self.hip_moe
        if self.gpu_ctx is not None:
            raise RuntimeError("the native HIP MoE backend needs the CPU engine (KINDI_DEVICE=cpu)")
        from .inkling2_hip import attach as _hip_attach
        self.hip_moe = _hip_attach(self, layers=layers, log=log or self.log)
        return self.hip_moe

    def reset(self):
        self.lib.ik_reset()
        self.pos = 0

    def snapshot(self):
        """the state at the current position that the positions alone do not give back (the short-conv history and
        the sliding-window KV rings); restore() goes back to it after later tokens. On a card that runs the whole
        forward pass the copy is kept by the GPU library (one copy: a new snapshot replaces it)."""
        if self._is_full_gpu:
            if self.gpu_ctx.lib.ik_gpu_save_state(self.gpu_ctx.ctx_ptr) != 0:
                raise RuntimeError("Inkling-2: the state copy failed")
            return None, self.pos
        buf = (ctypes.c_uint8 * self._state_sz)()
        self.lib.ik_snapshot(buf)
        return bytes(buf), self.pos

    def restore(self, snap):
        state, pos = snap
        if self._is_full_gpu:
            if self.gpu_ctx.lib.ik_gpu_load_state(self.gpu_ctx.ctx_ptr) != 0:
                raise RuntimeError("Inkling-2: no state copy to restore")
        else:
            buf = ctypes.create_string_buffer(state, self._state_sz)
            self.lib.ik_restore(buf, ctypes.c_int(pos))
        self.pos = int(pos)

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

    def prefill(self, ids, pos=None, return_gap=False):
        if pos is not None and pos != self.pos:
            self.pos = int(pos)
        n = len(ids)
        assert self.pos + n <= self.ctx, "prompt exceeds ctx %d" % self.ctx
        out_tok = ctypes.c_int()
        out_gap = ctypes.c_float()
        c0 = 0
        while c0 < n:
            part = ids[c0:c0 + self.maxb]
            T = len(part)
            arr = (ctypes.c_int * T)(*[int(x) for x in part])
            last = (c0 + T == n)
            if last:
                rc = self.lib.ik_forward_greedy(arr, T, self.pos, ctypes.byref(out_tok), ctypes.byref(out_gap))
            else:
                rc = self.lib.ik_forward(arr, T, self.pos, None, 0)
            if rc != 0:
                raise RuntimeError("ik_forward failed (%d)" % rc)
            self.pos += T
            c0 += T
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
        if self._is_full_gpu and getattr(self.dspark, "bias_head", False):
            raise RuntimeError("the dflash Q8 drafter is wired for the CPU main engine only")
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
            if getattr(self.dspark, "bias_head", False):
                head_cb = ctypes.cast(self.lib.ik_head_logits_val, DF_HEAD_BATCH_CB)
            else:
                head_cb = ctypes.cast(self.lib.ik_head_argmax_val, DS_HEAD_ARGMAX_CB)
            head_user = 0

        out = []
        passes = 0
        drafted_tot = 0
        accepted_tot = 0
        emitted_tot = 0
        t_pref0 = time.time()
        prefill_s = 0.0
        pos_d = [0] * 7
        pos_a = [0] * 7

        try:
            out_tok = ctypes.c_int()
            out_gap = ctypes.c_float()
            c0 = 0
            while c0 < n:
                part = ids[c0:c0 + IK_MAXB]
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

            prefill_s = time.time() - t_pref0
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
                kmax = max(1, min(int(getattr(self, "_ds_kmax", 7)), bsz - 1))
                t_draft = 0.0
                t_verify = 0.0

                while len(out) < max_new and self.pos < self.ctx:
                    remain = max_new - len(out)
                    ctx_room = self.ctx - self.pos
                    if remain == 1 or ctx_room < 2:
                        nxt = self.step(anchor)
                        out.append(nxt)
                        break

                    n_draft = min(kmax, ctx_room - 1, remain - 1)
                    if getattr(self.dspark, "raw_anchor", False):
                        self.lib.ik_get_tok_embd_raw(int(anchor), self._embd_buf)
                    else:
                        self.lib.ik_get_tok_embd_normed(int(anchor), self._embd_buf)
                    _t0 = time.time()
                    drafts = self.dspark.draft(
                        anchor, self.pos, n_draft, ctypes.addressof(self._embd_buf), head_cb, head_user,
                    )
                    t_draft += time.time() - _t0

                    T = 1 + n_draft
                    in_arr[0] = int(anchor)
                    for i in range(n_draft):
                        in_arr[i + 1] = int(drafts[i])

                    pos0 = self.pos
                    _t0 = time.time()
                    if self._is_full_gpu:
                        rc = g_lib.ik_gpu_forward_greedy_batch(g_ctx, T, pos0, in_arr, out_arr)
                    else:
                        rc = self.lib.ik_forward_greedy_batch(in_arr, T, pos0, out_arr)
                    t_verify += time.time() - _t0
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
                    for j in range(n_draft):
                        pos_d[j] += 1
                        if j < m:
                            pos_a[j] += 1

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
            "draft_s": t_draft if passes else 0.0,
            "verify_s": t_verify if passes else 0.0,
            "prefill_s": prefill_s,
            "pos_rate": [(pos_a[j] / float(pos_d[j])) if pos_d[j] else 0.0 for j in range(7)],
        }
        return (out, stats) if return_stats else out

    # ---- DSpark drafting on the GPU (k09-inkling): the official draft head next to the model on one card
    def attach_dspark_gpu(self, gguf_path):
        """load the DSpark drafter (dflash GGUF) onto the card that runs the whole forward pass. Only mode
        gpu_full (one card). VRAM: about 0.55 GB of weights plus 2 KB per context position."""
        from .inkling2_dspark import DSparkDrafter
        if self.mode != "gpu_full" or self.gpu_ctx is None:
            raise RuntimeError("the GPU drafter needs mode gpu_full (got %s)" % self.mode)
        dr = DSparkDrafter(gguf_path, max_ctx=self.ctx + 16, cpu=False)
        try:
            g = self.gpu_ctx
            rc = g.lib.ik_gpu_ds_init(g.ctx_ptr, ctypes.byref(dr.spec), int(self.ctx + 16))
            layers, block = list(dr.target_layers), int(dr.block_size)
        finally:
            dr.close()
        if rc != 0:
            raise RuntimeError("ik_gpu_ds_init failed (%d)" % rc)
        # the new markov_ctx layout normalizes the raw anchor embedding itself (token_embd_norm)
        self.ds_gpu = {"path": os.path.abspath(gguf_path), "layers": layers, "block": block,
                       "raw_anchor": bool(getattr(dr, "layout", 0))}
        self._ds_tids = (ctypes.c_int * 4)(*layers)
        self._ds_in = (ctypes.c_int * IK_MAXB)()
        self._ds_out = (ctypes.c_int * IK_MAXB)()
        self._ds_drafts = (ctypes.c_int * 8)()
        self.log("DSpark drafter on the GPU (%s, block %d, taps %s)" % (os.path.basename(gguf_path), block, layers))

    def _ds_taps(self, on):
        g = self.gpu_ctx
        if on:
            g.lib.ik_gpu_set_dspark_targets(g.ctx_ptr, 4, self._ds_tids, None)
        else:
            g.lib.ik_gpu_set_dspark_targets(g.ctx_ptr, 0, None, None)
        g.lib.ik_gpu_ds_tap(g.ctx_ptr, 1 if on else 0)

    def ds_prefill(self, ids, pos=None):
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
        finally:
            self._ds_taps(False)
        return int(out_tok.value)

    def ds_tokens(self, anchor, max_new, k=7, stats=None, fed=None):
        """greedy speculative decoding as a generator: yields anchor (the chosen token for self.pos), then each
        verified token, the same tokens as step() one at a time, up to max_new. fed (a list) gets the tokens whose
        K/V the engine holds, in order. Closing the generator early is safe."""
        g, c = self.gpu_ctx.lib, self.gpu_ctx.ctx_ptr
        st = stats if stats is not None else {}
        for key in ("passes", "drafted", "accepted", "draft_s", "verify_s"):
            st.setdefault(key, 0)
        st.setdefault("pos_d", [0] * 7)
        st.setdefault("pos_a", [0] * 7)
        fed = fed if fed is not None else []
        k = max(1, min(int(k), self.ds_gpu["block"] - 1))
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
                    if self.ds_gpu.get("raw_anchor"):
                        self.lib.ik_get_tok_embd_raw(int(anchor), self._embd_buf)
                    else:
                        self.lib.ik_get_tok_embd_normed(int(anchor), self._embd_buf)
                    nd = g.ik_gpu_ds_draft(c, int(anchor), pos0, nd, ctypes.addressof(self._embd_buf), self._ds_drafts)
                    if nd < 0:
                        raise RuntimeError("ik_gpu_ds_draft failed (%d)" % nd)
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
                for j in range(T - 1):
                    st["pos_d"][j] += 1
                    if j < m:
                        st["pos_a"][j] += 1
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
        ms = (ctypes.c_double * 3)()
        self.lib.ik_get_moe_split(ms)
        d["moe_gu"], d["moe_q8"], d["moe_dn"] = ms[0], ms[1], ms[2]
        ds = (ctypes.c_double * 2)()
        self.lib.ik_get_dense_split(ds)
        d["dense_wo"], d["dense_prep"] = ds[0], ds[1]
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
        if getattr(self, "hip_moe", None) is not None:
            try:
                self.hip_moe.close()
            except Exception:
                pass
            self.hip_moe = None
        if getattr(self, "ds_gpu", None) is not None and self.gpu_ctx is not None:
            try:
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
            self.drafter = None
        if self.gpu_ctx is not None:
            try:
                self.gpu_ctx.close()
            except Exception:
                pass
            self.gpu_ctx = None
        if self.lib is not None:
            self.lib.ik_free()
            self.lib = None

    # ==================== Speculative decoding (Inkling + dflash/DSpark drafter) ====================
    def load_drafter(self, drafter_path, target_layers=None, block_size=8, threads=None):
        """Load the Q8_0 dflash/DSpark drafter and attach it for greedy speculative decoding."""
        if self.dspark is not None:
            try:
                self.dspark.close()
            except Exception:
                pass
            self.dspark = None
        dr = DFlashEngine(drafter_path, ctx=max(self.ctx + 16, 1024),
                          threads=threads or self.n_threads, log=self.log)
        self.drafter = dr
        self.dspark = dr
        self.dspark_path = os.path.abspath(drafter_path)
        self.drafter_layers = list(dr.target_layers if target_layers is None else target_layers)
        self.drafter_block = int(block_size or dr.block_size)
        self._dspark_feat_buf = np.empty((IK_MAXB, 4, IK_D), dtype=np.float32)
        self.log("attached dflash drafter %s (taps %s, block %d)" % (
            os.path.basename(self.dspark_path), self.drafter_layers, self.drafter_block))
        return dr

    def generate_speculative(self, prompt_ids, n, conf_min=0.0, kmax=7, temperature=0.0,
                             top_p=1.0, top_k=0, stop_eos=True, tokenizer=None):
        """Greedy speculative generation: the drafter proposes, the main model verifies every token."""
        if self.dspark is None:
            raise RuntimeError("call load_drafter() first")
        self._ds_kmax = max(1, min(int(kmax), int(self.dspark.block_size) - 1))
        stop = (200006, 200007) if stop_eos else ()
        return self.generate_dspark(prompt_ids, n, stop=stop, return_stats=True)
