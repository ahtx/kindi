"""Kindi engine for Ternary-Bonsai-2 Qwen3.5 hybrid models with ternary weights.

Per token: embedding row -> hybrid GDN/attention blocks with SwiGLU FFNs -> output norm -> tied head.
Every matrix product is a ternary GEMV (k_g4, lookup tables, see docs/HOW-IT-WORKS.md); the activations entering it
are Hadamard-folded (the transform Prism ML folded into the weights), fused into the preceding norm.
Arithmetic follows llama.cpp's reference for this model (fp64 norm sums, fp16 K/V cache), so greedy output matches
it token for token (kindi verify)."""
import json
import os
import time

import numpy as np
from .jsonio import load_json
try:
    import cupy as cp
    _CP_ERR = None
except ImportError as _e:             # a CPU-only host (KINDI_DEVICE=cpu), or no GPU in the container
    cp, _CP_ERR = None, _e


def _no_gpu():
    """None when a card is visible, else the reason. CuPy can load and still see no device: the Windows package always
    carries CuPy, so a PC without an NVIDIA card (or CUDA_VISIBLE_DEVICES=-1) reached the card engine and stopped with
    cudaErrorNoDevice instead of running on the CPU engine (found by the Windows feature matrix)"""
    if cp is None:
        return str(_CP_ERR).splitlines()[0][:160] if _CP_ERR and str(_CP_ERR) else "CuPy is not installed"
    try:
        n = cp.cuda.runtime.getDeviceCount()
    except Exception as e:                  # cudaErrorNoDevice, cudaErrorInsufficientDriver, hipErrorNoDevice ...
        return str(e).splitlines()[0][:160] or type(e).__name__
    return None if n > 0 else "no CUDA device is visible"

def _no_gpu_notice(why, log):
    """No card visible: say that Kindi runs on the CPU engine. On Windows without a CPU engine (the 1.3 package
    builds it with clang on first use, and a PC without clang and without a library built earlier cannot) stop
    with the card / WSL2 message first, before saying that it runs on the CPU"""
    from .cpu import windows_engine_missing, windows_no_cpu_engine
    miss = windows_engine_missing()
    if miss:
        raise SystemExit(windows_no_cpu_engine(*miss))
    log("WARNING: no GPU is visible (%s). Kindi runs on the CPU engine, much slower. In Docker, start the "
        "container with --gpus all (NVIDIA) or the AMD devices, also when you publish the port to the "
        "network; set KINDI_DEVICE=cpu to use the CPU on purpose" % why)


def _cupy_arch_fix():
    """CuPy 9.6 picks the NVRTC target with min() on strings: min("120", "75") is "120", which NVRTC 10.2 rejects
    (NVRTC_ERROR_INVALID_OPTION for every kernel on Blackwell, sm_120). The same choice, compared as numbers."""
    try:
        from cupy.cuda import compiler, device
        if cp.cuda.runtime.is_hip or getattr(compiler, "_kindi_arch_fix", False):
            return
        mx = compiler._get_max_compute_capability()
    except Exception:
        return

    def _get_arch():
        a = device.Device().compute_capability
        if a in compiler._tegra_archs:
            return a
        return a if int(a) <= int(mx) else mx

    compiler._get_arch = _get_arch
    compiler._kindi_arch_fix = True


if cp is not None:
    _cupy_arch_fix()

from . import layout

VOCAB = 248320
DEFAULT_DIMS = {"layers": 24, "width": 2048, "ffn": 6144, "heads": 8, "kv_heads": 2,
                "groups": 16, "head_dim": 256, "rope_dim": 64, "state_size": 128, "gdn_inner": 2048,
                "rope_base": 1e7, "full_attention_interval": 4}
EOS = (248044, 248046)
FIRST_SPECIAL = 248044                 # Qwen3.5 vocabulary: ids 248044.. are the special / control tokens
CU = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kindi.cu")
KERNELS = ("k_g4", "k_g4l", "k_fold_fwht", "k_rmsfold", "k_smfold", "k_l2w", "k_rmsw", "k_gdn_gates",
           "k_gdn_conv", "k_gdn_delta", "k_rope", "k_deq_emb3", "k_attn_s4w", "k_softmax_rows", "k_attn_v4p",
           "k_attn_comb", "k_argmax", "k_sumparts", "k_padd", "k_fwht_hi", "k_expand", "k_mask_neg", "k_band", "k_topk",
           "k_attn_sg", "k_attn_vg", "k_xchg",
           "k_xchg2", "k_attn_vgn", "k_attn_combn", "k_store_h", "k_cpq", "k_xchg3",
           "k_xrms", "k_gdn_pre", "k_gdn_deltan", "k_rmsw_s", "k_rope2", "k_store_q8", "k_q8row",
           "k_attn_sq8", "k_attn_vq8",
           "k_attn_sq8f", "k_attn_vq8f", "k_deq_emb4",
           "k_attn_sq8t", "k_attn_vq8u", "k_attn_vq8g", "k_xrmsN", "k_attn_vq8w", "k_g5r4", "k_g5r8", "k_attn_sq8d", "k_g5r1", "k_g5r2", "k_g5n4",
           "k_g5r1s", "k_g5r2s", "k_g5r4s", "k_g5r8s",
           "k_g5a1", "k_g5a2", "k_g5a4", "k_g5a8",
           "k_g5a1s", "k_g5a2s", "k_g5a4s", "k_g5a8s", "k_lora", "k_lora2", "k_gdn_pro", "k_gdn_epi", "k_att_pro")



def _no_thp():
    """ROCm: no khugepaged collapses in this process (they evict the GPU queues mid-kernel; see AMD-NOTES.md)"""
    if cp is None or not getattr(cp.cuda.runtime, "is_hip", False) or os.environ.get("KINDI_THP", "0") == "1":
        return
    try:
        import ctypes
        ctypes.CDLL(None, use_errno=True).prctl(41, 1, 0, 0, 0)       # PR_SET_THP_DISABLE, inherited by children
    except (OSError, AttributeError):
        pass


_no_thp()

def _upload(a):
    """host array -> card with a plain synchronous copy: cp.asarray stages it in a pinned host buffer of the same size,
    and a GB-sized cudaHostAlloc fails (cudaErrorInvalidValue) on a host that is short of free RAM"""
    g = cp.empty(a.shape, dtype=a.dtype)
    g.set(np.ascontiguousarray(a), stream=cp.cuda.Stream.null)
    return g


class Kernels(object):
    def __init__(self, log=print):
        src = open(CU, encoding="utf-8").read()
        # the decode GEMV without a per-launch table build (1.0 R1, g4v.cu): sm_80 and later, KINDI_G4V=0: k_g4
        major = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["major"]
        g4v = major >= 8 and not cp.cuda.runtime.is_hip and os.environ.get("KINDI_G4V", "1") != "0"
        if g4v:
            src += "\n" + open(os.path.join(os.path.dirname(CU), "g4v.cu"), encoding="utf-8").read()
        # KINDI_G4Q (auto, 1, 2, 0): the decode GEMV on int8 dot products (g4q.cu, k_g4q: a table lookup per packed
        # byte and one dp4a per four weights; the input quantized to int8 per 32 columns), sm_61+. auto: the Bonsai
        # 4B and 9B (widths 2560 and 4096: Engine.gemv), where the gates passed; 1: every model; 2: k_g4t (k_g4v's
        # arithmetic with a digit table: the same bits, measured no faster); 0: off
        minor = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["minor"]
        g4mode = os.environ.get("KINDI_G4Q", "auto")
        # auto from Volta (sm_70) on: on a GTX 1080 (sm_61) k_g4q decodes slower than k_g4v (Bonsai 9B 39-41 vs 44-49
        # tokens/s, 4B 48 vs 57; once the 1.3 dp4a fix let it load there), on an RTX 3080 faster (9B 157 vs 121, 4B 225
        # vs 179); KINDI_G4Q=1 still takes it on sm_61
        g4q = (major * 10 + minor >= 61 and not cp.cuda.runtime.is_hip
               and (g4mode in ("1", "2") or (g4mode == "auto" and major >= 7)))
        base = src
        if g4q:
            src += "\n#define G4Q_AB %d\n" % int(os.environ.get("KINDI_G4Q_AB", "32"))
            src += open(os.path.join(os.path.dirname(CU), "g4q.cu"), encoding="utf-8").read()
        try:
            mod = cp.RawModule(code=src)
            fns = {k: mod.get_function(k) for k in KERNELS}
            if g4q:
                mod.get_function("k_g4q" if g4mode in ("auto", "1") else "k_g4t")
        except Exception as e:  # noqa: BLE001
            # k_g4q's PTX does not load everywhere (GTX 1080, driver 470, NVRTC 10.2: CUDA_ERROR_INVALID_PTX at module
            # load): then the module without g4q.cu, the decode GEMV of 0.9
            if not g4q:
                raise
            log("KINDI_G4Q: the int8 decode kernels do not load on this card and driver (%s: %s); using the previous "
                "decode kernels" % (type(e).__name__, str(e).splitlines()[0][:120] if str(e) else ""))
            g4q, src = False, base
            mod = cp.RawModule(code=src)
            fns = {k: mod.get_function(k) for k in KERNELS}
        for k, f in fns.items():
            setattr(self, k, f)
        self.k_g4v = mod.get_function("k_g4v") if g4v else None
        self.g4mode = g4mode
        self.k_g4q = mod.get_function("k_g4q") if g4q and g4mode in ("auto", "1") else None
        self.k_g4t = mod.get_function("k_g4t") if g4q and g4mode == "2" else None



def file_to_card(path, dtype, chunk=1 << 28):
    """a binary file -> device array, read 256 MB at a time; each chunk's page cache is dropped after the copy"""
    dt = np.dtype(dtype)
    n = os.path.getsize(path) // dt.itemsize
    out = cp.empty(n, dtype=dt)
    step = max(1, chunk // dt.itemsize)
    with open(path, "rb") as f:
        o = 0
        while o < n:
            a = np.fromfile(f, dtype=dt, count=min(step, n - o))
            out[o:o + a.size].set(a)
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(f.fileno(), o * dt.itemsize, a.size * dt.itemsize, os.POSIX_FADV_DONTNEED)
            o += a.size
            del a
    return out

class Engine(object):
    """One sequence at a time. step(tok, pos) -> next token (greedy) with the logits left in self.ylog;
    feed(tok, pos) processes a prompt token without the output head."""

    def __init__(self, pack, ctx=4096, clusters=None, log=print, lora=None, layers=None, embed=True, head=True):
        t0 = time.time()
        self.log = log
        self.ctx = int(ctx)
        man = load_json(os.path.join(pack, "kindi_pack.json"))
        if man.get("pack_format") != 1:
            raise SystemExit("kindi: pack format %r is not supported - re-run kindi convert" % man.get("pack_format"))
        self.dims = dict(DEFAULT_DIMS, **man.get("dimensions", {}))
        self.HB = int(man.get("hadamard_block", 512))          # Hadamard block of the folded inputs (2B/4B 512, 9B 4096)
        self.head_name = man.get("head", "token_embd.weight")   # the tied embedding, or a separate output.weight
        self.D, self.NL, self.NFF = self.dims["width"], self.dims["layers"], self.dims["ffn"]
        self.NH, self.NHKV, self.HD = self.dims["heads"], self.dims["kv_heads"], self.dims["head_dim"]
        self.NK, self.HK = self.dims["groups"], self.dims["state_size"]
        self.NV = self.dims["gdn_inner"] // self.HK
        # the fused GDN and attention setup kernels (0.8): on by default (the same tokens and final logits as the separate
        # kernels; write +4-30% on the GTX 1080, K1200 and RTX 3080, +1-2% on the 780M); KINDI_DENSE_FUSE=0 runs the
        # separate kernels. The 27B runs on the plan engine (kindi.tp), which has no fused path.
        fuse = os.environ.get("KINDI_DENSE_FUSE", "1") != "0"
        self.fuse_gdn = fuse and self.HK == 128 and self.NV % 4 == 0 and self.HB >= 512
        self.fuse_attn = fuse and self.HD == 256 and self.dims["rope_dim"] == 64
        self.CONV_CH = 2 * self.NK * self.HK + self.NV * self.HK
        self.NATT = self.NL // self.dims["full_attention_interval"]
        if self.NV % self.NK or self.NH != self.NHKV * 4:
            raise SystemExit("kindi: unsupported grouped head dimensions")
        # A tandem split loads only the layers it runs on this backend: the other layers' tensors never reach
        # the card, so the GPU side needs less VRAM. The full-path arrays (M, conv, Kc, Vc) stay indexed by the
        # original layer number and have None entries for the layers another backend owns.
        if layers is None:
            self.layers = tuple(range(self.NL))
            self._full_layers = True
        else:
            raw = tuple(int(x) for x in layers)
            if not raw or len(set(raw)) != len(raw) or raw != tuple(sorted(raw)):
                raise SystemExit("kindi: a layer range must be a non-empty, sorted list of distinct layer numbers")
            if raw[0] < 0 or raw[-1] >= self.NL:
                raise SystemExit("kindi: layer range %r is outside 0..%d" % (raw, self.NL - 1))
            self.layers = raw
            self._full_layers = raw == tuple(range(self.NL))
        if not self._full_layers and clusters is not None:
            raise SystemExit("kindi: a partial layer range cannot use the fast head")
        self._layer_set = frozenset(self.layers)
        self.need_embed, self.need_head = bool(embed), bool(head)
        if self.need_embed and 0 not in self._layer_set:
            raise SystemExit("kindi: embedding needs layer 0 in the layer range")
        if self.need_head and self.NL - 1 not in self._layer_set:
            raise SystemExit("kindi: the output head needs the last layer in the layer range")
        self._kvi = {}
        kvi = 0
        for il in range(self.NL):
            if (il + 1) % self.dims["full_attention_interval"] == 0:
                self._kvi[il] = kvi
                kvi += 1
        self.inv_freq = np.float64(self.dims["rope_base"]) ** (-2.0 * np.arange(self.dims["rope_dim"] // 2) / self.dims["rope_dim"])
        self.k = Kernels(log=log)
        self._f32 = {}
        self.split_groups = int(os.environ.get("KINDI_SPLIT_GROUPS", "128"))   # column-split a single GEMV below this many 16-row groups per SM
        # one GEMV block per multiprocessor (K420: 1 SMX, K1200: 4 SMMs); a 16-row group stays in one warp, so the
        # sums and the output are the same for any count
        prop = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
        self.nsm = int(os.environ.get("KINDI_GEMV_BLOCKS") or prop["multiProcessorCount"])
        unit = {3: "SMX", 5: "SMM"}.get(prop["major"], "SM")       # Kepler SMX, Maxwell SMM, later generations SM
        log("GPU: %s, sm_%d%d, %d %s%s, %d MiB" % (prop["name"].decode(), prop["major"], prop["minor"],
                                                   prop["multiProcessorCount"], unit,
                                                   "" if prop["multiProcessorCount"] == 1 else "s",
                                                   prop["totalGlobalMem"] // 2 ** 20))
        self.idx = load_json(os.path.join(pack, "index.json"))
        self.bi = load_json(os.path.join(pack, "bcodes_index.json"))["tensors"]
        self._all_bi = self.bi
        if layers is not None:
            self.bi = self._select_layers(self.bi, self.layers, self.need_embed, self.need_head, self.head_name)
        self.hsl = None
        self.hs_force = None
        if clusters is not None:
            # the special tokens (end of text, chat markers, <tool_call>, </think>, ...) go in one extra cluster that the
            # fast head always scores: in k-means clusters they can stay out of the shortlist for good (the 9B never
            # closed its thinking with the fast head)
            assign = np.array(clusters["assign"], dtype=np.int64)
            cent = np.asarray(clusters["centroids"], dtype=np.float32)
            self.hs_force = cent.shape[0]
            assign[FIRST_SPECIAL:] = self.hs_force
            clusters = {"assign": assign, "centroids": np.vstack([cent, np.zeros((1, cent.shape[1]), np.float32)])}
            bc = np.fromfile(os.path.join(pack, "bcodes.bin"), dtype=np.uint8)
            dp = np.fromfile(os.path.join(pack, "dpm.bin"), dtype=np.uint16)
            bc, dp, self.hsl = layout.reorder_head(self.bi, bc, dp, clusters, self.head_name)
            dims = layout.repack(self.bi, bc, dp)
            self.bc, self.dp = _upload(bc), _upload(dp)
            del bc, dp
        else:
            # tensor by tensor from memory maps of the pack, repacked on the host and copied to the card: the host
            # holds one tensor, not the weights (a 2 GiB container runs the 9B)
            bcm = np.memmap(os.path.join(pack, "bcodes.bin"), dtype=np.uint8, mode="r")
            dpm = np.memmap(os.path.join(pack, "dpm.bin"), dtype=np.uint16, mode="r")
            dims = {}
            if self._full_layers:
                self.bc, self.dp = cp.zeros(bcm.size, dtype=cp.uint8), cp.zeros(dpm.size, dtype=cp.uint16)
                for name, rec in self.bi.items():
                    ns, P = rec["ne0"] // 4, rec["ne0"] // 128
                    o, d = rec["bc_off"], rec["dpm_off"] // 2
                    b, q = np.array(bcm[o:o + ns * rec["rows"]]), np.array(dpm[d:d + P * rec["rows"]])
                    dims.update(layout.repack({name: dict(rec, bc_off=0, dpm_off=0)}, b, q))
                    self.bc[o:o + b.size].set(b)
                    self.dp[d:d + q.size].set(q)
            else:
                # Compact arrays: only the selected tensors are uploaded, and the local offsets below are
                # what self.w indexes. This is the VRAM saving of a tandem split, not a view of the full pack.
                total_b = sum((rec["ne0"] // 4) * rec["rows"] for rec in self.bi.values())
                total_d = sum((rec["ne0"] // 128) * rec["rows"] for rec in self.bi.values())
                self.bc, self.dp = cp.zeros(total_b, dtype=cp.uint8), cp.zeros(total_d, dtype=cp.uint16)
                local, ob, od = {}, 0, 0
                for name, rec in self.bi.items():
                    ns, P = rec["ne0"] // 4, rec["ne0"] // 128
                    o, d = rec["bc_off"], rec["dpm_off"] // 2
                    b, q = np.array(bcm[o:o + ns * rec["rows"]]), np.array(dpm[d:d + P * rec["rows"]])
                    dims.update(layout.repack({name: dict(rec, bc_off=0, dpm_off=0)}, b, q))
                    self.bc[ob:ob + b.size].set(b)
                    self.dp[od:od + q.size].set(q)
                    local[name] = dict(rec, bc_off=ob, dpm_off=od * 2)
                    ob += b.size
                    od += q.size
                self.bi = local
            del bcm, dpm
        self.w = {n: (self.bc[self.bi[n]["bc_off"]:], self.dp[self.bi[n]["dpm_off"] // 2:], np.int32(R), np.int32(C))
                  for n, (R, C) in dims.items()}
        self.fl = file_to_card(os.path.join(pack, "f32.bin"), cp.float32)
        # Hadamard sign vectors, one per folded input width: D (norm outputs), NV*HK (GDN output), NH*HD (attention
        # output; 2048 = D on the 2B, 4096 != D on the 4B) and NFF (FFN down)
        sg = lambda w: cp.asarray(np.fromfile(os.path.join(pack, "signs_%d.f32" % w), dtype=np.float32))  # noqa: E731
        self.sD, self.sV, self.sA, self.sF = sg(self.D), sg(self.NV * self.HK), sg(self.NH * self.HD), sg(self.NFF)
        self.lora_hash, self.lora, self.lora_by_name, self.lora_args = None, None, {}, {}
        if lora is not None and lora[0]:
            self.load_lora(*lora)
        # cp.asarray stages each upload through pinned host memory and CuPy keeps those blocks: give them back (the
        # 9B weights left ~4 GB of host RAM pinned)
        cp.get_default_pinned_memory_pool().free_all_blocks()
        self.vocab = load_json(os.path.join(pack, "vocab.json"))
        z = lambda n, t=cp.float32: cp.zeros(n, dtype=t)  # noqa: E731
        Rh = VOCAB if self.hsl is None else self.hsl["Rp"]
        work = max(self.D, self.NFF, self.NV * self.HK)
        self.y, self.xp, self.h, self.xn, self.zv = z(max(Rh, self.D)), z(work), z(self.D), z(self.D), z(self.NV * self.HK)
        self.h2 = z(self.D)
        self.part = z(self.nsm * max(self.D, self.NFF, self.NV * self.HK))   # column-split GEMV partial sums
        self.qkv, self.cs = z(self.CONV_CH), z(self.CONV_CH)
        self.qkbuf, self.qkvbuf = z(2 * self.NK * self.HK), z(self.NHKV * self.HD)
        self.kn, self.qn, self.qr, self.kro = z(self.NHKV * self.HD), z(self.NH * 2 * self.HD), z(self.NH * self.HD), z(self.NHKV * self.HD)
        self.fo, self.fo6 = z(self.NH * self.HD), z(self.NFF)
        self.outgdn, self.att, self.ffg, self.ffu = z(self.NV * self.HK), z(self.NH * self.HD), z(self.NFF), z(self.NFF)
        self.gb, self.gg, self.gout = z(self.NV), z(self.NV), z(self.NV * self.HK)
        # fit the context into the memory that is left (a 9B on a 4 GB card, a 2B on a 1 GB card): bytes per position
        # = K/V cache (fp16) + attention scores + attention partials + RoPE tables
        from . import chunk1 as _chunk1
        if self._full_layers:
            _chunk1.reserve(self)                  # the chunked prompt path's buffers, before the context fit
        else:
            self.batch_max = 1                     # a tandem engine feeds one token per backend call
        # Only the attention layers this engine owns hold K/V here. A tandem's GPU owner loads a subset, so
        # charging it for every layer of the model reduced the context more than the memory actually allowed
        # (a 27B context of 24,576 tokens, with the CPU owning 8 layers, was cut to 17,664 tokens).
        owned_attn = self.NATT if self._full_layers else sum(1 for il in self.layers if il in self._kvi)
        per_pos = (owned_attn * 2 * self.NHKV * self.HD * 2 + self.NH * 4 + (self.NH * self.HD * 4) // 256
                   + self.dims["rope_dim"] * 4)
        free = cp.cuda.runtime.memGetInfo()[0] + cp.get_default_memory_pool().free_bytes()
        budget = free - int(os.environ.get("KINDI_MEM_RESERVE_MB", "96")) * 2 ** 20
        fit = max(0, budget) // per_pos // 256 * 256
        if fit < self.ctx:
            if fit < 1024:
                raise SystemExit("kindi: not enough GPU memory for this model: %d MiB free after the weights"
                                 % (free // 2 ** 20))
            log("context reduced from %d to %d tokens to fit %d MiB of free GPU memory" % (self.ctx, fit, free // 2 ** 20))
            self.ctx = fit
        self.sbuf = z(self.NH * self.ctx)
        self.apart = z(((self.ctx + 255) // 256) * self.NH * self.HD)   # attention partials: NH x HD per 256-position chunk
        self.aout = cp.zeros(1, dtype=cp.int32)
        th = np.arange(self.ctx, dtype=np.float64)[:, None] * self.inv_freq[None, :]
        self.cos_t = cp.asarray(np.cos(th).astype(np.float32))
        self.sin_t = cp.asarray(np.sin(th).astype(np.float32))
        self._rope = None                 # rows rewritten in place for image prompts (rope_slots)
        # recurrent (GDN) state for the 18 GDN layers; fp16 K/V cache for the 6 attention layers
        interval = self.dims["full_attention_interval"]
        self.M = [None] * self.NL
        self.conv = [None] * self.NL
        for il in self.layers:
            self.M[il] = cp.zeros((self.NV, self.HK, self.HK) if (il + 1) % interval else (1,), dtype=cp.float32)
            self.conv[il] = z(3 * self.CONV_CH)
        self.Kc = [None] * self.NATT
        self.Vc = [None] * self.NATT
        for il in self.layers:
            if il in self._kvi:
                self.Kc[self._kvi[il]] = cp.zeros((self.ctx, self.NHKV, self.HD), dtype=cp.float16)
                self.Vc[self._kvi[il]] = cp.zeros((self.ctx, self.NHKV, self.HD), dtype=cp.float16)
        self.shortlist = 0                 # > 0: fast head over this many clusters
        if self.hsl is not None:
            m = self.hsl
            self.hs_cent = cp.asarray(m["cent"])
            self.hs_permtok, self.hs_permtok_h, self.hs_permpos = cp.asarray(m["permtok"]), m["permtok"], m["permpos"]
            self.hs_gstart, self.hs_gcount = cp.asarray(m["gstart"]), cp.asarray(m["gcount"])
            self.hs_glist = cp.zeros(m["Rp"] // 16, dtype=cp.int32)
            self.hs_yc = z(m["Rp"])
            self.hs_tokc = cp.zeros(m["Rp"], dtype=cp.int32)
        self.ylog, self.ylog_n, self.ylog_map = self.y, VOCAB, None
        log("engine ready: ctx %d, head %s (%.1fs)" % (self.ctx, "reordered" if self.hsl else "plain", time.time() - t0))

    # ------------------------------------------------------------------------------------------- helpers
    def f32(self, name):
        v = self._f32.get(name)              # cached: a fresh view per call costs Python time on every launch
        if v is None:
            rec = self.idx["tensors"][name]
            off = rec["f32_off"] // 4
            v = self._f32[name] = self.fl[off:off + rec["rows"] * rec["ne0"]]
        return v

    def load_lora(self, key, tensors):
        """A LoRA adapter (kindi.lora.resolve): per GEMV call of adapted tensors, their folded A' rows and their B'
        rows concatenated (ranks padded to a common multiple of 8), for one k_lora launch after the GEMV. The chunked
        prompt path (kindi.chunk1) reads the same arrays per tensor (lora_by_name)."""
        calls = []
        for il in range(self.NL):
            p = "blk.%d." % il
            if (il + 1) % self.dims["full_attention_interval"] == 0:
                calls += [(p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"), (p + "attn_output.weight",)]
            else:
                calls += [(p + "attn_qkv.weight", p + "attn_gate.weight"), (p + "ssm_out.weight",)]
            calls += [(p + "ffn_gate.weight", p + "ffn_up.weight"), (p + "ffn_down.weight",)]
        tensors = dict(tensors)
        merged = [n for n, v in tensors.items() if isinstance(v[0], str) and v[0] == "merge"]
        for n in merged:                          # ssm_alpha / ssm_beta: W += s B A in the fp32 copy on the card
            f = self.f32(n)
            f += cp.asarray(tensors.pop(n)[1].reshape(-1))
        left = set(tensors)
        self.lora, nbytes = {}, 0
        for names in calls:
            have = [i for i, n in enumerate(names) if n in tensors]
            if not have:
                continue
            left -= {names[i] for i in have}
            C = int(self.w[names[have[0]]][3])
            rc = -(-max(tensors[names[i]][0].shape[0] for i in have) // 8) * 8
            if rc * len(have) > 256:
                raise SystemExit("kindi: adapter on %s does not fit one k_lora launch (rank x tensors <= 256)"
                                 % names[have[0]])
            A = np.zeros((len(have) * rc, C), dtype=np.float16)
            Bs, Rs = [], []
            for k, i in enumerate(have):
                a, b = tensors[names[i]]
                A[k * rc:k * rc + a.shape[0]] = a
                bp = np.zeros((b.shape[0], rc), dtype=np.float16)
                bp[:, :b.shape[1]] = b
                Bs.append(bp)
                Rs.append(b.shape[0])
            B = np.concatenate(Bs)
            B = np.concatenate([B, np.zeros((-len(B) % 32, rc), dtype=np.float16)])    # 32-row tiles (k_lora)
            B = B.reshape(-1, 32, rc // 8, 8).transpose(0, 2, 1, 3)
            Ad, Bd = cp.asarray(A), cp.asarray(np.ascontiguousarray(B))
            nbytes += Ad.nbytes + Bd.nbytes
            lo = (have, Ad, np.int32(len(have) * rc), np.int32(rc), Bd, Rs)
            self.lora[tuple(names)] = lo
            r0 = 0
            for k, i in enumerate(have):
                self.lora_by_name[names[i]] = (lo, k, r0)
                r0 += Rs[k]
        if left:
            raise SystemExit("kindi: the adapter has tensors Kindi does not adapt: %s" % ", ".join(sorted(left)[:4]))
        self.lora_hash = key
        # k_lora2: the down products split over the grid, 2 blocks of 512 threads per multiprocessor (all resident:
        # its grid barrier needs that); k_lora: every block repeats them. One multiprocessor (K420) has nothing to
        # split: k_lora (4B r16 write 9.06 vs 8.67 tok/s); more (K1200: 35.9 vs 33.2): k_lora2. KINDI_LORA_KERNEL=1|2
        nmp = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["multiProcessorCount"]
        self.lora_kern = int(os.environ.get("KINDI_LORA_KERNEL", "1" if nmp == 1 else "2"))
        self.lora_grid = min(int(os.environ.get("KINDI_LORA_BLOCKS", "0")) or 2 * nmp, 2 * nmp)
        self.lora_tp = cp.zeros(256 * 64, dtype=cp.float32)
        self.lora_bar = cp.zeros(1, dtype=cp.uint64)
        self.log("LoRA adapter %s: %d tensors in %d launches per token, %.1f MiB%s" % (
            key, len(tensors), len(self.lora), nbytes / 2 ** 20,
            ", %d merged into fp32 weights" % len(merged) if merged else ""))

    def lora_add(self, lo, x, outs):
        """k_lora for one adapted GEMV call. The argument tuple is kept per call site (the same input and output
        buffers every token), so the per-token Python cost is one dict lookup and the launch."""
        key = (id(lo), id(x)) + tuple(id(o) for o in outs)
        args = self.lora_args.get(key)
        if args is None:
            have, A, NR, rc, B, Rs = lo
            ys = [outs[i] for i in have] + [outs[have[0]]] * (3 - len(have))
            Rs = [np.int32(R) for R in Rs] + [np.int32(0)] * (3 - len(have))
            args = (x, np.int32(A.shape[1]), A, NR, rc, B, ys[0], Rs[0], ys[1], Rs[1], ys[2], Rs[2])
            if self.lora_kern == 2:
                nw = self.lora_grid * 16
                args += (self.lora_tp, self.lora_bar, np.int32(max(1, min(64, nw // int(NR)))))
            self.lora_args[key] = args
        if self.lora_kern == 2:
            self.k.k_lora2((self.lora_grid,), (512,), args)
        else:
            self.k.k_lora((self.nsm,), (1024,), args)

    def lora_rows(self, name):
        """(A' [r][C] fp32, B' [R][r] fp32) of one adapted tensor, or None (the chunked prompt path; made per call:
        a few hundred KB)"""
        e = self.lora_by_name.get(name)
        if e is None:
            return None
        (have, A, NR, rc, B, Rs), k, r0 = e
        rc = int(rc)
        Bu = B.transpose(0, 2, 1, 3).reshape(-1, rc)[r0:r0 + Rs[k]]
        return A[k * rc:(k + 1) * rc].astype(cp.float32), Bu.astype(cp.float32)

    def gemv(self, names, x, outs, parts_ok=False):
        """Up to three ternary tensors with the same input in one launch (+ their adapter, if any)."""
        lo = self.lora.get(tuple(names)) if self.lora else None
        a = [self.w[n] for n in names]
        args = []
        for i in range(3):
            if i < len(a):
                args += [a[i][0], a[i][1], outs[i], a[i][2]]
            else:
                args += [a[0][0], a[0][1], outs[0], np.int32(0)]
        R0, C = int(a[0][2]), int(a[0][3])
        if self.k.k_g4t is not None and C % 512 == 0 and all(int(t[2]) % 4 == 0 and int(t[2]) <= 65536 for t in a):
            rmax = max(int(t[2]) for t in a)
            self.k.k_g4t(((rmax // 4 + 7) // 8, len(a)), (256,), tuple(args) + (x, a[0][3]))
            if lo is not None:
                self.lora_add(lo, x, outs)
            return 1
        if self.k.k_g4q is not None and (self.k.g4mode == "1" or self.D in (2560, 4096)) and C % 512 == 0 and all(int(t[2]) % 4 == 0 and int(t[2]) <= 65536 for t in a):
            rmax = max(int(t[2]) for t in a)
            # warps per row quad: the fewest that give every SM at least 4 blocks (small matrices), at most one per
            # 512-column phase (KINDI_G4Q_NS fixes it)
            ns = int(os.environ.get("KINDI_G4Q_NS", "1"))    # (0: the auto split; it measured no faster on a 3080)
            if not ns:
                ns, quads = 1, rmax // 4
                while ns < 8 and ns * 2 <= C // 512 and (quads * ns + 7) // 8 * len(a) < 4 * self.nsm:
                    ns *= 2
            per = 8 // ns
            self.k.k_g4q(((rmax // 4 + per - 1) // per, len(a)), (256,), tuple(args) + (x, a[0][3], np.int32(ns)))
            if lo is not None:
                self.lora_add(lo, x, outs)
            return 1
        if self.k.k_g4v is not None and C % 512 == 0 and all(int(t[2]) % 4 == 0 and int(t[2]) <= 65536 for t in a):
            # (not the output head: there k_g4's persistent blocks read at 611 GB/s on a 3080, k_g4v at 270)
            rmax = max(int(t[2]) for t in a)
            self.k.k_g4v(((rmax // 4 + 7) // 8, len(a)), (256,), tuple(args) + (x, a[0][3]))
            if lo is not None:
                self.lora_add(lo, x, outs)
            return 1
        if len(a) == 1 and self.nsm > 1 and (R0 >> 4) < self.split_groups * self.nsm and (C >> 9) >= self.nsm:
            # few row groups for many columns (the 4B's 2560-row outputs): each block takes 1/nsm of the columns of
            # every row, so a phase has 4x the work for the same table build and barriers; then add the parts
            args[2] = self.part
            self.k.k_g4((1, self.nsm), (1024,), tuple(args) + (x, a[0][3]))
            if parts_ok and lo is None:           # the next rmsfold adds the parts (a block output in self.part)
                return self.nsm
            self.k.k_sumparts(((R0 + 255) // 256,), (256,), (self.part, outs[0], np.int32(R0), np.int32(self.nsm)))
            if lo is not None:
                self.lora_add(lo, x, outs)
            return 1
        self.k.k_g4((self.nsm,), (1024,), tuple(args) + (x, a[0][3]))
        if lo is not None:
            self.lora_add(lo, x, outs)
        return 1

    def fold_args(self, width):
        """Hadamard blocks above 512: the fold kernels do 512-point chunks on all SMs (HB = -512, unscaled) and
        k_fwht_hi finishes the block. Returns (grid, HB argument)."""
        if self.HB > 512:
            return (width // 512,), np.int32(-512)
        return (width // self.HB,), np.int32(self.HB)

    def fold_hi(self, buf, width):
        if self.HB > 512:
            self.k.k_fwht_hi(((width // 512 // (self.HB // 512) * 512 + 255) // 256,), (256,),
                             (buf, np.int32(self.HB), np.int32(width)))

    def rmsfold(self, x, wname):
        """RMS norm + Hadamard fold of the residual stream (self.h; x is ignored). If a block left its output in
        self.y, the kernel adds it first (that block's residual add, fused here) and writes the sum to the second
        buffer, which then becomes self.h."""
        grid, hb = self.fold_args(self.D)
        self.k.k_rmsfold(grid, (512,), (self.h, self.part if self.pending > 1 else self.y, self.h2,
                                        self.f32(wname), self.sD, self.xn,
                                        self.xp, np.int32(self.D), np.int32(self.pending), hb))
        self.fold_hi(self.xp, self.D)
        if self.pending:
            self.h, self.h2 = self.h2, self.h
        self.pending = 0
        return self.xn

    def rms_rows(self, x, wname, rows, n, out):
        self.k.k_rmsw(((rows + 7) // 8,), (256,), (x, self.f32(wname), out, np.int32(n), np.int32(rows)))
        return out

    @staticmethod
    def _select_layers(bi, layers, embed, head, head_name):
        """The tensor records this backend needs, for a partial layer range."""
        prefixes = tuple("blk.%d." % il for il in layers)
        out = {name: rec for name, rec in bi.items() if name.startswith(prefixes)}
        if embed:
            out["token_embd.weight"] = bi["token_embd.weight"]
        if head:
            out[head_name] = bi[head_name]
        return out

    def reset(self):
        for a in self.M + self.conv + self.Kc + self.Vc:
            if a is not None:
                a.fill(0)

    def _require_full_layers(self, what):
        if not self._full_layers:
            raise RuntimeError("kindi: %s needs the full layer set; use begin/layer/finish" % what)

    def embed(self, tok):
        if not self.need_embed:
            raise RuntimeError("kindi: this engine does not own the embedding")
        a = self.w["token_embd.weight"]
        # the embedding rows are in cluster order only when the head is the tied embedding
        row = int(self.hs_permpos[tok]) if self.hsl is not None and self.head_name == "token_embd.weight" else int(tok)
        self.k.k_deq_emb3((1,), (1024,), (a[0], a[1], self.sD, self.h, np.int32(row), np.int32(self.D), np.int32(self.HB)))
        return self.h

    # ------------------------------------------------------------------------------------------- blocks
    def gdn(self, il, h):
        p = "blk.%d." % il
        xn = self.rmsfold(h, p + "attn_norm.weight")
        self.gemv([p + "attn_qkv.weight", p + "attn_gate.weight"], self.xp, [self.qkv, self.zv])
        if self.fuse_gdn:
            self.k.k_gdn_pro((self.NK + self.NV,), (256,),
                             (self.qkv, self.conv[il], self.f32(p + "ssm_conv1d.weight"), self.cs, np.int32(self.CONV_CH),
                              self.qkbuf, np.int32(self.NK), xn, self.f32(p + "ssm_beta.weight"),
                              self.f32(p + "ssm_alpha.weight"), self.f32(p + "ssm_dt.bias"), self.f32(p + "ssm_a"),
                              self.gb, self.gg, np.int32(self.D)))
        else:
            self.k.k_gdn_gates((self.NV,), (256,), (xn, self.f32(p + "ssm_beta.weight"), self.f32(p + "ssm_alpha.weight"),
                                                 self.f32(p + "ssm_dt.bias"), self.f32(p + "ssm_a"), self.gb, self.gg,
                                                 np.int32(self.D)))
            self.k.k_gdn_conv(((self.CONV_CH + 255) // 256,), (256,),
                              (self.qkv, self.conv[il], self.f32(p + "ssm_conv1d.weight"), self.cs, np.int32(self.CONV_CH)))
            self.k.k_l2w((4,), (256,), (self.cs, self.qkbuf, np.int32(self.HK), np.int32(2 * self.NK)))
        self.k.k_gdn_delta((self.NV,), (self.HK,), (self.M[il], self.qkbuf[:self.NK * self.HK], self.qkbuf[self.NK * self.HK:], self.cs[2 * self.NK * self.HK:],
                                          self.gg, self.gb, self.gout, np.float32(1.0 / np.sqrt(self.HK)), np.int32(self.NK)))
        grid, hb = self.fold_args(self.NV * self.HK)
        if self.fuse_gdn:
            self.k.k_gdn_epi(((self.NV * self.HK) // 512,), (512,),
                             (self.gout, self.f32(p + "ssm_norm.weight"), self.zv, self.sV, self.xp,
                              np.int32(self.NK), np.int32(self.NV // self.NK), hb))
        else:
            outn = self.rms_rows(self.gout, p + "ssm_norm.weight", self.NV, self.HK, self.outgdn)
            self.k.k_smfold(grid, (512,), (self.zv, outn, self.sV, self.xp, np.int32(self.HK), np.int32(self.NK), np.int32(self.NV // self.NK), hb))
        self.fold_hi(self.xp, self.NV * self.HK)
        npart = self.gemv([p + "ssm_out.weight"], self.xp, [self.y], parts_ok=True)
        self.pending = npart
        return h

    def attn(self, il, h, pos, kvi):
        p = "blk.%d." % il
        self.rmsfold(h, p + "attn_norm.weight")
        self.gemv([p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"], self.xp,
                  [self.qn, self.kro, self.qkvbuf])
        cs, sn = self.cos_t[pos], self.sin_t[pos]
        if self.fuse_attn:
            self.k.k_att_pro((self.NH + self.NHKV,), (256,),
                             (self.qn, self.kro, self.qkvbuf, self.f32(p + "attn_q_norm.weight"),
                              self.f32(p + "attn_k_norm.weight"), cs, sn, self.qr, self.Kc[kvi][pos],
                              self.Vc[kvi][pos], np.int32(self.NH)))
        else:
            Kn = self.rms_rows(self.kro, p + "attn_k_norm.weight", self.NHKV, self.HD, self.kn)
            qc = self.qn.reshape(self.NH, 2 * self.HD)[:, :self.HD].copy()
            q = self.rms_rows(qc, p + "attn_q_norm.weight", self.NH, self.HD, self.fo)
            self.k.k_rope((self.NH,), (256,), (q, cs, sn, self.qr, np.int32(self.HD)))
            self.k.k_rope((self.NHKV,), (256,), (Kn, cs, sn, self.kro, np.int32(self.HD)))
            self.Kc[kvi][pos] = self.kro.reshape(self.NHKV, self.HD)
            self.Vc[kvi][pos] = self.qkvbuf.reshape(self.NHKV, self.HD)
        n = pos + 1
        nch = (n + 255) // 256
        Kall, Vall = self.Kc[kvi][:n], self.Vc[kvi][:n]
        self.k.k_attn_s4w((self.NHKV, min(32, (n + 31) // 32)), (256,), (Kall, self.qr, self.sbuf, np.int32(n), np.int32(self.NHKV)))
        self.k.k_softmax_rows((self.NH,), (256,), (self.sbuf, np.int32(n)))
        self.k.k_attn_v4p((self.NHKV, 1, nch), (128,), (self.sbuf, Vall, self.apart, np.int32(n), np.int32(self.NH), np.int32(self.NHKV)))
        self.k.k_attn_comb((self.NH,), (256,), (self.apart, self.qn, self.att, np.int32(nch), np.int32(self.NH)))
        grid, hb = self.fold_args(self.NH * self.HD)
        self.k.k_fold_fwht(grid, (512,), (self.att, self.sA, self.xp, hb))
        self.fold_hi(self.xp, self.NH * self.HD)
        npart = self.gemv([p + "attn_output.weight"], self.xp, [self.y], parts_ok=True)
        self.pending = npart
        return h

    def ffn(self, il, h):
        p = "blk.%d." % il
        self.rmsfold(h, p + "post_attention_norm.weight")
        self.gemv([p + "ffn_gate.weight", p + "ffn_up.weight"], self.xp, [self.ffg, self.ffu])
        grid, hb = self.fold_args(self.NFF)
        self.k.k_smfold(grid, (512,), (self.ffg, self.ffu, self.sF, self.fo6, np.int32(0), np.int32(0), np.int32(0), hb))
        self.fold_hi(self.fo6, self.NFF)
        npart = self.gemv([p + "ffn_down.weight"], self.fo6, [self.y], parts_ok=True)
        self.pending = npart
        return h

    def body(self, tok, pos):
        self._require_full_layers("body")
        if pos >= self.ctx:
            raise OverflowError("position %d is past the context (%d)" % (pos, self.ctx))
        h = self.embed(tok)
        self.pending = 0
        kvi = 0
        for il in range(self.NL):
            if (il + 1) % self.dims["full_attention_interval"] == 0:
                h = self.attn(il, h, pos, kvi)
                kvi += 1
            else:
                h = self.gdn(il, h)
            h = self.ffn(il, h)
        return h

    def feed(self, tok, pos):
        """A prompt token whose logits are not needed."""
        self.body(tok, pos)

    def feed_batch(self, toks, pos):
        """Prompt tokens pos ..: whole chunks through kindi.chunk1 (KINDI_CHUNK=0: off), the rest one by one."""
        from . import chunk1 as _chunk1
        _chunk1.feed_batch(self, toks, pos)

    def step(self, tok, pos):
        h = self.body(tok, pos)
        self.rmsfold(h, "output_norm.weight")
        return self.head()

    # ------------------------------------------------------------------------------------------- tandem handoff
    def begin(self, tok):
        """Embed one token into self.h; the layer() calls that follow run a partial layer range."""
        if not self.need_embed:
            raise RuntimeError("kindi: this engine does not own the embedding")
        self.h = self.embed(tok)
        self.pending = 0

    def layer(self, il, pos):
        """Run one complete block on self.h, which holds the full residual entering the block."""
        il = int(il)
        if il not in self._layer_set:
            raise IndexError("layer %d is not owned by this engine" % il)
        if not 0 <= pos < self.ctx:
            raise OverflowError("position %d is past the context (%d)" % (pos, self.ctx))
        if il in self._kvi:
            self.attn(il, self.h, pos, self._kvi[il])
        else:
            self.gdn(il, self.h)
        self.ffn(il, self.h)

    def flush(self):
        """Materialize the residual add left in self.y by the last GDN/attention/FFN output."""
        if self.pending:
            if self.pending > 1:
                self.k.k_sumparts(((self.D + 255) // 256,), (256,), (self.part, self.y, np.int32(self.D),
                                                                         np.int32(self.pending)))
            self.h += self.y[:self.D]
            self.pending = 0

    def finish(self):
        """Apply the output norm and exact head to the residual after a partial layer range."""
        if not self.need_head:
            raise RuntimeError("kindi: this engine does not own the output head")
        self.flush()
        self.rmsfold(self.h, "output_norm.weight")
        return self.head()

    def get_hidden(self):
        """Copy the residual after the last layer to a NumPy array for the other backend."""
        self.flush()
        return cp.asnumpy(self.h).copy()

    def rope_slots(self):
        """the multimodal rope rows of this engine's slots (kindi/vision/ropeslots.py)"""
        if self._rope is None:
            from .vision.ropeslots import RopeSlots

            def put(dst, start, rows):            # a host-to-device copy into a contiguous row range: no kernel
                dst[start:start + len(rows)].set(np.ascontiguousarray(rows, dtype=np.float32))  # (none to compile on HIP)
            self._rope = RopeSlots(self.cos_t, self.sin_t, self.inv_freq, self.dims.get("rope_sections", [11, 11, 10]),
                                   put=put)
        return self._rope

    def feed_row(self, row, pos, head=False):
        """an input row (an image row from the vision tower) in place of a token's embedding at slot pos; head: return
        the greedy next token (the logits in self.ylog)"""
        self._require_full_layers("feed_row")
        if pos >= self.ctx:
            raise OverflowError("position %d is past the context (%d)" % (pos, self.ctx))
        self.set_hidden(row)
        kvi = 0
        h = self.h
        for il in range(self.NL):
            if (il + 1) % self.dims["full_attention_interval"] == 0:
                h = self.attn(il, h, pos, kvi)
                kvi += 1
            else:
                h = self.gdn(il, h)
            h = self.ffn(il, h)
        if not head:
            return None
        self.rmsfold(h, "output_norm.weight")
        return self.head()

    def set_hidden(self, values):
        """Accept the other backend's residual into this backend's layer input."""
        x = np.asarray(values, dtype=np.float32)
        if x.shape != (self.D,):
            raise ValueError("hidden state has shape %r, expected (%d,)" % (x.shape, self.D))
        self.h[:] = cp.asarray(x)
        self.pending = 0

    # ------------------------------------------------------------------------------------------- output head
    def head(self):
        """-> greedy next token id. Leaves the logits in self.ylog[:self.ylog_n], their argmax slot in self.aout and
        (reordered head) each slot's token id in self.ylog_map."""
        if not self.need_head:
            raise RuntimeError("kindi: this engine does not own the output head")
        a = self.w[self.head_name]
        if self.hsl is None:
            self.gemv([self.head_name], self.xp, [self.y])
            self.k.k_argmax((1,), (1024,), (self.y, np.int32(VOCAB), self.aout))
            self.ylog, self.ylog_n, self.ylog_map = self.y, VOCAB, None
            return int(self.aout[0])
        Rp = self.hsl["Rp"]
        M = self.shortlist
        if M <= 0 or M >= self.hsl["K"]:
            self.gemv([self.head_name], self.xp, [self.y])
            self.k.k_mask_neg((64,), (256,), (self.y, self.hs_permtok, np.int32(Rp)))
            self.k.k_argmax((1,), (1024,), (self.y, np.int32(Rp), self.aout))
            self.ylog, self.ylog_n, self.ylog_map = self.y, Rp, self.hs_permtok
            return int(self.hs_permtok_h[int(self.aout[0])])
        cs = self.hs_cent @ self.xp[:self.D]
        cs[self.hs_force] = 3.0e38                      # the special-token cluster is always in the shortlist
        sel = cp.argsort(-cs)[:M].astype(cp.int32)
        cnt = self.hs_gcount[sel]
        off = (cp.cumsum(cnt) - cnt).astype(cp.int32)
        ng = int(cnt.sum())
        self.k.k_expand((M,), (128,), (sel, self.hs_gstart, self.hs_gcount, off, self.hs_glist))
        zr = np.int32(0)
        self.k.k_g4l((self.nsm,), (1024,), (a[0], a[1], self.hs_yc, a[2], a[0], a[1], self.hs_yc, zr, a[0], a[1], self.hs_yc,
                                     zr, self.xp, a[3], self.hs_glist, np.int32(ng), self.hs_permtok, self.hs_tokc))
        n = ng * 16
        self.k.k_mask_neg((16,), (256,), (self.hs_yc, self.hs_tokc, np.int32(n)))
        self.k.k_argmax((1,), (1024,), (self.hs_yc, np.int32(n), self.aout))
        self.ylog, self.ylog_n, self.ylog_map = self.hs_yc, n, self.hs_tokc
        return int(self.hs_tokc[int(self.aout[0])])

    def generate(self, ids, n):
        """Greedy: the n tokens after the prompt ids (fresh state). The prompt goes through feed_batch (the chunk path
        for long prompts, as the server reads it), so kindi verify's long row tests that path."""
        self.reset()
        self.feed_batch(list(ids[:-1]), 0)
        pos = len(ids)
        out = [self.step(ids[-1], pos - 1)]
        while len(out) < n:
            out.append(self.step(out[-1], pos))
            pos += 1
        return out


PLAN_SMALL_HIP = ("gfx1151", "gfx1030")   # the AMD GPUs where the 2B / 4B / 9B take the plan engine (measured)


def tc_hp_for(man):
    """The activation precision the plan engine should use for this pack: "1", or None to leave the
    environment alone.

    A pack folded with Hadamard block 4096 (the 9B here) passes the tensor-core verify 4/4 only with the
    high-precision activations (about 14 bits instead of 8, same weight traffic); with the default ones one
    borderline prompt flips at token 36 (3/4), which is why `kindi/spec.py` refuses HB 4096 without them.
    Measured on the RTX 4060 Ti: 9B 4/4 at 122.6 tok/s against 74.6-80.0 on the plain engine. So for those
    packs the exact setting is the default rather than a flag every user has to find. An explicit
    `KINDI_TC_HP` always wins, including `0` (which then stops with the measured explanation).

    It is read once, when `kindi.spec` is imported, and caps the verify pass at T = 4, so a process that
    loads an HB-4096 pack first keeps that cap for any later pack.
    """
    if os.environ.get("KINDI_TC", "0") != "1" or "KINDI_TC_HP" in os.environ:
        return None
    try:
        hb = int(man.get("hadamard_block", 512))
    except (TypeError, ValueError):
        return None
    return "1" if hb == 4096 else None


def make_engine(pack, ctx=4096, clusters=None, log=print, lora=None, tandem="off", cpu_layers=None, gpu=None):
    """Engine on one GPU, or the two-card tensor parallel engine (kindi.tp) when the weights do not fit one card and
    two GPUs are present. KINDI_TP=1 / 0 forces the choice. tandem="cpu-first" or "gpu-first" splits the dense model
    between the CPU engine and one GPU engine."""
    if os.environ.get("KINDI_DEVICE", "gpu") == "intel":
        # KINDI_DEVICE=intel names no engine. Intel Arc runs through its own command (kindi arc, install.sh --gpu arc);
        # refuse loudly instead of silently running the CPU engine under an Intel name.
        raise SystemExit("kindi: KINDI_DEVICE=intel does not select an engine. Intel Arc cards run with "
                         "`install.sh --gpu arc` and `kindi arc`. Use KINDI_DEVICE=cpu for the CPU engine or the "
                         "default for an NVIDIA or AMD card.")

    mode = str(tandem or "off").strip().lower().replace("_", "-")
    if mode != "off":
        if os.environ.get("KINDI_DEVICE", "gpu") == "cpu" or cp is None:
            raise SystemExit("kindi: tandem needs a CUDA/ROCm GPU; KINDI_DEVICE=cpu is set or CuPy is missing")
        from .tandem import TandemEngine
        if clusters is not None:
            log("the fast head is not available in tandem mode: exact head")
        return TandemEngine(pack, ctx=ctx, cpu_layers=cpu_layers, mode=mode, log=log, gpu=gpu)
    from .packcheck import check, PackError
    if int(ctx or 0) <= 0:
        # issue #106: ctx 0 ("the largest context that fits") is sized by the Lightning and Nanbeige engines only;
        # here it reached the prompt cache as a zero divisor
        raise SystemExit("kindi: KINDI_CTX=%s (the largest context that fits) is not available for %s yet. "
                         "Set a context size instead, for example KINDI_CTX=65536" % (ctx, os.path.basename(pack.rstrip("/\\"))))
    try:
        check(pack, "size")                # B16: a pack file that changed size after kindi convert stops here
    except PackError as e:
        raise SystemExit("kindi: %s" % e)
    nogpu = _no_gpu() if os.environ.get("KINDI_DEVICE", "gpu") != "cpu" else None
    if os.environ.get("KINDI_DEVICE", "gpu") == "cpu" or nogpu:
        if os.environ.get("KINDI_DEVICE", "gpu") != "cpu":
            # B11: a container started without --gpus has no CUDA driver library, CuPy does not load, and the server
            # ran on the CPU without a word. Say so (KINDI_DEVICE=cpu, as the installer sets for the CPU, is quiet).
            _no_gpu_notice(nogpu, log)
        from .cpu import Engine as CPUEngine
        if clusters is not None:
            log("the fast head is not available on the CPU: exact head")
        if lora is not None and lora[0]:
            raise SystemExit("kindi: LoRA adapters need the GPU engine (not the CPU engine yet)")
        return CPUEngine(pack, ctx=ctx, log=log)
    from .sched import blocking_sync
    blocking_sync(log)                      # before the first CUDA call (KINDI_BLOCKING_SYNC=0: off)
    man = load_json(os.path.join(pack, "kindi_pack.json"))
    force = os.environ.get("KINDI_TP", "")
    weights = int(man.get("bcodes_bytes", 0)) + int(man.get("dpm_bytes", 0))
    two = cp.cuda.runtime.getDeviceCount() >= 2
    dims = man.get("dimensions", {})
    # the plan engine (kindi.tp) also runs on one card: it is the one that has the 27B's kernels (6 q heads per K/V
    # head, Hadamard blocks of 1024, q8_0 K/V)
    plan_model = dims.get("heads", 8) != 4 * dims.get("kv_heads", 2) or int(man.get("hadamard_block", 512)) == 1024
    # AMD GPUs with many CUs (Strix Halo, gfx1151): the 2B, 4B and 9B (512- and 4096-point folds) also run faster on
    # the plan engine's 5-trit products (2B write 173 -> 259, 9B 52 -> 89 tokens/s); the Radeon PRO W6800 (gfx1030,
    # 60 CUs): 2B write 209 -> 253, read 2,164 -> 4,463 tokens/s at 512
    if cp.cuda.runtime.is_hip and int(man.get("hadamard_block", 512)) in (512, 4096) and not two:
        arch = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id).get("gcnArchName", b"")
        arch = (arch.decode() if isinstance(arch, bytes) else str(arch)).split(":")[0]
        plan_model = plan_model or arch in PLAN_SMALL_HIP
    if force == "1" or (force != "0" and (plan_model or (two and weights > 0.9 * cp.cuda.runtime.memGetInfo()[1]))):
        hp = tc_hp_for(man)
        if hp is not None:
            os.environ["KINDI_TC_HP"] = hp         # before kindi.spec is imported: it reads this once
            log("Hadamard block 4096: high-precision activations on (token-exact; "
                "KINDI_TC_HP=0 asks for the int8 activations, which matched 1 of 4 prompts on an RTX 3080)")
        from .tp import TPEngine
        from . import spec
        spec.install(log)                       # KINDI_TC=1: tensor-core plans (one sm_80+ card); no-op otherwise
        if clusters is not None:
            log("the fast head is not available with two cards: exact head")
        if lora is not None and lora[0]:
            raise SystemExit("kindi: LoRA adapters need the single-card engine (not the plan engine yet)")
        return TPEngine(pack, ctx=ctx, log=log)
    # U3: a card another process holds stops here with the holders named, not as a CuPy traceback
    from . import vramguard
    vramguard.check((weights >> 20) + vramguard.MARGIN_MIB, "this model's weights", log=log)
    try:
        return Engine(pack, ctx=ctx, clusters=clusters, log=log, lora=lora)
    except cp.cuda.memory.OutOfMemoryError as e:
        free = cp.cuda.runtime.memGetInfo()
        vramguard.check(10 ** 9, "the weights and a %d-token context (%s)" % (ctx, str(e).split(".")[0]), log=log)
        raise SystemExit("kindi: out of GPU memory loading the model (%d MiB free): %s" % (free[0] >> 20, e))
