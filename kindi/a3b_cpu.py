"""Qwen3.6-35B-A3B and Ornith-1.5-35B-A3B (GGUF qwen35moe) on the CPU alone, with no card.

The Flash-Next CPU engine (kindi/fn_cpu.py: fncpu.c's repacked weights and AVX2 kernels, fnmodel.c's forward pass on
the thread pool of moe_cpu.c) built with FM_A3B, the qwen35moe layer shape:
- one residual stream with RMSNorm before each block (attn_norm, post_attention_norm, output_norm);
- Gated DeltaNet with 16 QK and 32 V heads of 128, its gated norm multiplied by SiLU(z);
- dense gated attention, 16 Q and 2 KV heads of 256, rotary on 64 dims (no sparse block selection, no indexer);
- 256 experts (top 8, softmax then renormalized) of 512 and one shared expert with a sigmoid gate; no n-gram table.

The routed experts are K-quants (Q4_K, and Q6_K in half of Ornith's down matrices): fncpu.c repacks Q4_K into its
K4 form (the file's 4-bit codes, the 6-bit scales and mins kept) and Q6_K into K8, with the same integer codes.

The MTP head: Ornith's file has it as its last block (nextn_predict_layers = 1: blk.40 with nextn.eh_proj,
nextn.enorm, nextn.hnorm, nextn.shared_head_norm); for Qwen3.6, qwen35moe-mtp.gguf next to the model
(kindi/qwen35moe_mtp_import.py). Both become the engine's head: h = fc([norm_emb(embedding); norm_hid(hidden)]),
one decoder layer (gated full attention and the MoE), a final norm, and the main output head on the draft vocabulary.

The math is kindi/qwen35moe_ref.py's (the fp32 reference); the gate is a black-box llama.cpp CPU run on the same file."""
import json
import os
import time

import numpy as np

from . import fn_cpu as F

T_NAMES = {"attn_qkv": "qkv", "attn_gate": "z", "ssm_beta": "beta", "ssm_alpha": "alpha", "ssm_out": "sout",
           "attn_q": "q", "attn_k": "k", "attn_v": "v", "attn_output": "o", "ffn_gate_inp": "router",
           "ffn_gate_shexp": "sg", "ffn_up_shexp": "su", "ffn_down_shexp": "sd", "ffn_gate_exps": "eg",
           "ffn_up_exps": "eu", "ffn_down_exps": "ed"}
V_NAMES = {"attn_norm": "ha_norm", "post_attention_norm": "hf_norm", "ssm_conv1d": "conv", "ssm_a": "ssm_a",
           "ssm_dt.bias": "dt", "ssm_norm": "ssm_norm", "attn_q_norm": "qn", "attn_k_norm": "kn",
           "ffn_gate_inp_shexp": "shg"}
# the router in fp32 (its picks decide which experts run): KINDI_A3B_EXACT_ROUTER=0 quantizes it as the other matrices
EXACT_ROUTER = os.environ.get("KINDI_A3B_EXACT_ROUTER", "1") != "0"


def _expert_mode(t, Q):
    """KINDI_A3B_EXPERTS: ram (repacked into RAM), file (read in place from the mapped file; the page cache holds
    them), nvme (an expert store with a RAM budget, KINDI_XS_GB). Default: ram when RAM has room for every expert
    plus a margin, else file."""
    m = os.environ.get("KINDI_A3B_EXPERTS", "auto")
    if m in ("ram", "file", "nvme"):
        return m
    from . import hostram
    need = sum(Q.nbytes(ty, int(np.prod(ne))) for n, (ty, ne, mm, off) in t.items() if "_exps." in n)
    avail = hostram.available()
    return "ram" if avail is None or avail > need + 4e9 else "file"


def _mtp_file(path):
    """the separate MTP head file for a model without a built-in one: KINDI_FNCPU_MTP (a path, or 0: none), else
    qwen35moe-mtp.gguf next to the model"""
    env = os.environ.get("KINDI_FNCPU_MTP", "")
    if env == "0":
        return None
    if env and os.path.exists(env):
        return env
    near = os.path.join(os.path.dirname(os.path.abspath(path)), "qwen35moe-mtp.gguf")
    return near if os.path.exists(near) else None


class Model(F.Model):
    """qwen35moe on the CPU: the interface of kindi.fn_cpu.Model (forward, logits, drafted, prof)"""

    DRAFT_PMIN = 0.5      # the CPU drafter's confidence threshold (R1 sweep: +2.6% write, replies the same)

    def __init__(self, path, ctx=8192, cpus=None, log=print, mtp=None):
        from .gguf import GGUF
        from . import qwen4exp_quant as Q
        from .qwen4exp_ref import shards
        t0 = time.time()
        if F._lib is not None and F.VARIANT != "qwen35moe":
            raise RuntimeError("a Flash-Next model is loaded in this process")
        F.VARIANT = "qwen35moe"
        F.pool(cpus)
        L = F.lib()
        F._setup_model_api(L)
        self.L = L
        t, kv, self._keep = {}, {}, []
        for p in shards(path):
            g = GGUF(p)
            mm = np.memmap(p, np.uint8, mode="r")
            self._keep.append(mm)
            kv.update(g.kv)
            for name, ne, ty, off in g.tensors:
                t[name] = (ty, list(ne), mm, g.data_start + off)
        a = kv.get("general.architecture")
        if a != "qwen35moe":
            raise ValueError("not a qwen35moe file: %s" % a)
        g_ = lambda k, d=None: kv.get("%s.%s" % (a, k), d)     # noqa: E731
        self.n_mtp = int(g_("nextn_predict_layers", 0) or 0)
        # an in-file MTP block (Ornith-1.5: blk.40) is the drafter only. Ornith's CPU gate against llama.cpp (the
        # gate reference, tools/ornith_gate_ref.jsonl): 198 of 206, 8 near-tie misses (granite, 11-29)
        self.nl = int(g_("block_count")) - self.n_mtp
        H = int(g_("embedding_length"))
        if H != 2048 or int(g_("expert_count")) != 256 or int(g_("expert_used_count")) != 8 \
                or int(g_("attention.key_length")) != 256 or int(g_("rope.dimension_count")) != 64:
            raise ValueError("fncpu (FM_A3B) is built for the 35B-A3B shape; this file differs")
        self.V = t["output.weight"][1][1]
        self.m = L.fm_new(self.nl, int(ctx), self.V, float(g_("attention.layer_norm_rms_epsilon")),
                          float(g_("rope.freq_base")))
        self.ctx = int(ctx)
        self.H = H
        nbytes = 0

        def raw(name, tt=t):
            ty, ne, mm, off = tt[name]
            return mm[off:off + Q.nbytes(ty, int(np.prod(ne)))]

        def vec(name, tt=t):
            ty, ne, mm, off = tt[name]
            v = np.ascontiguousarray(Q.decode(ty, raw(name, tt).tobytes(), int(np.prod(ne))).astype(np.float32))
            self._keep.append(v)
            return v.ctypes.data

        self.experts = _expert_mode(t, Q)
        log("A3B CPU: routed experts %s" % {"ram": "repacked into RAM", "file": "read in place from the mapped file",
                                            "nvme": "streamed from the file into a RAM cache (expert store)"}[
                                                self.experts])
        Q3K, Q4K, Q6K = 11, 12, 14

        def tensor(name, tt=t):
            ty, ne, mm, off = tt[name]
            C, R, E = ne[0], ne[1], (ne[2] if len(ne) > 2 else 1)
            key = name.split(".")[-2] if name.endswith(".weight") else ""
            if key == "ffn_gate_inp" and EXACT_ROUTER:
                T = F.Tensor.exact(ty, raw(name, tt), R, C)
            elif E > 1 and self.experts != "ram" and ty in (Q3K, Q4K, Q6K) and tt is t:
                T = F.Tensor.file(ty, raw(name, tt), R, C, E)
            else:
                T = F.Tensor(ty, raw(name, tt), R, C, E)
            self._keep.append(T)
            return T

        self._tensor, self._vec, self._raw = tensor, vec, raw
        for name in sorted(t):
            if not name.startswith("blk."):
                continue
            parts = name.split(".")
            l = int(parts[1])
            if l >= self.nl:
                continue                                    # (the built-in MTP block: _load_mtp)
            key = ".".join(parts[2:]).replace(".weight", "")
            ty, ne, mm, off = t[name]
            if key in T_NAMES and len(ne) >= 2:
                T = tensor(name)
                nbytes += T.bytes
                L.fm_set_t(self.m, l, F.S_SLOTS.index(T_NAMES[key]), T.h)
            elif key in V_NAMES:
                L.fm_set_v(self.m, l, F.V_SLOTS.index(V_NAMES[key]), vec(name))
            else:
                raise ValueError("fncpu (FM_A3B): unexpected tensor %s" % name)
        T = tensor("output.weight")
        nbytes += T.bytes
        L.fm_set_t(self.m, -1, F.S_SLOTS.index("head"), T.h)
        L.fm_set_v(self.m, -1, F.V_SLOTS.index("out_norm"), vec("output_norm.weight"))
        ety, ene, emm, eoff = t["token_embd.weight"]
        self._ple = [np.zeros(3, np.int64), np.zeros(16, np.int64), np.ones(16, np.int64)]
        L.fm_set_embd(self.m, emm.ctypes.data + eoff, ety, Q.nbytes(ety, ene[0]), None, 0, 0,
                      self._ple[0].ctypes.data, self._ple[1].ctypes.data, self._ple[2].ctypes.data,
                      int(kv.get("tokenizer.ggml.eos_token_id", 0)))
        self._t = t
        if self.experts == "nvme":
            self._start_store(t, Q, log)
        self.has_mtp = False
        if os.environ.get("KINDI_FNCPU_MTP", "") != "0":
            if self.n_mtp:
                nbytes += self._load_mtp_builtin(t, log)
            else:
                f = mtp or _mtp_file(path)
                if f:
                    nbytes += self._load_mtp_file(f, log)
        L.fm_reset(self.m)
        self.bytes = nbytes
        log("A3B CPU: %d layers repacked, %.1f GB, %d threads (%.0f s)" % (
            self.nl, nbytes / 1e9, sum(F._pool), time.time() - t0))

    # ---- the expert tier
    def _start_store(self, t, Q, log):
        """the expert store (kindi/xstore.c) over the main layers' experts: a RAM cache of KINDI_XS_GB (default 8)
        filled by direct reads of the file, with the next layer's predicted experts read ahead"""
        L = self.L
        files = {}
        for name, (ty, ne, mm, off) in t.items():
            if id(mm) not in files:
                files[id(mm)] = mm
                L.xs_add_file(mm.ctypes.data, mm.size, mm.filename.encode())
        for l in range(self.nl):
            p = "blk.%d." % l
            g, u, d = (t[p + "ffn_%s_exps.weight" % k] for k in ("gate", "up", "down"))
            ptr = lambda x: x[2].ctypes.data + x[3]      # noqa: E731
            per = lambda x: Q.nbytes(x[0], x[1][0] * x[1][1])   # noqa: E731
            sid = L.xs_add_layer(g[1][2], ptr(g), ptr(u), ptr(d), per(g), per(d))
            if sid < 0:
                raise RuntimeError("xstore: layer %d not registered (%d)" % (l, sid))
            L.fm_set_xs(self.m, l, sid)
        gb = float(os.environ.get("KINDI_XS_GB", "8"))
        n = L.xs_start(gb * 1e9, int(os.environ.get("KINDI_XS_THREADS", "16")),
                       int(float(os.environ.get("KINDI_XS_CHUNK_KB", "0")) * 1024))
        if n < 1:
            raise RuntimeError("xstore: start failed (%d)" % n)
        log("A3B CPU: expert store %.1f GB, %d experts in RAM at most" % (gb, n))

    def tier_stats(self):
        """the next-layer predictor's record (and the store's counters in nvme mode) since the last call"""
        a = np.zeros(3, np.float64)
        self.L.fm_xp_stats(a.ctypes.data)
        out = {"predicted_layers": int(a[0]), "predicted_used": int(a[1]), "predicted": int(a[2])}
        if self.experts == "nvme":
            v = np.zeros(16, np.int64)
            sec = np.zeros(2, np.float64)
            self.L.xs_stats(v.ctypes.data, sec.ctypes.data)
            keys = ["acquires", "hits", "pf_hits", "misses", "waits_pf", "fallbacks", "pf_issued", "pf_wasted",
                    "evictions", "reads", "read_fail", "bytes", "chunks", "slots", "pinned", "resident"]
            out.update(dict(zip(keys, v.tolist())))
            out["wait_s"], out["read_s"] = float(sec[0]), float(sec[1])
        return out

    # ---- the MTP head
    def _draft_head(self):
        """the main output head's rows for the draft vocabulary (kindi/qwen4exp-draft-vocab.json, the same tokenizer
        family; its first KINDI_MTP_VOCAB_N tokens, default all)"""
        vpath = os.environ.get("KINDI_MTP_VOCAB") or os.path.join(F.HERE, "qwen4exp-draft-vocab.json")
        ids = json.load(open(vpath))["ids"]
        nmax = int(os.environ.get("KINDI_MTP_VOCAB_N", "0") or 0)
        if nmax > 0:
            ids = ids[:nmax]
        ids = np.ascontiguousarray(np.array([i for i in ids if i < self.V], dtype=np.int32))
        from . import qwen4exp_quant as Q
        ty, ne, mm, off = self._t["output.weight"]
        rb = Q.nbytes(ty, ne[0])
        rows = np.asarray(mm[off:off + rb * ne[1]]).reshape(ne[1], rb)[ids]
        draft = F.Tensor(ty, np.ascontiguousarray(rows).reshape(-1), len(ids), ne[0], 1)
        self._keep.extend([draft, ids])
        return draft, ids

    def _set_layer(self, tt, pre, log):
        """the head's decoder layer (tensors pre + name in tt) as layer nl"""
        nbytes = 0
        for name in sorted(tt):
            if not name.startswith(pre) or ".nextn." in name:
                continue
            key = name[len(pre):].replace(".weight", "")
            ty, ne, mm, off = tt[name]
            if key in T_NAMES and len(ne) >= 2:
                T = self._tensor(name, tt)
                nbytes += T.bytes
                self.L.fm_set_t(self.m, self.nl, F.S_SLOTS.index(T_NAMES[key]), T.h)
            elif key in V_NAMES:
                self.L.fm_set_v(self.m, self.nl, F.V_SLOTS.index(V_NAMES[key]), self._vec(name, tt))
        return nbytes

    def _finish_mtp(self, emb, hid, nemb, nhid, onorm, log, what):
        draft, ids = self._draft_head()
        self.L.fm_set_mtp(self.m, emb.h, hid.h, None, None, draft.h, nemb, nhid, onorm, ids.ctypes.data, len(ids))
        self.has_mtp, self.draft_n = True, len(ids)
        log("A3B CPU: MTP head (%s), draft vocabulary %d tokens" % (what, len(ids)))
        return emb.bytes + hid.bytes + draft.bytes

    def _load_mtp_builtin(self, t, log):
        """Ornith-style: the file's last block, with nextn.eh_proj over [embedding | hidden] (split by columns at
        load: both halves are whole 256-value blocks of every row)"""
        from . import qwen4exp_quant as Q
        pre = "blk.%d." % self.nl
        nbytes = self._set_layer(t, pre, log)
        ty, ne, mm, off = t[pre + "nextn.eh_proj.weight"]
        C, R = ne[0], ne[1]
        rb = Q.nbytes(ty, C)
        rows = np.asarray(mm[off:off + rb * R]).reshape(R, rb)
        half = rb // 2
        if Q.nbytes(ty, C // 2) != half:
            raise ValueError("fncpu (FM_A3B): eh_proj halves are not whole blocks")
        emb = F.Tensor(ty, np.ascontiguousarray(rows[:, :half]).reshape(-1), R, C // 2, 1)
        hid = F.Tensor(ty, np.ascontiguousarray(rows[:, half:]).reshape(-1), R, C // 2, 1)
        self._keep.extend([emb, hid])
        return nbytes + self._finish_mtp(emb, hid, self._vec(pre + "nextn.enorm.weight"),
                                         self._vec(pre + "nextn.hnorm.weight"),
                                         self._vec(pre + "nextn.shared_head_norm.weight"), log, "built in")

    def _load_mtp_file(self, path, log):
        """Qwen3.6: qwen35moe-mtp.gguf (kindi/qwen35moe_mtp_import.py)"""
        from .gguf import GGUF
        g = GGUF(path)
        mm = np.memmap(path, np.uint8, mode="r")
        self._keep.append(mm)
        ht = {name: (ty, list(ne), mm, g.data_start + off) for name, ne, ty, off in g.tensors}
        layer = int(g.kv.get("qwen35moe-mtp.layer", self.nl))
        if layer != self.nl:
            raise ValueError("MTP head file is for layer %d, the model has %d layers" % (layer, self.nl))
        nbytes = self._set_layer(ht, "blk.%d." % self.nl, log)
        emb, hid = self._tensor("mtp.fc_emb.weight", ht), self._tensor("mtp.fc_hid.weight", ht)
        return nbytes + self._finish_mtp(emb, hid, self._vec("mtp.norm_emb.weight", ht),
                                         self._vec("mtp.norm_hid.weight", ht), self._vec("mtp.output_norm.weight", ht),
                                         log, os.path.basename(path))
