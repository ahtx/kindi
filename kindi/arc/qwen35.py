"""Qwen3.8-27B (GGUF qwen35, Q4_K_M: Q4_K and Q6_K blocks) on an Intel Arc card, with MTP drafting.

Every weight lives on the card in the plane layout of kindi/arc/kq.cl; the products of a layer that read the same
input are fused into one matrix per weight type (Gated DeltaNet: qkv | z | beta | alpha; attention: q | k | v; FFN:
gate | up) and write one row block per token. A call runs T = 1 .. TMAX tokens at positions pos .. pos + T - 1
through the whole model as one recorded Level Zero command list (one per T); the position and the token ids are
written to a parameter block on the card before each replay. The outputs are the logits [T, vocab], their argmax per
token and the last layer's residual rows (the MTP head's input).

MTP (the file's nextn block, one attention layer): after every pass of the main model the head reads that pass's
accepted rows (the main model's residual row at position p and the token at p + 1) into its own K/V cache and
drafts k tokens, each from its own previous residual row; the drafts of a step are chained on the card in one
command list. The main model verifies [last token, drafts] in one pass; the Gated DeltaNet states of every token of
that pass are kept, and the states after the last accepted token are copied back. The output is exactly the main
model's greedy output.

The math is the fp32 reference's (kindi/qwen35dense.py RefModel, kindi/qwen4exp_ref.py mtp_logits); the activations
of every product are int8 per 256 values, as in the engine's CUDA kernels.

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import mmap
import os
import time

import numpy as np

from kindi.arc import ze
from kindi.arc import fitctx
from kindi.arc import kquant as KQ
from kindi.gguf import GGUF

CL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qwen35.cl")
ATTN_CL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "attn.cl")
SPL = int(os.environ.get("KINDI_ARC_SPL", "256"))   # decode attention: positions per split
# prompt chunks: the GDN conv with a work-item per (channel, token). On by default for the engines gated with it (window
# w13, 2026-12-03: the 27B and Ternary-Bonsai 2B / 4B / 2.5-27B, 0 hard misses); off for the others (the MoE engine)
# unless KINDI_ARC_CONVPF=1. KINDI_ARC_CONVPF=0 turns it off everywhere.
CONVPF_ENV = os.environ.get("KINDI_ARC_CONVPF")
CONVPF_GATED = ("kindi.arc.qwen35", "kindi.arc.bonsai")
CONVPF = CONVPF_ENV == "1"
FA = os.environ.get("KINDI_ARC_FA", "1") != "0"
GDN_CL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gdn.cl")
GDN_SCAN = os.environ.get("KINDI_ARC_GDN", "scan") == "scan"
F32 = 0
TMAX = 5                     # decode / verify calls: matrix-vector products for 1 .. TMAX columns
TP = int(os.environ.get("KINDI_ARC_TP", "256"))      # prompt chunks: DPAS products, prompt attention
GBT = int(os.environ.get("KINDI_ARC_BT", "64"))      # tokens per sub-group in the bf16 prompt products (64, 96, 128)
PFS = int(os.environ.get("KINDI_ARC_PFS", "0"))      # prompt attention: key splits across work-groups (0: one pass)
PF = os.environ.get("KINDI_ARC_PF", "")            # prompt products: "" bf16, "int8" all int8, "q6" int8 for Q6_K
PF_INT8 = PF == "int8"
# prompt products: gemmd (dequantize once per 256-token tile in local memory): "0" off, "1" every K-quant matrix,
# "q6" the Q6_K ones only (w14: Q6_K down 0.97 ms vs gemmb 1.18; Q4_K slower). KINDI_ARC_GDKS: K splits for the
# few-row matrices (rows <= 8192; default 1)
# Defaults for the engines gated with them (Model._pcfg; window w16, 2026-12-03: Qwen3.8-27B 301 / 302, Ternary-Bonsai
# 2B 160 / 160, 4B 159 / 160, 2.5-27B 123 / 123, 0 hard misses): GD q6, GDLRF 1, GDKS 4, BK 4. Other engines (the MoE
# engine): off unless the variable is set. The variables override both.
GDM_ENV, GDKS_ENV = os.environ.get("KINDI_ARC_GD"), os.environ.get("KINDI_ARC_GDKS")
GDLRF_ENV, BK_ENV = os.environ.get("KINDI_ARC_GDLRF"), os.environ.get("KINDI_ARC_BK")
GDM = GDM_ENV or "0"
GD = GDM == "1"
GDKS = int(GDKS_ENV or "1")
GDLRF = GDLRF_ENV == "1"
BK = int(BK_ENV or "1")     # gemmb split-K for the few-row matrices (rows <= 8192): gemmbk   # gemmd from the large-register-file build (w14: slower)
# split-K partials added inside the product launch by the last-arriving sub-group of each tile (kq.cl KS_FIX; bit-identical
# to the separate k_ksum launch; KINDI_ARC_KSFIX=1, default after its gate)
KSFIX = os.environ.get("KINDI_ARC_KSFIX", "0") == "1"
KSCNT = 8192                # tile counters (one per sub-group tile): T 256 x 5120 rows: gemmd 1,280, gemmbk 1,280
BFONLY = os.environ.get("KINDI_ARC_BFONLY", "0") == "1"  # prompt chunks: bf16 product inputs only (no int8 copies)
KQLRF = os.environ.get("KINDI_ARC_KQLRF", "1") == "1"   # prompt products with the large register file (w10c: +7-9 %, gate PASS)
PB = os.environ.get("KINDI_ARC_PB", "")              # bf16 prompt products: "" gemmb, "c" gemmc (integer-built B)
KT = os.environ.get("KINDI_ARC_KT", "0") == "1"      # DPAS attention reads a dims-major copy of the K cache
PA = os.environ.get("KINDI_ARC_PA", "")             # prompt attention: "" k_fa_pf, "2" k_fa_pf2, "3" k_fa_pf3
PA2 = PA == "2"
KB2 = int(os.environ.get("KINDI_ARC_KB2", "32"))
# extra attn.cl defines, "+"-separated (FA_NATIVE: the softmax exponentials by the hardware exp2). The engines gated
# with FA_NATIVE (window w13, 2026-12-03: the 27B and Ternary-Bonsai 2B / 4B / 2.5-27B, 0 hard misses; KTEST 0 failed)
# use it by default (Model._fax); other engines (the MoE engine) and attn_options() without fax use KINDI_ARC_FAX or
# none. KINDI_ARC_FAX= (empty) turns it off everywhere.
FAX_ENV = os.environ.get("KINDI_ARC_FAX")
FAX = FAX_ENV or ""     # k_fa_pf2: keys per block
KBK = int(os.environ.get("KINDI_ARC_KB", "128"))     # DPAS attention: keys per block (128: w7, 6 % faster than 64)
GI = int(os.environ.get("KINDI_ARC_GI", "32"))       # int8 prompt products: tokens per sub-group (0: old gemm_q4k)
CH = 128


def attn_options(kt=None, kb=None, kb2=None, fax=None):
    """the attn.cl build: large register file, the dims-major K reads (-DKT), the key blocks (-DKB, -DKB2), extra
    defines fax ("+"-separated, e.g. FA_NATIVE)"""
    kt, kb, kb2 = KT if kt is None else kt, KBK if kb is None else kb, KB2 if kb2 is None else kb2
    fax = FAX if fax is None else fax
    return "-ze-opt-large-register-file" + (" -DKT" if kt else "") + (" -DKB=%d" % kb if kb != 64 else "") + (
        " -DKB2=%d" % kb2 if kb2 != 32 else "") + "".join(" -D" + x for x in fax.split("+") if x) + (
        " -cl-fast-relaxed-math" if "FA_NATIVE" in fax.split("+") else "")


def gi_options(gi):
    """the kq.cl build of the int8 prompt products with gi tokens per sub-group"""
    return "-DGI=%d" % gi if gi == 32 else "-DGI=%d -ze-opt-large-register-file" % gi


class Mat(object):
    """one or more K-quant matrices of the same type and width, stacked by rows"""

    def __init__(self, dev, ty, parts, K):
        self.ty, self.K = ty, K
        self.rows = sum(r for _, r in parts)
        pl = [KQ.planes(ty, raw, r, K) for raw, r in parts]
        self.p = {k: dev.to_dev(np.concatenate([q[k] for q in pl])) for k in pl[0]}
        self.nbytes = sum(b.nbytes for b in self.p.values())
        self.kq = dev.build(KQ.KQ_CL)
        if GBT != 64:
            self.kqb = dev.build(KQ.KQ_CL, "-DBT=%d -ze-opt-large-register-file" % GBT)
        else:
            self.kqb = dev.build(KQ.KQ_CL, "-ze-opt-large-register-file") if KQLRF else self.kq
        self.kqi = (dev.build(KQ.KQ_CL, gi_options(GI)) if PF in ("int8", "q6") and GI else None)

    def _w(self):
        if self.ty == KQ.Q4_K:
            return [self.p["QS"], self.p["HD"]]
        return [self.p["QL"], self.p["QH"], self.p["SC"], self.p["D"]]

    def append(self, cl, nc, xq, xs, y, ystride, acc=0, rpw=4):
        k = getattr(self.kq, ("gemv_q4k_%d" if self.ty == KQ.Q4_K else "gemv_q6k_%d") % nc)
        k.append(cl, ((self.rows + rpw - 1) // rpw,), (16 * rpw,), self._w() + [self.rows, self.K, xq, xs, y, ystride,
                                                                               acc])

    def gemm(self, cl, T, xq, xs, sx, y, ystride, acc=0):
        if self.kqi is not None:
            k = self.kqi.gemmi_q4k if self.ty == KQ.Q4_K else self.kqi.gemmi_q6k
            w = self._w()
            k.append(cl, ((self.rows + 15) // 16, (T + 255) // 256), (16 * (256 // GI),), w[:2] + [
                self.rows, self.K, xq, T, xs, sx, T, y, ystride, acc] if self.ty == KQ.Q4_K else w + [
                self.rows, self.K, xq, T, xs, sx, T, y, ystride, acc])
            return
        k = self.kq.gemm_q4k if self.ty == KQ.Q4_K else self.kq.gemm_q6k
        k.append(cl, ((self.rows + 15) // 16, (T + 255) // 256), (128,), self._w() + [
            self.rows, self.K, xq, xs, sx, T, y, ystride, acc])

    def gemmc(self, cl, T, xb, st, y, ystride, acc=0):
        """gemmb with the weights' bf16 operand built by integer ops (st: the activation sums of k_sum16)"""
        k = self.kqb.gemmc_q4k if self.ty == KQ.Q4_K else self.kqb.gemmc_q6k
        k.append(cl, ((T + 63) // 64, (self.rows + 127) // 128), (128,), self._w() + [
            self.rows, self.K, xb, T, T, st, y, ystride, acc])

    def gemmb(self, cl, T, xb, y, ystride, acc=0, part=None, pc=None, cnt=None):
        """the prompt product on bf16 activations xb [T][K] (the matrix units)"""
        gdm, gdks, gdlrf, bk = pc if pc is not None else (GDM, GDKS, GDLRF, BK)
        if gdm == "1" or (gdm == "q6" and self.ty == KQ.Q6_K):
            kd = self.kqb if gdlrf else self.kq
            k = kd.gemmd_q4k if self.ty == KQ.Q4_K else kd.gemmd_q6k
            ks = gdks if self.rows <= 8192 and part is not None else 1
            g = ((T + 255) // 256, (self.rows + 31) // 32, ks)
            fx = cnt if ks > 1 and g[0] * g[1] * 8 <= KSCNT else None
            k.append(cl, g, (128,), self._w() + [self.rows, self.K, xb, T, T, y, ystride, acc,
                                                 part if ks > 1 else None, fx])
            if ks > 1 and fx is None:
                n = T * self.rows
                kd.k_ksum.append(cl, ((n + 255) // 256,), (256,), [part, ks, T, self.rows, y, ystride, acc])
            return
        if bk > 1 and self.rows <= 8192 and part is not None and GBT == 64:
            k = self.kqb.gemmbk_q4k if self.ty == KQ.Q4_K else self.kqb.gemmbk_q6k
            g = ((T + 63) // 64, (self.rows + 127) // 128, bk)
            fx = cnt if g[0] * g[1] * 8 <= KSCNT else None
            k.append(cl, g, (128,), self._w() + [self.rows, self.K, xb, T, T, y, ystride, acc, part, fx])
            if fx is not None:
                return
            n = T * self.rows
            self.kqb.k_ksum.append(cl, ((n + 255) // 256,), (256,), [part, bk, T, self.rows, y, ystride, acc])
            return
        k = self.kqb.gemmb_q4k if self.ty == KQ.Q4_K else self.kqb.gemmb_q6k
        k.append(cl, ((T + GBT - 1) // GBT, (self.rows + 127) // 128), (128,), self._w() + [
            self.rows, self.K, xb, T, T, y, ystride, acc])


class Model(object):
    def __init__(self, path, ctx=65536, dev=None, mtp=True, log=print):
        t0 = time.time()
        self.dev = dev = dev or ze.Device()
        self.g = g = GGUF(path)
        kv = g.kv
        if kv.get("general.architecture") != "qwen35":
            raise ValueError("not a qwen35 file")
        a = lambda k: kv["qwen35." + k]               # noqa: E731
        self.nextn = int(kv.get("qwen35.nextn_predict_layers", 0) or 0)
        self.L = a("block_count") - self.nextn
        self.H, self.F = a("embedding_length"), a("feed_forward_length")
        self.interval = a("full_attention_interval")
        self.NH, self.NKV, self.HD = a("attention.head_count"), a("attention.head_count_kv"), a("attention.key_length")
        self.RD, self.base = a("rope.dimension_count"), a("rope.freq_base")
        self.eps = float(a("attention.layer_norm_rms_epsilon"))
        self.NK, self.DK, self.NV = a("ssm.group_count"), a("ssm.state_size"), a("ssm.time_step_rank")
        self.DV = a("ssm.inner_size") // self.NV
        self.C = 2 * self.NK * self.DK + self.NV * self.DV
        self.ctx = ctx
        self.fh = open(path, "rb")
        self.mm = mmap.mmap(self.fh.fileno(), 0, access=mmap.ACCESS_READ)
        self.t = {n: (ne, ty, g.data_start + off) for n, ne, ty, off in g.tensors}
        self.k = dev.build(CL, "-DMAXQ=%d" % (TMAX * self.NH // self.NKV))
        self.kqm = dev.build(KQ.KQ_CL)
        self.ka = dev.build(ATTN_CL, attn_options(fax=self._fax()))
        self.kg = dev.build(GDN_CL, "-ze-opt-large-register-file")

        self.V = self.t["output.weight"][0][1]
        ne, ty, _ = self.t["token_embd.weight"]
        assert ty == KQ.Q4_K, ty
        self.embd = {k: dev.to_dev(v) for k, v in KQ.planes(ty, self.raw("token_embd.weight"), ne[1], ne[0]).items()}
        self.out = self.mat(["output.weight"])
        self.out_norm = self.f32("output_norm.weight")
        self.layers = [self.layer(l) for l in range(self.L)]
        self.mtp = None
        if mtp and self.nextn:
            p = "blk.%d." % self.L
            self.mtp = Lm = self.layer(self.L, attn=True)
            Lm["enorm"], Lm["hnorm"] = self.f32(p + "nextn.enorm.weight"), self.f32(p + "nextn.hnorm.weight")
            Lm["head_norm"] = self.f32(p + "nextn.shared_head_norm.weight")
            Lm["eh"] = self.mat([p + "nextn.eh_proj.weight"])
        self.ctx = fitctx.fit(self, self.ctx, log=log, name=os.path.basename(path))
        self._buffers()
        self.graphs = {}
        if log:
            log("arc: %s loaded: %.2f GB on the card in %.0f s (MTP %s)" % (
                os.path.basename(path), dev.allocated / 1e9, time.time() - t0, "on" if self.mtp else "off"))

    # ---------------------------------------------------------------- loading
    def raw(self, name):
        ne, ty, off = self.t[name]
        n = int(np.prod(ne))
        nbytes = n * 4 if ty == F32 else n // 256 * KQ.BLOCK[ty]
        return self.mm[off:off + nbytes]

    def f32(self, name):
        return self.dev.to_dev(np.frombuffer(self.raw(name), np.float32))

    def mat(self, names):
        """[(Mat, column offset in the output row)] for the matrices names (stacked by type, in order); one name:
        (Mat, 0)"""
        groups, out, col = [], [], 0
        for n in names:
            ne, ty, _ = self.t[n]
            if groups and groups[-1][0] == ty:
                groups[-1][1].append((self.raw(n), ne[1]))
            else:
                groups.append((ty, [(self.raw(n), ne[1])], col))
            col += ne[1]
        for ty, parts, c0 in groups:
            out.append((Mat(self.dev, ty, parts, self.t[names[0]][0][0]), c0))
        return out if len(names) > 1 else out[0]

    def layer(self, l, attn=None):
        p = "blk.%d." % l
        Lr = {"attn_norm": self.f32(p + "attn_norm.weight"), "ffn_norm": self.f32(p + "post_attention_norm.weight"),
              "attn": (l + 1) % self.interval == 0 if attn is None else attn}
        if Lr["attn"]:
            names = [p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"]
            Lr["qn"], Lr["kn"] = self.f32(p + "attn_q_norm.weight"), self.f32(p + "attn_k_norm.weight")
            Lr["o"] = self.mat([p + "attn_output.weight"])
        else:
            names = [p + "attn_qkv.weight", p + "attn_gate.weight", p + "ssm_beta.weight", p + "ssm_alpha.weight"]
            Lr["cw"] = self.f32(p + "ssm_conv1d.weight")
            Lr["ssm_a"], Lr["dtb"] = self.f32(p + "ssm_a"), self.f32(p + "ssm_dt.bias")
            Lr["nw"] = self.f32(p + "ssm_norm.weight")
            Lr["o"] = self.mat([p + "ssm_out.weight"])
        Lr["in"] = self.mat(names)
        Lr["ws"] = sum(m.rows for m, _ in Lr["in"])
        Lr["gu"] = self.mat([p + "ffn_gate.weight", p + "ffn_up.weight"])
        Lr["down"] = self.mat([p + "ffn_down.weight"])
        return Lr

    def _buffers(self):
        d, H = self.dev, self.H
        T = (max(getattr(self, "prompt_chunk", TP), TMAX) + 31) // 32 * 32
        f = lambda n: d.alloc(4 * n)                  # noqa: E731
        wide = max(self.F, 2 * H, self.NV * self.DV, self.NH * self.HD)
        self.prm, self.prm2 = d.alloc(4 * (T + 8)), d.alloc(4 * (T + 8))
        self.sx = f(T * wide // 32)
        self.xb = d.alloc(2 * T * wide)
        self.st = f(T * wide // 16 + 64)              # gemmc: the activation sums per 16 values, [K / 16][T]
        pc = self._pcfg()
        self.kpart = f(max(pc[1], pc[3], 1) * T * 8192) if max(pc[1], pc[3]) > 1 else None    # split-K partials [splits][T][rows]
        self.kcnt = None
        if self.kpart is not None and KSFIX:
            self.kcnt = d.alloc(4 * KSCNT)
            d.fill(self.kcnt, 0)
        self._st_fresh = False
        self.h, self.h2, self.e, self.hc = f(T * H), f(T * H), f(T * H), f(T * H)
        self.xq, self.xs = d.alloc(T * wide), f(T * wide // 256)
        allL = self.layers + ([self.mtp] if self.mtp else [])
        self.proj = f(T * max(Lr["ws"] for Lr in allL))
        self.gu = f(T * 2 * self.F)
        self.conv = f(T * self.C)
        self.qn, self.kn = f(T * self.NK * self.DK), f(T * self.NK * self.DK)
        self.bt, self.eg = f(T * self.NV), f(T * self.NV)
        self.oraw = f(T * self.NV * self.DV)
        self.o = f(T * max(self.NV * self.DV, self.NH * self.HD))
        self.qr = f(T * self.NH * self.HD)
        self.maxch = (self.ctx + CH - 1) // CH
        self.nsp = (self.ctx + SPL - 1) // SPL
        self.part = f(max(self.maxch * TMAX * self.NH, self.nsp * TMAX * self.NH) * (self.HD + 2))
        self.ppart = f(T * self.NH * PFS * (self.HD + 2)) if PFS else None      # prompt attention partials
        self.logits = f(TMAX * self.V)
        self.ids = d.alloc(4 * TMAX)
        self.drafts = d.alloc(4 * TMAX)
        nG = sum(1 for Lr in self.layers if not Lr["attn"])
        sb, cb = 4 * self.NV * self.DK * self.DV, 4 * 3 * self.C
        self.S = [d.alloc(sb) for _ in range(nG)]
        self.cs = [d.alloc(cb) for _ in range(nG)]
        self.Sh = [d.alloc(TMAX * sb) for _ in range(nG)] if self.mtp else None
        self.csh = [d.alloc(TMAX * cb) for _ in range(nG)] if self.mtp else None
        nA = sum(1 for Lr in allL if Lr["attn"])
        kvb = 2 * self.ctx * self.NKV * self.HD
        self.Kc = [d.alloc(kvb) for _ in range(nA)]
        self.Vc = [d.alloc(kvb) for _ in range(nA)]
        self.Kt = [d.alloc(kvb) for _ in range(nA)] if KT and FA else None
        for b in self.Kc + self.Vc + (self.Kt or []):  # finite values everywhere (masked positions are multiplied by 0)
            d.fill(b, 0)
        half = self.RD // 2
        inv = 1.0 / (self.base ** (np.arange(0, self.RD, 2, dtype=np.float64) / self.RD))
        ang = (np.arange(self.ctx, dtype=np.float64)[:, None] * inv[None, :]).astype(np.float32)
        rope = np.stack([np.cos(ang), np.sin(ang)], -1).astype(np.float32)
        assert rope.shape == (self.ctx, half, 2)
        self.rope = d.to_dev(rope)
        self.reset()

    def reset(self):
        for b in self.S + self.cs:
            self.dev.fill(b, 0)
        self.dev.sync()
        self.pos = 0
        self.tok = None
        self.dr = []

    def save_states(self, snap=None):
        """a copy of the Gated DeltaNet and conv states (snap: an earlier copy's buffers, reused)"""
        d = self.dev
        if snap is None:
            snap = [d.alloc(b.nbytes) for b in self.S + self.cs]
        for dst, src in zip(snap, self.S + self.cs):
            d.copy(dst, src, src.nbytes)
        d.sync()
        return snap

    def load_states(self, snap):
        d = self.dev
        for dst, src in zip(self.S + self.cs, snap):
            d.copy(dst, src, src.nbytes)
        d.sync()

    # ---------------------------------------------------------------- recording
    def _q(self, cl, T, n):
        """after a quantization of T rows of n values: the 32-value sums the int8 prompt products need (KINDI_ARC_PF
        = int8; the default prompt path is bf16 and needs none)"""
        if T > TMAX and PF in ("int8", "q6"):
            n32 = T * n // 32
            self.kqm.k_sx32.append(cl, ((n32 + 255) // 256,), (256,), [self.xq, n32, self.sx])

    def _xb(self, T):
        if T > TMAX and not PF_INT8:
            self._st_fresh = False                    # a producer writes xb next: its sums are stale
            return self.xb
        return None

    def _mm(self, cl, m, T, y, ystride, acc=0):
        if T > TMAX:
            if PF_INT8 or (PF == "q6" and m.ty == KQ.Q6_K):
                m.gemm(cl, T, self.xq, self.xs, self.sx, y, ystride, acc)
            elif PB == "c":
                if self._st_fresh != (T, m.K):
                    n = T * (m.K // 16)
                    self.kqm.k_sum16.append(cl, ((n + 255) // 256,), (256,), [self.xb, T, m.K, T, self.st])
                    self._st_fresh = (T, m.K)
                m.gemmc(cl, T, self.xb, self.st, y, ystride, acc)
            else:
                m.gemmb(cl, T, self.xb, y, ystride, acc, self.kpart, self._pcfg(), self.kcnt)
        else:
            m.append(cl, T, self.xq, self.xs, y, ystride, acc)

    def _layer(self, cl, Lr, T, h, prm, ai, gi, hist):
        """one decoder layer on the residual rows h [T, H]: attention (K/V cache ai) or Gated DeltaNet (state gi),
        then the FFN; positions from prm. Subclasses (the MoE engines) override _mixer / _ffn."""
        self._mixer(cl, Lr, T, h, prm, ai, gi, hist)
        self._ffn(cl, Lr, T, h)

    def _pcfg(self):
        """the prompt-product settings (GD, GDKS, GDLRF, BK) of this engine: w16's for the gated engines"""
        gated = type(self).__module__ in CONVPF_GATED
        return (GDM_ENV or ("q6" if gated else "0"), int(GDKS_ENV or (4 if gated else 1)),
                (GDLRF_ENV == "1") if GDLRF_ENV is not None else gated, int(BK_ENV or (4 if gated else 1)))

    def _fax(self):
        if FAX_ENV is not None:
            return FAX_ENV
        return "FA_PIPE=1+FA_NATIVE" if type(self).__module__ in CONVPF_GATED else ""

    def _convpf(self):
        if CONVPF_ENV is not None:
            return CONVPF_ENV == "1"
        return type(self).__module__ in CONVPF_GATED

    # ---------------------------------------------------------------- activation hooks (the ternary engine overrides)
    def _embed(self, cl, T, prm, out):
        self.k.k_embed_q4k.append(cl, (T,), (8 * (self.H // 256),), [self.embd["QS"], self.embd["HD"], self.H, prm, out])

    def _norm_in(self, cl, T, h, w, prompt=True):
        """the normed rows of h [T, H] as the next products' inputs (xq / xs, and xb for prompt products)"""
        H = self.H
        nq = prompt and BFONLY and T > TMAX and PF == ""       # the bf16 products read xb only
        self.k.k_rmsq.append(cl, (T,), (H // 16,), [h, w, self.eps, H, None if nq else self.xq, self.xs, None, H,
                                                    self._xb(T) if prompt else None])
        if prompt:
            self._q(cl, T, H)

    def _proj_in(self, cl, Lr, T, ws):
        for m, c0 in Lr["in"]:
            self._mm(cl, m, T, self.proj.at(4 * c0), ws)

    def _acts(self, cl, T, x, n):
        """the fp32 rows x [T, n] as the next product's input"""
        nb = T * n // 256
        if not (BFONLY and T > TMAX and PF == ""):
            self.k.k_quant.append(cl, ((nb + 3) // 4,), (64,), [x, nb, self.xq, self.xs])
        self._q(cl, T, n)
        if self._xb(T):
            self.kqm.k_tobf16.append(cl, ((T * n + 255) // 256,), (256,), [x, np.int64(T * n), self.xb])

    def _swiglu(self, cl, T):
        """an engine that forms the down projection's input itself returns True"""
        return False

    def _mixer(self, cl, Lr, T, h, prm, ai, gi, hist):
        """h += the attention or Gated DeltaNet block of layer Lr (its norm, projections and output product)"""
        k, H = self.k, self.H
        self._norm_in(cl, T, h, Lr["attn_norm"])
        ws = Lr["ws"]
        self._proj_in(cl, Lr, T, ws)
        if Lr["attn"]:
            koff = self.NH * 2 * self.HD
            voff = koff + self.NKV * self.HD
            nu = T * (self.NH + 2 * self.NKV)
            k.k_attn_prep.append(cl, ((nu + 3) // 4,), (64,), [
                self.proj, ws, koff, voff, self.NH, self.NKV, T, Lr["qn"], Lr["kn"], self.eps, self.RD,
                self.rope, prm, self.qr, self.Kc[ai], self.Vc[ai]])
            M = T * (self.NH // self.NKV)
            Kf = self.Kc[ai]
            if self.Kt is not None:                   # the new K rows into the dims-major copy
                self.ka.k_kt.append(cl, ((T * self.NKV * self.HD + 255) // 256,), (256,), [
                    self.Kc[ai], self.Kt[ai], self.NKV, T, self.ctx, prm])
                Kf = self.Kt[ai]
            if FA and T > TMAX and PFS:
                self.ka.k_fa_pfs.append(cl, ((M + 63) // 64, self.NKV, PFS), (128,), [
                    self.qr, Kf, self.Vc[ai], self.NH, self.NKV, T, self.ctx, prm, 1.0 / np.sqrt(self.HD),
                    self.ppart])
                self.ka.k_fa_pmerge.append(cl, (self.NKV * M,), (self.HD,), [
                    self.ppart, self.proj, ws, self.NH, self.NKV, T, PFS, self.o])
            elif FA and T > TMAX and PA == "3":
                self.ka.k_fa_pf3.append(cl, ((M + 15) // 16, self.NKV), (64,), [
                    self.qr, Kf, self.Vc[ai], self.NH, self.NKV, T, self.ctx, prm, 1.0 / np.sqrt(self.HD),
                    self.proj, ws, self.o])
            elif FA and T > TMAX and PA2:
                self.ka.k_fa_pf2.append(cl, ((M + 63) // 64, self.NKV), (128,), [
                    self.qr, Kf, self.Vc[ai], self.NH, self.NKV, T, self.ctx, prm, 1.0 / np.sqrt(self.HD),
                    self.proj, ws, self.o])
            elif FA and T > TMAX:
                self.ka.k_fa_pf.append(cl, ((M + 63) // 64, self.NKV), (128,), [
                    self.qr, Kf, self.Vc[ai], self.NH, self.NKV, T, self.ctx, prm, 1.0 / np.sqrt(self.HD),
                    self.proj, ws, self.o])
            elif FA:
                self.ka.k_fa_split.append(cl, ((M + 7) // 8, self.NKV, self.nsp), (16,), [
                    self.qr, Kf, self.Vc[ai], self.NH, self.NKV, T, self.ctx, prm, 1.0 / np.sqrt(self.HD),
                    SPL, self.part])
                self.ka.k_fa_merge.append(cl, (self.NKV * M,), (self.HD,), [
                    self.part, self.proj, ws, self.NH, self.NKV, T, self.nsp, prm, SPL, self.o])
            elif T > TMAX:
                k.k_attn_pf.append(cl, ((T + 15) // 16, self.NH), (256,), [
                    self.qr, self.Kc[ai], self.Vc[ai], self.proj, ws, self.NH, self.NKV, T, prm,
                    1.0 / np.sqrt(self.HD), self.o])
            else:
                k.k_attn.append(cl, (self.maxch, self.NKV), (256,), [
                    self.qr, self.Kc[ai], self.Vc[ai], self.NH, self.NKV, T, prm, 1.0 / np.sqrt(self.HD),
                    self.part, self.maxch])
                k.k_attn_merge.append(cl, (T * self.NH,), (self.HD,), [self.part, self.proj, ws, self.NH, T, prm,
                                                                       self.o])
            no = self.NH * self.HD
        else:
            C, NVDV = self.C, self.NV * self.DV
            parallel_conv = self._convpf() and T > TMAX and not hist
            fused_prep = getattr(self, "gdn_conv_prep", None) if parallel_conv and GDN_SCAN else None
            if parallel_conv:
                if fused_prep is not None:
                    units = T * (2 * self.NK + self.NV + 1)
                    fused_prep.append(cl, ((units + 3) // 4,), (64,), [
                        self.proj, ws, C, T, self.cs[gi], Lr["cw"], C + NVDV, C + NVDV + self.NV,
                        Lr["ssm_a"], Lr["dtb"], self.NK, self.NV, self.conv, self.qn, self.kn, self.bt, self.eg])
                else:
                    self.kg.k_conv_pf.append(cl, ((C + 255) // 256, T), (256, 1), [
                        self.proj, ws, C, T, self.cs[gi], Lr["cw"], self.conv])
                self.kg.k_conv_state.append(cl, ((C + 255) // 256,), (256,), [self.proj, ws, C, T, self.cs[gi]])
            else:
                k.k_gdn_conv.append(cl, ((C + 255) // 256,), (256,), [self.proj, ws, C, T, self.cs[gi], Lr["cw"],
                                                                      self.conv, self.csh[gi] if hist else None])
            if GDN_SCAN:
                if fused_prep is None:
                    nu = T * 2 * self.NK + T
                    self.kg.k_gdn_prep.append(cl, ((nu + 3) // 4,), (64,), [
                        self.conv, C, self.proj, ws, C + NVDV, C + NVDV + self.NV, Lr["ssm_a"], Lr["dtb"], self.NK,
                        self.NV, T, self.qn, self.kn, self.bt, self.eg])
                self.kg.k_gdn_scan.append(cl, (self.NV,), (self.DV,), [
                    self.conv, C, self.qn, self.kn, self.bt, self.eg, self.NK, self.NV, T, self.S[gi], self.oraw,
                    self.Sh[gi] if hist else None])
                self.kg.k_gdn_norm.append(cl, ((T * self.NV + 3) // 4,), (64,), [
                    self.oraw, self.proj, ws, C, Lr["nw"], self.eps, self.NV, T, self.o])
            else:
                k.k_gdn_step.append(cl, (self.NV,), (512,), [
                    self.conv, self.NK, self.NV, T, self.proj, ws, C, C + NVDV, C + NVDV + self.NV, self.S[gi],
                    Lr["ssm_a"], Lr["dtb"], Lr["nw"], self.eps, self.o, self.Sh[gi] if hist else None])
            no = NVDV
        self._acts(cl, T, self.o, no)
        self._mm(cl, Lr["o"][0], T, h, H, acc=1)

    def _ffn(self, cl, Lr, T, h):
        """h += the dense SwiGLU FFN of layer Lr (its norm included)"""
        k, H = self.k, self.H
        self._norm_in(cl, T, h, Lr["ffn_norm"])
        for m, c0 in Lr["gu"]:
            self._mm(cl, m, T, self.gu.at(4 * c0), 2 * self.F)
        if self._swiglu(cl, T):
            self._mm(cl, Lr["down"][0], T, h, H, acc=1)
            return
        nb = T * self.F // 256
        if self._xb(T):
            k.k_swiglu_b.append(cl, ((T * self.F // 16 + 255) // 256,), (256,), [self.gu, self.F, T, self.xb])
        if not self._xb(T) or PF == "q6":
            k.k_swiglu_q.append(cl, ((nb + 3) // 4,), (64,), [self.gu, self.F, T, self.xq, self.xs])
        self._q(cl, T, self.F)
        self._mm(cl, Lr["down"][0], T, h, H, acc=1)

    def record(self, T, hist=False, taps=None):
        """the main model on T tokens (prm), logits + argmax (ids); hist: keep every token's Gated DeltaNet state;
        taps (a buffer [L + 1][T][H]): the residual rows at the start of every layer and after the last one"""
        d, k, H = self.dev, self.k, self.H
        g = d.graph()
        cl = g.cl
        self._embed(cl, T, self.prm, self.h)
        gi = ai = 0
        for l, Lr in enumerate(self.layers):
            if taps is not None:
                d.copy(taps, self.h, 4 * T * H, dst_off=4 * l * T * H, cl=cl)
            self._layer(cl, Lr, T, self.h, self.prm, ai, gi, hist)
            ai, gi = (ai + 1, gi) if Lr["attn"] else (ai, gi + 1)
        if taps is not None:
            d.copy(taps, self.h, 4 * T * H, dst_off=4 * self.L * T * H, cl=cl)
        To, src = (T, self.h) if T <= TMAX else (1, self.h.at(4 * (T - 1) * H))     # a prompt chunk: its last row
        self._norm_in(cl, To, src, self.out_norm, prompt=False)
        m, _ = self.out
        m.append(cl, To, self.xq, self.xs, self.logits, self.V)
        k.k_argmax.append(cl, (To,), (1024,), [self.logits, self.V, self.ids])
        g.end()
        return g

    def taps(self, ids):
        """the residual rows [L + 1, T, H] of tokens ids from position 0 (a debugging aid)"""
        T = len(ids)
        buf = self.dev.alloc(4 * (self.L + 1) * T * self.H)
        self.reset()
        g = self.record(T, taps=buf)
        self.dev.upload(self.prm, np.asarray([0] + list(ids), np.int32))
        g.run()
        out = self.dev.download(buf).reshape(self.L + 1, T, self.H)
        self.dev.free(buf)
        self.reset()
        return out

    def _mtp_pass(self, cl, T, draft_out):
        """the head on hc [T, H] and the tokens in prm2 (positions prm2[0] ..): K/V of all T rows; with draft_out
        (a device address) the draft of the last row is written there and to prm2[1]"""
        k, H, Lm = self.k, self.H, self.mtp
        k.k_embed_q4k.append(cl, (T,), (8 * (H // 256),), [self.embd["QS"], self.embd["HD"], H, self.prm2, self.e])
        xb = self._xb(T)
        k.k_rmsq.append(cl, (T,), (H // 16,), [self.e, Lm["enorm"], self.eps, H, self.xq, self.xs, None, 2 * H, xb])
        k.k_rmsq.append(cl, (T,), (H // 16,), [self.hc, Lm["hnorm"], self.eps, H, self.xq.at(H), self.xs.at(4 * (H // 256)),
                                               None, 2 * H, xb.at(2 * H) if xb else None])
        self._q(cl, T, 2 * H)
        self._mm(cl, Lm["eh"][0], T, self.h2, H)
        self._layer(cl, Lm, T, self.h2, self.prm2, len(self.Kc) - 1, None, False)
        if draft_out is None:
            return
        last = self.h2.at(4 * (T - 1) * H)
        k.k_rmsq.append(cl, (1,), (H // 16,), [last, Lm["head_norm"], self.eps, H, self.xq, self.xs, None, H, None])
        m, _ = self.out
        m.append(cl, 1, self.xq, self.xs, self.logits, self.V)
        k.k_argmax.append(cl, (1,), (1024,), [self.logits, self.V, draft_out])
        self.dev.copy(self.prm2.at(4), draft_out, 4, cl=cl)
        self.dev.copy(self.hc, last, 4 * H, cl=cl)                    # the next draft reads this row

    def record_mtp(self, T, kd, src):
        """the head after a main pass: src 'dev' (the verify pass: positions prm[0] .., tokens = its argmax ids,
        rows = h) or 'host' (prm2 and the tokens written by the host; rows = h); then kd drafts -> drafts[]"""
        d, H = self.dev, self.H
        g = d.graph()
        cl = g.cl
        if src == "dev":
            d.copy(self.prm2, self.prm, 4, cl=cl)
            d.copy(self.prm2.at(4), self.ids, 4 * T, cl=cl)
        d.copy(self.hc, self.h, 4 * T * H, cl=cl)
        self._mtp_pass(cl, T, self.drafts.at(0) if kd else None)
        for j in range(1, kd):
            self.k.k_bump.append(cl, (1,), (1,), [self.prm2, T if j == 1 else 1])
            self._mtp_pass(cl, 1, self.drafts.at(4 * j))
        g.end()
        return g

    def record_roll(self, a):
        """the Gated DeltaNet states after token a of the verify pass"""
        d = self.dev
        g = d.graph()
        sb, cb = self.S[0].nbytes, self.cs[0].nbytes
        for i in range(len(self.S)):
            d.copy(self.S[i], self.Sh[i].at(a * sb), sb, cl=g.cl)
            d.copy(self.cs[i], self.csh[i].at(a * cb), cb, cl=g.cl)
        g.end()
        return g

    def graph(self, key, make):
        gr = self.graphs.get(key)
        if gr is None:
            gr = self.graphs[key] = make()
        return gr

    # ---------------------------------------------------------------- calls
    def forward(self, ids, logits=False, hist=False):
        """run tokens ids (at most TMAX) at the current position; returns their argmax ids (and the logits)"""
        T = len(ids)
        assert 1 <= T <= TP
        if self.pos + T > self.ctx:
            raise ValueError("context full")
        g = self.graph(("main", T, hist), lambda: self.record(T, hist))
        self.dev.upload(self.prm, np.asarray([self.pos] + list(ids), np.int32))
        g.run()
        self.pos += T
        To = T if T <= TMAX else 1
        top = self.dev.download(self.ids, np.int32, To)
        if logits:
            return top, self.dev.download(self.logits, np.float32, To * self.V).reshape(To, self.V)
        return top

    def prefill(self, ids, logits_last=False, kd=0):
        """the prompt; with the head (kd > 0) its rows go through the head too and kd drafts are made. Returns the
        argmax ids of the last chunk (and its logits)"""
        out = None
        n = len(ids)
        for i in range(0, n, TP):
            chunk = ids[i:i + TP]
            p0 = self.pos
            out = self.forward(chunk, logits=logits_last and i + TP >= n)
            if self.mtp and kd:
                top = out[0] if isinstance(out, tuple) else out
                nxt = list(ids[i + 1:i + 1 + len(chunk)])
                last = len(nxt) < len(chunk)
                if last:
                    nxt.append(int(top[-1]))
                self.dev.upload(self.prm2, np.asarray([p0] + nxt, np.int32))
                g = self.graph(("mtp", len(chunk), kd if last else 0, "host"),
                               lambda: self.record_mtp(len(chunk), kd if last else 0, "host"))
                g.run()
        if self.mtp and kd:
            top = out[0] if isinstance(out, tuple) else out
            self.tok = int(top[-1])
            self.dr = [int(x) for x in self.dev.download(self.drafts, np.int32, kd)]
        return out

    def spec_step(self, kd):
        """one drafted step: verify [tok, drafts], keep the accepted tokens, draft again. Returns the new tokens
        (1 .. kd + 1)"""
        T = kd + 1
        top = self.forward([self.tok] + self.dr[:kd], hist=True)
        a = 0
        while a < kd and self.dr[a] == int(top[a]):
            a += 1
        if a < kd:
            self.graph(("roll", a), lambda: self.record_roll(a)).run()
            self.pos -= T - (a + 1)
        new = [int(x) for x in top[:a + 1]]
        self.tok = new[-1]
        self.graph(("mtp", a + 1, kd, "dev"), lambda: self.record_mtp(a + 1, kd, "dev")).run()
        self.dr = [int(x) for x in self.dev.download(self.drafts, np.int32, kd)]
        return new
