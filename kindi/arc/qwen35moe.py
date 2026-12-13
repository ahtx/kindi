"""Qwen3.6-35B-A3B and Ornith-1.5-35B-A3B (GGUF qwen35moe: Q4_K / Q6_K experts, Q8_0 or K-quant dense matrices) on an
Intel Arc card, every weight on the card.

The layers are the Qwen3.8-27B engine's (kindi/arc/qwen35.py: Gated DeltaNet, gated attention, the recorded Level
Zero command lists, MTP drafting with the file's nextn block); the FFN is the mixture of experts of kindi/arc/moe.cl:

  rms norm (int8 rows for the products, fp32 rows for the router) -> router logits [T][E + 1] (row E: the shared
  expert's gate) -> top NU of the softmax, renormalized -> per pair (token, slot): gate | up of its expert -> SwiGLU
  -> down of its expert; the shared expert on every token -> h += sum_s w_s y_s + sigmoid(g) y_shared.

The math is the fp32 reference's (kindi/qwen35moe_ref.py, kindi/qwen4exp_ref.py Model.moe). Decode and verify calls
(T = 1 .. TMAX) use the matrix-vector kernels; prompt chunks of more tokens use the bf16 products on the matrix units:
the dense matrices as in the 27B engine, the experts per tile of up to BTE pairs of one expert (the pairs sorted by
expert on the card, k_moe_tiles); KINDI_ARC_MOE_PF=gemv keeps the per-pair matrix-vector kernels there too.

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import mmap
import os
import time

import numpy as np

from kindi.arc import ze
from kindi.arc import fitctx
from kindi.arc import kquant as KQ
from kindi.arc import qwen35 as Q
from kindi.gguf import GGUF

MOE_CL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "moe.cl")
BTE = 32                     # pairs per expert tile of the prompt products (moe.cl)
# prompt chunks: the experts on the matrix units with the tile rows gathered first (gather, default: 2-D block reads),
# the matrix units with per-row A reads (dpas, the moe-w2 path), or the per-pair matrix-vector kernels (gemv).
# moe-w3b (12-02, A3B): gather + chunks of 1024 read 3.3-3.5K tok/s at 2K-4K, dpas + 256 about 1.0K; gates pass
MOE_PF = os.environ.get("KINDI_ARC_MOE_PF", "gather")
# prompt chunk of the MoE models (KINDI_ARC_TP, when set, wins): 1024 tokens give the experts ~32 pairs each
MOE_TP = 1024
# the prompt router: register-tiled k_gemv_f32r (default) or the token-parallel k_gemv_f32t (KINDI_ARC_ROUTER=t); the
# same logits either way
ROUTER_TILED = os.environ.get("KINDI_ARC_ROUTER", "r") != "t"
# moe.cl built with the large register file (KINDI_ARC_MOELRF=1; off by default until a window shows a gain)
MOE_OPT = "-ze-opt-large-register-file" if os.environ.get("KINDI_ARC_MOELRF", "0") == "1" else ""
Q8_0 = 8
BLOCK8 = 34


def planes8(raw, rows, K):
    """the Q8_0 planes of a [rows, K] tensor: QS [rows][K] int8, D [rows][K / 32] fp16"""
    b = np.frombuffer(raw, np.uint8).reshape(rows * K // 32, BLOCK8)
    return {"QS": np.ascontiguousarray(b[:, 2:]), "D": np.ascontiguousarray(b[:, :2])}


def dequant8(raw, rows, K):
    b = np.frombuffer(raw, np.uint8).reshape(rows * K // 32, BLOCK8)
    d = b[:, :2].copy().view(np.float16).astype(np.float32)
    return (d * b[:, 2:].view(np.int8).astype(np.float32)).reshape(rows, K)


def nbytes(ty, n):
    if ty == Q.F32:
        return 4 * n
    if ty == Q8_0:
        return n // 32 * BLOCK8
    return n // 256 * KQ.BLOCK[ty]


def mplanes(ty, raw, rows, K):
    return planes8(raw, rows, K) if ty == Q8_0 else KQ.planes(ty, raw, rows, K)


def wlist(ty, p):
    if ty == KQ.Q4_K:
        return [p["QS"], p["HD"]]
    if ty == KQ.Q6_K:
        return [p["QL"], p["QH"], p["SC"], p["D"]]
    return [p["QS"], p["D"]]


class Mat8(object):
    """Q8_0 matrices of the same width stacked by rows (the qwen35.Mat interface)"""

    def __init__(self, dev, ty, parts, K):
        self.ty, self.K = ty, K
        self.rows = sum(r for _, r in parts)
        pl = [planes8(raw, r, K) for raw, r in parts]
        self.p = {k: dev.to_dev(np.concatenate([q[k] for q in pl])) for k in pl[0]}
        self.nbytes = sum(b.nbytes for b in self.p.values())
        self.km = dev.build(MOE_CL, MOE_OPT)

    def _w(self):
        return [self.p["QS"], self.p["D"]]

    def append(self, cl, nc, xq, xs, y, ystride, acc=0, rpw=4):
        getattr(self.km, "gemv_q80_%d" % nc).append(cl, ((self.rows + rpw - 1) // rpw,), (16 * rpw,), self._w() + [
            self.rows, self.K, xq, xs, y, ystride, acc])

    def gemmb(self, cl, T, xb, y, ystride, acc=0, *_base_args):
        assert Q.GBT == 64, "gemmb_q80 is built with the default token tile"
        self.km.gemmb_q80.append(cl, ((T + Q.GBT - 1) // Q.GBT, (self.rows + 127) // 128), (128,), self._w() + [
            self.rows, self.K, xb, T, T, y, ystride, acc])


class ExpMat(object):
    """the routed experts of one layer and one matrix kind: gate | up (2 F rows per expert, K = H) or down (H rows
    per expert, K = F); planes stacked by expert"""

    def __init__(self, dev, ty, raws, rows, K, E, moe_options=MOE_OPT):
        self.ty, self.R, self.K, self.E = ty, rows * len(raws), K, E
        pl = [mplanes(ty, raw, rows * E, K) for raw in raws]
        out = {}
        for k in pl[0]:
            per = [q[k].reshape(E, rows, -1) for q in pl]
            out[k] = np.ascontiguousarray(np.concatenate(per, axis=1)).reshape(-1)
        self.p = {k: dev.to_dev(v) for k, v in out.items()}
        self.nbytes = sum(b.nbytes for b in self.p.values())
        self.km = dev.build(MOE_CL, moe_options)

    def append(self, cl, P, ids, xr, xq, xs, y, ystride, rpw=4):
        name = {KQ.Q4_K: "moe_q4k", KQ.Q6_K: "moe_q6k", Q8_0: "moe_q80"}[self.ty]
        getattr(self.km, name).append(cl, ((self.R + rpw - 1) // rpw, P), (16 * rpw,), wlist(self.ty, self.p) + [
            self.R, self.K, ids, xr, xq, xs, y, ystride])

    def gemmg(self, cl, maxtiles, tiles, plist, xg, y, ystride):
        """the pairs of the tiles on their gathered bf16 rows xg (k_moe_gather; row i = sorted pair i)"""
        name = {KQ.Q4_K: "moe_gemmg_q4k", KQ.Q6_K: "moe_gemmg_q6k", Q8_0: "moe_gemmg_q80"}[self.ty]
        getattr(self.km, name).append(cl, (maxtiles, (self.R + 127) // 128), (128,), wlist(self.ty, self.p) + [
            self.R, self.K, tiles, plist, xg, y, ystride])

    def gemmb(self, cl, maxtiles, tiles, plist, xr, xb, y, ystride):
        """the pairs of the tiles (k_moe_tiles) on bf16 rows xb (pair pr reads row pr / xr)"""
        name = {KQ.Q4_K: "moe_gemmb_q4k", KQ.Q6_K: "moe_gemmb_q6k", Q8_0: "moe_gemmb_q80"}[self.ty]
        getattr(self.km, name).append(cl, (maxtiles, (self.R + 127) // 128), (128,), wlist(self.ty, self.p) + [
            self.R, self.K, tiles, plist, xr, xb, y, ystride])


class Model(Q.Model):
    def __init__(self, path, ctx=65536, dev=None, mtp=True, log=print, mtp_file=None):
        t0 = time.time()
        self.dev = dev = dev or ze.Device()
        self.g = g = GGUF(path)
        kv = g.kv
        if kv.get("general.architecture") != "qwen35moe":
            raise ValueError("not a qwen35moe file")
        a = lambda k: kv["qwen35moe." + k]            # noqa: E731
        self.nextn = int(kv.get("qwen35moe.nextn_predict_layers", 0) or 0)
        self.L = a("block_count") - self.nextn
        self.H = a("embedding_length")
        self.E, self.NU = a("expert_count"), a("expert_used_count")
        self.FE, self.FS = a("expert_feed_forward_length"), a("expert_shared_feed_forward_length")
        self.F = max(self.FE, self.FS)                # (the base class's buffer sizes)
        self.interval = a("full_attention_interval")
        self.NH, self.NKV, self.HD = a("attention.head_count"), a("attention.head_count_kv"), a("attention.key_length")
        self.RD, self.base = a("rope.dimension_count"), a("rope.freq_base")
        self.eps = float(a("attention.layer_norm_rms_epsilon"))
        self.NK, self.DK, self.NV = a("ssm.group_count"), a("ssm.state_size"), a("ssm.time_step_rank")
        self.DV = a("ssm.inner_size") // self.NV
        self.C = 2 * self.NK * self.DK + self.NV * self.DV
        assert self.FE % 256 == 0 and self.FS % 256 == 0 and self.H % 256 == 0
        self.ctx = ctx
        if "KINDI_ARC_TP" not in os.environ:
            Q.TP = MOE_TP                 # (module-wide: one process runs one model)
        self.fh = open(path, "rb")
        self.mm = mmap.mmap(self.fh.fileno(), 0, access=mmap.ACCESS_READ)
        self.mms = [self.mm]
        self.t = {n: (ne, ty, g.data_start + off, 0) for n, ne, ty, off in g.tensors}
        # an MTP head in a separate file in the in-file layout (blk.L.*, blk.L.nextn.*: kindi/arc/mtpq8.py): the
        # given file, else KINDI_ARC_MTP_FILE, else qwen35moe-mtp-q8.gguf next to the model (files without their own)
        if mtp and not self.nextn:
            mtp_file = mtp_file or os.environ.get("KINDI_ARC_MTP_FILE") or os.path.join(
                os.path.dirname(os.path.abspath(path)), "qwen35moe-mtp-q8.gguf")
            if os.path.exists(mtp_file):
                g2 = GGUF(mtp_file)
                assert int(g2.kv.get("qwen35moe-mtp.layer", -1)) == self.L, "MTP file for another layer count"
                fh2 = open(mtp_file, "rb")
                self.mms.append(mmap.mmap(fh2.fileno(), 0, access=mmap.ACCESS_READ))
                self.t.update({n: (ne, ty, g2.data_start + off, 1) for n, ne, ty, off in g2.tensors})
                self.nextn = 1
                if log:
                    log("arc: MTP head from %s" % os.path.basename(mtp_file))
        self.k = dev.build(Q.CL, "-DMAXQ=%d" % (Q.TMAX * self.NH // self.NKV))
        self.kqm = dev.build(KQ.KQ_CL)
        self.ka = dev.build(Q.ATTN_CL, Q.attn_options(fax=self._fax()))
        self.kg = dev.build(Q.GDN_CL, "-ze-opt-large-register-file")
        self.km = dev.build(MOE_CL, MOE_OPT)

        self.V = self.t["output.weight"][0][1]
        ne, ty = self.t["token_embd.weight"][:2]
        assert ty == KQ.Q4_K, ty
        self.embd = {k: dev.to_dev(v) for k, v in KQ.planes(ty, self.raw("token_embd.weight"), ne[1], ne[0]).items()}
        self.out = self.mat(["output.weight"])
        self.out_norm = self.f32("output_norm.weight")
        self.layers = []
        for l in range(self.L):
            self.layers.append(self.layer(l))
            if log and (l + 1) % 10 == 0:
                log("arc: %d / %d layers, %.2f GB on the card, %.0f s" % (l + 1, self.L, dev.allocated / 1e9,
                                                                          time.time() - t0))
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
        ne, ty, off, f = self.t[name]
        return self.mms[f][off:off + nbytes(ty, int(np.prod(ne)))]

    def mat(self, names):
        groups, out, col = [], [], 0
        for n in names:
            ne, ty = self.t[n][:2]
            if groups and groups[-1][0] == ty:
                groups[-1][1].append((self.raw(n), ne[1]))
            else:
                groups.append((ty, [(self.raw(n), ne[1])], col))
            col += ne[1]
        K = self.t[names[0]][0][0]
        for ty, parts, c0 in groups:
            out.append(((Mat8 if ty == Q8_0 else Q.Mat)(self.dev, ty, parts, K), c0))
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
        # the router [E][H] and the shared expert's gate vector [H] as row E
        rw = np.frombuffer(self.raw(p + "ffn_gate_inp.weight"), np.float32).reshape(self.E, self.H)
        sg = np.frombuffer(self.raw(p + "ffn_gate_inp_shexp.weight"), np.float32).reshape(1, self.H)
        Lr["router"] = self.dev.to_dev(np.ascontiguousarray(np.concatenate([rw, sg])))
        ng, nu, nd = (self.t[p + n] for n in ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"))
        assert ng[1] == nu[1], (ng[1], nu[1])
        assert tuple(ng[0]) == (self.H, self.FE, self.E) and tuple(nd[0]) == (self.FE, self.H, self.E)
        Lr["egu"] = ExpMat(self.dev, ng[1], [self.raw(p + "ffn_gate_exps.weight"), self.raw(p + "ffn_up_exps.weight")],
                           self.FE, self.H, self.E)
        Lr["edn"] = ExpMat(self.dev, nd[1], [self.raw(p + "ffn_down_exps.weight")], self.H, self.FE, self.E)
        Lr["sgu"] = self.mat([p + "ffn_gate_shexp.weight", p + "ffn_up_shexp.weight"])
        Lr["sdn"] = self.mat([p + "ffn_down_shexp.weight"])
        return Lr

    def _buffers(self, *, swiglu_buffer=True):
        d = self.dev
        T = (max(getattr(self, "prompt_chunk", Q.TP), Q.TMAX) + 31) // 32 * 32
        self.TB = T
        f = lambda n: d.alloc(4 * n)                  # noqa: E731
        P = T * self.NU
        self.LS = self.E + 1
        self.lg = f(T * self.LS)
        self.eids, self.ewts = d.alloc(4 * P), f(P)
        self.xf = f(T * self.H)
        self.egu = f(P * 2 * self.FE)
        self.exq, self.exs = d.alloc(P * self.FE), f(P * self.FE // 256)
        self.exb = d.alloc(2 * P * self.FE) if swiglu_buffer else None
        self.xg = d.alloc(2 * P * max(self.H, self.FE))
        self.maxtiles = (P + BTE - 1) // BTE + self.E
        self.plist, self.tiles = d.alloc(4 * P), d.alloc(4 * (4 + 4 * self.maxtiles))
        self.ey = f(P * self.H)
        self.sgu = f(T * 2 * self.FS)
        self.sxq, self.sxs = d.alloc(T * self.FS), f(T * self.FS // 256)
        self.sy = f(T * self.H)
        super()._buffers()

    # ---------------------------------------------------------------- recording
    def _ffn(self, cl, Lr, T, h):
        """the mixture of experts on the residual rows h [T, H] (h += its output)"""
        k, km, H = self.k, self.km, self.H
        xb = self._xb(T)
        self._ffn_in(cl, Lr, T, h, xb)
        if T > Q.TMAX and ROUTER_TILED:   # (prompt chunks: 8 rows x 8 tokens per sub-group; the same bits)
            km.k_gemv_f32r.append(cl, ((self.LS + 31) // 32, (T + 7) // 8), (64,), [Lr["router"], self.LS, H, self.xf,
                                                                                 T, self.lg, self.LS])
        else:
            km.k_gemv_f32t.append(cl, ((self.LS + 3) // 4, (T + 7) // 8), (64,), [Lr["router"], self.LS, H, self.xf,
                                                                               T, self.lg, self.LS])
        km.k_topk.append(cl, (T,), (self.E,), [self.lg, self.LS, self.E, self.NU, self.eids, self.ewts])
        # the shared expert (bf16 products for a prompt chunk; its output in sy)
        for m, c0 in Lr["sgu"]:
            self._mm(cl, m, T, self.sgu.at(4 * c0), 2 * self.FS)
        # the routed experts: pair pr = t * NU + s reads the token's row t
        P = T * self.NU
        if xb is not None and MOE_PF == "gather":
            mt = (P + BTE - 1) // BTE + self.E
            km.k_moe_tiles.append(cl, (1,), (self.E,), [self.eids, P, self.E, self.plist, self.tiles])
            km.k_moe_gather.append(cl, (P,), (128,), [self.plist, P, self.NU, xb, H, self.xg])
            Lr["egu"].gemmg(cl, mt, self.tiles, self.plist, self.xg, self.egu, 2 * self.FE)
            k.k_swiglu_b.append(cl, ((P * self.FE // 16 + 255) // 256,), (256,), [self.egu, self.FE, P, self.exb])
            km.k_moe_gather.append(cl, (P,), (128,), [self.plist, P, 1, self.exb, self.FE, self.xg])
            Lr["edn"].gemmg(cl, mt, self.tiles, self.plist, self.xg, self.ey, H)
        elif xb is not None and MOE_PF == "dpas":
            mt = (P + BTE - 1) // BTE + self.E
            km.k_moe_tiles.append(cl, (1,), (self.E,), [self.eids, P, self.E, self.plist, self.tiles])
            Lr["egu"].gemmb(cl, mt, self.tiles, self.plist, self.NU, xb, self.egu, 2 * self.FE)
            k.k_swiglu_b.append(cl, ((P * self.FE // 16 + 255) // 256,), (256,), [self.egu, self.FE, P, self.exb])
            Lr["edn"].gemmb(cl, mt, self.tiles, self.plist, 1, self.exb, self.ey, H)
        else:
            Lr["egu"].append(cl, P, self.eids, self.NU, self.xq, self.xs, self.egu, 2 * self.FE)
            nb = P * self.FE // 256
            k.k_swiglu_q.append(cl, ((nb + 3) // 4,), (64,), [self.egu, self.FE, P, self.exq, self.exs])
            Lr["edn"].append(cl, P, self.eids, 1, self.exq, self.exs, self.ey, H)
        # the shared expert's SwiGLU and down product
        if xb is not None:
            k.k_swiglu_b.append(cl, ((T * self.FS // 16 + 255) // 256,), (256,), [self.sgu, self.FS, T, self.xb])
        else:
            nb = T * self.FS // 256
            k.k_swiglu_q.append(cl, ((nb + 3) // 4,), (64,), [self.sgu, self.FS, T, self.sxq, self.sxs])
        self._mm_s(cl, Lr["sdn"][0], T, self.sy, H)
        km.k_moe_comb.append(cl, ((T * H + 255) // 256,), (256,), [self.ey, self.ewts, self.NU, self.sy, self.lg,
                                                                   self.LS, self.E, H, T, h])

    def _ffn_in(self, cl, Lr, T, h, xb):
        """the FFN's input rows: the normed h as int8 rows (xq / xs), fp32 rows for the router (xf) and bf16 rows (xb,
        a prompt chunk). The Qwen4 engine (kindi/arc/qwen4.py) makes them in its hyper-connection mixer instead."""
        self.k.k_rmsq.append(cl, (T,), (self.H // 16,), [h, Lr["ffn_norm"], self.eps, self.H, self.xq, self.xs,
                                                         self.xf, self.H, xb])
        self._q(cl, T, self.H)

    def _mm_s(self, cl, m, T, y, ystride):
        """the shared expert's down product: its activations are sxq / sxs (decode) or xb (a prompt chunk)"""
        if T > Q.TMAX:
            m.gemmb(cl, T, self.xb, y, ystride)
        else:
            m.append(cl, T, self.sxq, self.sxs, y, ystride)


def open_model(path, **kw):
    return Model(path, **kw)
