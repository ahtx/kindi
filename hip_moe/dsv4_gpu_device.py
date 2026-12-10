"""DeepSeek-V4 K160 full device-side layer engine (step: remove host round trips).

Every per-layer operation except the routed-expert staging runs on the GPU:
mHC pre/post/head, rmsnorm+q8, per-head RMS, rope (fc_plain/fc_comp), window+sink
attention, the q_a/q_b/kv/o_a/o_b/shared-expert/head GEMMs and the router GEMM. Only
the 160 router logits (top-k on the CPU, hash layers) and the final logits cross the
bus. The routed experts come from the 28 GB xstore via pinned async staging.

The structure leaves the CPU free while the GPU runs the layer, which is where the
light-expert deferral (Strata fork: skip <20-26% weight experts, add their output one
layer later) plugs in.

Run: python hip_moe/dsv4_gpu_device.py --ids 100,200 --xs 28
"""
import argparse
import ctypes
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "hip_moe"))

import numpy as np
import torch

from kindi_hip import install
install()
import cupy as cp

from hip_moe.moe import Kernels
from test_deepseek4_cpu import XStore, build_cpu, pv
from dsv4_gpu_resident import ResidentEngine
from kindi import deepseek4_ref as R
from kindi import qwen4exp_quant as Q

torch.set_grad_enabled(False)

H = 4096
HC = 4
NH = 64
HD = 512
RD = 64
FD = 2048
NE = 160


def suffix_propose(history, k):
    """Longest available suffix (4, 3, 2 ids) seen earlier; copy its continuation.

    Newest occurrence first, per DRAFTER-SPEC's suffix mode. Rejected proposals
    never enter `history`; the target remains the only authority."""
    n = len(history)
    for L in (4, 3, 2):
        if n < L + 1:
            continue
        key = history[-L:]
        for j in range(n - L - 1, -1, -1):
            if history[j:j + L] == key:
                cont = history[j + L:j + L + k]
                if cont:
                    return list(cont)
    return []


class DevEngine(ResidentEngine):
    def __init__(self, path, xstore_gb=28.0, maxpos=4096, verbose=True):
        self._maxpos_hint = maxpos
        super().__init__(path, xstore_gb=xstore_gb, verbose=verbose)
        self.L = Kernels(source="dsv4_layer.cu")
        self.maxpos = maxpos
        D = lambda *s, t=cp.float32: cp.zeros(s, t)
        self.Dh = D(HC * H)
        self.Dh2 = D(HC * H)
        self.Dx = D(H)
        self.Dxn = D(H)
        self.Dy = D(H)
        self.Dpost = D(HC)
        self.Dcomb = D(HC * HC)
        self.Dq = D(8192, t=cp.int8)
        self.Ds = D(256)
        self.Da = D(256, t=cp.int32)
        self.Dqr = D(1024)
        self.Dqr2 = D(1024)
        self.Dq1024 = D(1024, t=cp.int8)
        self.Ds1024 = D(32)
        self.Da1024 = D(32, t=cp.int32)
        self.Dqvec = D(NH * HD)
        self.Dkv = D(HD)
        self.Do = D(NH * HD)
        self.Doa = D(8192)
        self.NCOMP = int(os.environ.get("KINDI_DSV4_NCOMP", "0"))
        ratios = self.c["ratios"]
        if self.NCOMP:
            self.cap = [self.NCOMP if r else 0 for r in ratios]
        else:
            self.cap = [(maxpos // r + 16) if r else 0 for r in ratios]
        self.row0 = []
        nrows = 0
        for l in range(self.c["n_layer"]):
            self.row0.append(nrows)
            nrows += 128 + self.cap[l]
        self.KVH = int(os.environ.get("KINDI_KV_F16", "0"))
        # KINDI_DSV4_KV_SRC=1: keep the pre-write source values for the layers in
        # KINDI_DSV4_KV_SRC_LAYERS, so a dump can compare stored vs source *within
        # one run*. Without it, a later layer's rows differ between the f32 and
        # f16 runs simply because its inputs already differ upstream, which hides
        # whether the write kernel itself is exact.
        self._kvsrc_on = os.environ.get("KINDI_DSV4_KV_SRC") == "1"
        self._kvsrc_layers = {int(v) for v in os.environ.get("KINDI_DSV4_KV_SRC_LAYERS", "2").split(",")
                              if v.strip()}
        self._kvsrc = {}
        self.RADIX_TOPK = int(os.environ.get("KINDI_TOPK_RADIX", "1"))
        self.IDX_W = int(os.environ.get("KINDI_IDX_WARP", "0"))
        self.Dcache = D(nrows * HD, t=cp.float16 if self.KVH else cp.float32)
        kv_mb = nrows * HD * (2 if self.KVH else 4) / 1e6
        print("KV cache: %.1f MB %s at maxpos %d (fp32 %.1f MB, rot4 ~%.1f MB), %d rows"
              % (kv_mb, "f16" if self.KVH else "fp32", maxpos, nrows * HD * 4 / 1e6,
                 nrows * HD * 4 / 9.14 / 1e6, nrows), flush=True)
        self._cs = {}
        self._ncomp = [0] * self.c["n_layer"]
        self.Dck = D(1024)
        self.Dcg = D(1024)
        self.Dcpool = D(HD)
        self.TOPK = int(os.environ.get("KINDI_IDX_TOPK", self.c.get("indexer_top_k", 0)))
        # k160_topk keeps k in a 512-entry shared array and bitonic-sorts it
        assert not self.TOPK or (self.TOPK <= 512 and not (self.TOPK & (self.TOPK - 1))), \
            "indexer top-k must be a power of two <= 512 (k160_topk)"
        self.Dlkv = D(256)
        self.Dlsc = D(256)
        self.Dlp = D(128)
        self.Dlq = D(8192)
        self.Dlw = D(64)
        self.Dlscore = D(self.cap and max(self.cap) or 4096)
        self.Dcidx = D(self.TOPK or 1, t=cp.int32)
        self._lid = {}
        nt = self.c["topk"]
        self.Dhe = D(nt * FD)
        self.Dq_he = D(nt * FD, t=cp.int8)
        self.Ds_he = D(nt * FD // 32)
        self.Da_he = D(nt * FD // 32, t=cp.int32)
        self.Dparts = D(nt * H)
        self.Dsg = D(FD)
        self.Dsu = D(FD)
        self.Dsh = D(H)
        self.Drouter = D(NE)
        self._dbg = None
        self.Dlogits = D(self.c["vocab"])
        self.Dpwt = D(nt)
        pslot = np.arange(nt, dtype=np.int32)
        self.Dpslot = cp.asarray(pslot)
        self.Dptok = cp.zeros(nt, cp.int32)
        self._attrs_d = {}
        # fc cos/sin tables
        n = min(maxpos, self.m.fc_plain.shape[0])
        self.fc_len = n
        fp = torch.view_as_real(self.m.fc_plain[:n]).reshape(n, -1).numpy().astype(np.float32)
        fcen = self.m.fc_comp if getattr(self.m, "fc_comp", None) is not None else self.m.fc_plain
        fcc = torch.view_as_real(fcen[:n]).reshape(n, -1).numpy().astype(np.float32)
        self.Dfc_plain = cp.asarray(fp)
        self.Dfc_comp = cp.asarray(fcc)

    def _raw(self, name):
        ne, ty, off = self.W.t[name]
        n = int(np.prod(ne))
        nb = n * 4 if ty == 26 else Q.nbytes(ty, ne[0]) * (n // int(ne[0]))
        raw = self.W._mm[self.W.g.data_start + off: self.W.g.data_start + off + nb]
        return cp.asarray(np.frombuffer(raw, np.uint8))

    def attrs_d(self, l):
        if l in self._attrs_d:
            return self._attrs_d[l]
        a = self._attrs(l)
        p = "blk.%d." % l
        d = dict(
            norm=cp.asarray(a["norm"].numpy()), ffn_norm=cp.asarray(a["ffn_norm"].numpy()),
            q_norm=cp.asarray(a["q_norm"].numpy()), kv_norm=cp.asarray(a["kv_norm"].numpy()),
            sink=cp.asarray(a["sink"].numpy()),
            hc_attn_fn=self._raw(p + "hc_attn_fn.weight"), hc_ffn_fn=self._raw(p + "hc_ffn_fn.weight"),
            hc_attn_scale=cp.asarray(a["hc_attn_scale"].numpy()),
            hc_attn_base=cp.asarray(a["hc_attn_base"].numpy()),
            hc_ffn_scale=cp.asarray(a["hc_ffn_scale"].numpy()),
            hc_ffn_base=cp.asarray(a["hc_ffn_base"].numpy()),
            fc=self.Dfc_comp if a["ratio"] else self.Dfc_plain,
            ratio=a["ratio"], gate_bias=a["gate_bias"], tid2eid=a["tid2eid"])
        if a["ratio"]:
            r = a["ratio"]
            ov = 1 if r == 4 else 0
            d["cw"], d["cn"], d["cov"] = (1 + ov) * HD, (1 + ov) * r, ov
            d["ckv"] = self._raw(p + "attn_compressor_kv.weight")
            d["cgate"] = self._raw(p + "attn_compressor_gate.weight")
            d["ape"] = cp.asarray(a["c_ape"].numpy())
            d["cnorm"] = cp.asarray(a["c_norm"].numpy())
            if r == 4 and self.TOPK:
                d["lid_wkv"] = self._raw(p + "indexer_compressor_kv.weight")
                d["lid_wgate"] = self._raw(p + "indexer_compressor_gate.weight")
                d["lid_ape"] = cp.asarray(a["lid_ape"].numpy())
                d["lid_norm"] = cp.asarray(a["lid_norm"].numpy())
                d["idx_q_b"] = self._raw(p + "indexer.attn_q_b.weight")
                d["idx_proj"] = self._raw(p + "indexer.proj.weight")
        self._attrs_d[l] = d
        return d

    @staticmethod
    def _a(*args):
        return tuple(np.int32(x) if isinstance(x, (int, np.integer)) else
                     np.float32(x) if isinstance(x, (float, np.floating)) else x for x in args)

    def forward(self, tok, want_h=False):
        c = self.c
        eps, hc_eps, sink = c["rms_eps"], c["hc_eps"], c["sinkhorn"]
        K, L = self.K, self.L
        A = self._a
        e = self.W.embed(int(tok)).numpy().astype(np.float32)
        self.Dh[...] = cp.asarray(np.tile(e, HC))
        pos = self.pos
        if pos == 0:
            self._ncomp = [0] * c["n_layer"]
            self._lid = {}
        Dh, Dh2 = self.Dh, self.Dh2
        self._lay = [] if os.environ.get("KINDI_DEVDBG_LAYERS") else None
        DBGL = int(os.environ.get("KINDI_DEVDBG_LAYER", "0"))
        dbg = os.environ.get("KINDI_DEVDBG") and self._dbg is None
        if dbg and os.environ.get("KINDI_DEVDBG_POS"):
            dbg = (self.pos == int(os.environ["KINDI_DEVDBG_POS"]))
        if dbg:
            self._dbg = {}
        for l in range(c["n_layer"]):
            a = self.attrs_d(l)
            p = "blk.%d." % l
            L.fn("k160_hc_pre")((1,), (256,), A(Dh, a["hc_attn_fn"], a["hc_attn_scale"], a["hc_attn_base"],
                                                self.Dx, self.Dpost, self.Dcomb, H, HC, sink, eps, hc_eps))
            L.fn("k160_rmsq8")((1,), (256,), A(self.Dx, a["norm"], self.Dxn, self.Dq, self.Ds, self.Da,
                                               H, eps, 1))
            wq_a, ne, ty = self.dev(p + "attn_q_a.weight")
            K.gemmT8B(wq_a, 1024, 4096, self.Dq, self.Ds, self.Dqr, 1, 1024)
            L.fn("k160_rmsq8")((1,), (256,), A(self.Dqr, a["q_norm"], self.Dqr2, self.Dq1024,
                                               self.Ds1024, self.Da1024, 1024, eps, 1))
            wq_b, ne, ty = self.dev(p + "attn_q_b.weight")
            K.gemmT8B(wq_b, NH * HD, 1024, self.Dq1024, self.Ds1024, self.Dqvec, 1, NH * HD)
            L.fn("k160_head_rms")((NH,), (256,), A(self.Dqvec, NH, HD, eps))
            L.fn("k160_rope")((NH,), (32,), A(self.Dqvec, NH, HD, RD, a["fc"], pos, 0))
            if dbg and l == DBGL:
                self._dbg["h"] = cp.asnumpy(Dh).copy()
                self._dbg["x"] = cp.asnumpy(self.Dx).copy()
                self._dbg["xn"] = cp.asnumpy(self.Dxn).copy()
                self._dbg["post"] = cp.asnumpy(self.Dpost).copy()
                self._dbg["comb"] = cp.asnumpy(self.Dcomb).copy()
                self._dbg["q"] = cp.asnumpy(self.Dqvec).copy()
            wkv, ne, ty = self.dev(p + "attn_kv.weight")
            K.gemmT8B(wkv, HD, 4096, self.Dq, self.Ds, self.Dkv, 1, HD)
            L.fn("k160_rmsq8")((1,), (256,), A(self.Dkv, a["kv_norm"], self.Dkv, self.Dkv, self.Ds,
                                               self.Da, HD, eps, 0))
            L.fn("k160_rope")((1,), (32,), A(self.Dkv, 1, HD, RD, a["fc"], pos, 0))
            if dbg and l == DBGL:
                self._dbg["kv"] = cp.asnumpy(self.Dkv).copy()
            _ks = None
            if self._kvsrc_on and l in self._kvsrc_layers:
                _ks = self._kvsrc.setdefault(l, {"attn": [], "comp": []})
                _ks["attn"].append(cp.asnumpy(self.Dkv).copy())
            Dc = self.Dcache[self.row0[l] * HD:]
            L.fn("k160_cache_write")(((HD + 255) // 256,), (256,), A(Dc, self.Dkv, 128, pos, HD, self.KVH))
            if a["ratio"]:
                r, w, n, ov = a["ratio"], a["cw"], a["cn"], a["cov"]
                st = self._cs.get(l)
                if st is None:
                    st = self._cs[l] = dict(kv=cp.zeros(n * w, cp.float32),
                                           score=cp.full(n * w, -np.inf, np.float32))
                phase = pos % r
                slot = (r + phase) if ov else phase
                K.gemmF16B(a["ckv"], w, H, self.Dxn, self.Dck, 1, w)
                K.gemmF16B(a["cgate"], w, H, self.Dxn, self.Dcg, 1, w)
                L.fn("k160_comp_write")(((w + 255) // 256,), (256,), A(
                    st["kv"], st["score"], self.Dck, self.Dcg, a["ape"][phase], slot, w))
                if (pos + 1) % r == 0:
                    L.fn("k160_comp_pool")(((HD + 255) // 256,), (256,), A(
                        st["kv"], st["score"], self.Dcpool, HD, w, n, ov))
                    if dbg and l == DBGL:
                        self._dbg["pooled_raw"] = cp.asnumpy(self.Dcpool).copy()
                    if ov:
                        L.fn("k160_comp_shift")(((r * w + 255) // 256,), (256,), A(
                            st["kv"], st["score"], r * w))
                    L.fn("k160_rmsq8")((1,), (256,), A(self.Dcpool, a["cnorm"], self.Dcpool,
                                                       self.Dq, self.Ds, self.Da, HD, eps, 0))
                    L.fn("k160_rope")((1,), (32,), A(self.Dcpool, 1, HD, RD, a["fc"],
                                                     pos + 1 - r, 0))
                    if _ks is not None:
                        _ks["comp"].append(cp.asnumpy(self.Dcpool).copy())
                    if dbg and l == DBGL:
                        self._dbg["pooled_rope"] = cp.asnumpy(self.Dcpool).copy()
                        self._dbg["ncomp"] = np.array([self._ncomp[l]])
                    L.fn("k160_row_write")(((HD + 255) // 256,), (256,), A(
                        Dc, self.Dcpool, 128 + self._ncomp[l], HD, self.KVH))
                    self._ncomp[l] += 1
                    assert self._ncomp[l] <= self.cap[l], "compressed cache full at layer %d" % l
            nsel = -1
            if self.TOPK and a["ratio"] == 4:
                # the indexer: its own ratio-4 compressor, then top-k selection over
                # the compressed rows (verify() has the same block)
                ld = self._lid.get(l)
                if ld is None:
                    ld = self._lid[l] = dict(kv=cp.zeros(8 * 256, cp.float32),
                                             score=cp.full(8 * 256, -np.inf, np.float32),
                                             keys=cp.zeros(self.cap[l] * 128, cp.float32), n=0)
                K.gemmF16B(a["lid_wkv"], 256, H, self.Dxn, self.Dlkv, 1, 256)
                K.gemmF16B(a["lid_wgate"], 256, H, self.Dxn, self.Dlsc, 1, 256)
                lslot = 4 + (pos % 4)
                L.fn("k160_comp_write")((1,), (256,), A(ld["kv"], ld["score"], self.Dlkv,
                                                       self.Dlsc, a["lid_ape"][pos % 4], lslot, 256))
                if (pos + 1) % 4 == 0:
                    L.fn("k160_comp_pool")((1,), (128,), A(ld["kv"], ld["score"], self.Dlp,
                                                          128, 256, 8, 1))
                    L.fn("k160_comp_shift")((4,), (256,), A(ld["kv"], ld["score"], 1024))
                    L.fn("k160_rmsq8")((1,), (256,), A(self.Dlp, a["lid_norm"], self.Dlp,
                                                       self.Dq, self.Ds, self.Da, 128, eps, 0))
                    L.fn("k160_rope")((1,), (32,), A(self.Dlp, 1, 128, 64, a["fc"], pos - 3, 0))
                    L.fn("k160_row_write")((1,), (256,), A(ld["keys"], self.Dlp, ld["n"], 128, 0))
                    ld["n"] += 1
                nk = ld["n"]
                if nk > self.TOPK:
                    K.gemmT8B(a["idx_q_b"], 8192, 1024, self.Dq1024,
                              self.Ds1024, self.Dlq, 1, 8192)
                    L.fn("k160_rope")((64,), (32,), A(self.Dlq, 64, 128, 64, a["fc"], pos, 0))
                    K.gemmF16B(a["idx_proj"], 64, H, self.Dxn, self.Dlw, 1, 64)
                    L.fn("k160_idx_score_w" if self.IDX_W else "k160_idx_score")((nk,), (128,), A(
                        self.Dlq, ld["keys"], self.Dlw, self.Dlscore, 64, nk, 128,
                        1.0 / (128.0 * 64) ** 0.5))
                    if os.environ.get("KINDI_IDX_HOST"):
                        sc = cp.asnumpy(self.Dlscore[:nk])
                        sel = np.sort(np.argpartition(-sc, self.TOPK - 1)[:self.TOPK])
                        self.Dcidx[:self.TOPK] = cp.asarray(sel.astype(np.int32))
                    else:
                        L.fn("k160_topk_radix" if self.RADIX_TOPK else "k160_topk")(
                            (1,), (256,), A(self.Dlscore, nk, self.TOPK, self.Dcidx))
                    nsel = self.TOPK
                    self.idx_calls = getattr(self, "idx_calls", 0) + 1
            if nsel >= 0:
                L.fn("k160_attn_idx")((NH,), (128,), A(self.Dqvec, Dc, a["sink"], self.Do,
                                                       NH, HD, 128, pos, HD ** -0.5, self.Dcidx,
                                                       nsel, self.KVH))
            else:
                L.fn("k160_attn")((NH,), (128,), A(self.Dqvec, Dc, a["sink"], self.Do,
                                                   NH, HD, 128, pos, HD ** -0.5, self._ncomp[l], self.KVH))
            if dbg and l == DBGL:
                self._dbg["o_pre"] = cp.asnumpy(self.Do).copy()
                self._dbg["sink"] = cp.asnumpy(a["sink"]).copy()
                self._dbg["hd"] = np.array([HD])
                self._dbg["win"] = np.array([128])
                self._dbg["pos"] = np.array([pos])
                # the value the attention call above actually used (the earlier
                # dump inside the compressor block is one behind, pre-increment)
                self._dbg["ncomp"] = np.array([self._ncomp[l]])
            L.fn("k160_rope")((NH,), (32,), A(self.Do, NH, HD, RD, a["fc"], pos, 1))
            if dbg and l == DBGL:
                self._dbg["o"] = cp.asnumpy(self.Do).copy()
            wo_a, ne, ty = self.dev(p + "attn_output_a.weight")
            rb = Q.nbytes(ty, 4096)
            for gi in range(8):
                K.q8_into(self.Do[gi * 4096:], 4096, self.Dq, self.Ds, self.Da)
                K.gemmT8B(wo_a[gi * 1024 * rb:], 1024, 4096, self.Dq, self.Ds,
                          self.Doa[gi * 1024:], 1, 1024)
            K.q8_into(self.Doa, 8192, self.Dq, self.Ds, self.Da)
            wo_b, ne, ty = self.dev(p + "attn_output_b.weight")
            K.gemmT8B(wo_b, 4096, 8192, self.Dq, self.Ds, self.Dy, 1, 4096)
            if dbg and l == DBGL:
                self._dbg["yattn"] = cp.asnumpy(self.Dy).copy()
            L.fn("k160_hc_post")(((HC * H + 255) // 256,), (256,), A(self.Dy, Dh, self.Dpost, self.Dcomb,
                                                                      Dh2, H, HC))
            Dh, Dh2 = Dh2, Dh
            if dbg and l == DBGL:
                self._dbg["h_attn"] = cp.asnumpy(Dh).copy()
            L.fn("k160_hc_pre")((1,), (256,), A(Dh, a["hc_ffn_fn"], a["hc_ffn_scale"], a["hc_ffn_base"],
                                                self.Dx, self.Dpost, self.Dcomb, H, HC, sink, eps, hc_eps))
            L.fn("k160_rmsq8")((1,), (256,), A(self.Dx, a["ffn_norm"], self.Dxn, self.Dq, self.Ds,
                                               self.Da, H, eps, 1))
            wgi, ne, ty = self.dev(p + "ffn_gate_inp.weight")
            K.gemmF16B(wgi, NE, H, self.Dxn, self.Drouter, 1, NE)
            lg = cp.asnumpy(self.Drouter)
            if a["tid2eid"] is None:
                # same numpy routing as verify(): R.route differs by 1 ulp on the
                # normalised weights, which the int8 quantiser then amplifies
                wn, ixn = self._route_np(lg[None, :], a["gate_bias"].numpy(),
                                        c["topk"], c["route_scale"])
                w, idx = torch.from_numpy(wn), torch.from_numpy(ixn)
            else:
                w, idx = R.route(torch.from_numpy(lg).unsqueeze(0), a["gate_bias"], a["tid2eid"],
                                 torch.tensor([int(tok)]), c["topk"], c["route_scale"])
            ids = [int(e) for e in idx[0]]
            # canonical reduction order: ascending expert id (EXPERT_CACHE INV-7)
            order = sorted(range(len(ids)), key=lambda k: ids[k])
            ids = [ids[k] for k in order]
            wg, wu, wd, tyg, tyd, miss = self._upload_experts(l, ids)
            self.Dpwt[...] = cp.asarray(w[0][order].numpy().astype(np.float32))
            nt = c["topk"]
            K.gate_upT(tyg, wg, wu, FD, H, self.Dq, self.Ds, self.Da, self.Dpslot, self.Dptok, nt,
                       self.Dhe, limit=c["swiglu"])
            K.q8_into(self.Dhe, nt * FD, self.Dq_he, self.Ds_he, self.Da_he)
            K.downT(tyd, wd, H, FD, self.Dq_he, self.Ds_he, self.Da_he, self.Dpslot, nt, self.Dparts)
            K.combineT(self.Dparts, self.Dpwt, self.Dptok, nt, H, 1, self.Dy)
            wsg, ne, ty = self.dev(p + "ffn_gate_shexp.weight")
            wsu, ne, ty = self.dev(p + "ffn_up_shexp.weight")
            K.gemmT8B(wsg, FD, H, self.Dq, self.Ds, self.Dsg, 1, FD)
            K.gemmT8B(wsu, FD, H, self.Dq, self.Ds, self.Dsu, 1, FD)
            K.silu_mul_clamp(self.Dsg, self.Dsu, self.Dsg, FD, c["swiglu"])
            K.q8_into(self.Dsg, FD, self.Dq, self.Ds, self.Da)
            wsd, ne, ty = self.dev(p + "ffn_down_shexp.weight")
            K.gemmT8B(wsd, H, FD, self.Dq, self.Ds, self.Dsh, 1, H)
            if dbg and l == DBGL:
                self._dbg["yffn_moe"] = cp.asnumpy(self.Dy).copy()
                self._dbg["sh"] = cp.asnumpy(self.Dsh).copy()
                self._dbg["xffn"] = cp.asnumpy(self.Dxn).copy()
                self._dbg["ids"] = np.array(ids)
                self._dbg["w"] = cp.asnumpy(self.Dpwt).copy()
            L.fn("k160_add")(((H + 255) // 256,), (256,), A(self.Dy, self.Dsh, H))
            L.fn("k160_hc_post")(((HC * H + 255) // 256,), (256,), A(self.Dy, Dh, self.Dpost,
                                                                     self.Dcomb, Dh2, H, HC))
            Dh, Dh2 = Dh2, Dh
            if self._lay is not None:
                self._lay.append(cp.asnumpy(Dh).copy())
            if dbg and l == DBGL:
                self._dbg["h_ffn"] = cp.asnumpy(Dh).copy()
                break
        if self._lay is not None:
            np.savez(os.path.join(os.environ.get("TEMP", "."), "opencode", "devlayers.npz"),
                     hs=np.stack(self._lay))
        if self._dbg is not None:
            np.savez(os.path.join(os.environ.get("TEMP", "."), "opencode", "devdbg.npz"), **self._dbg)
        hfn = self._raw("output_hc_fn.weight")
        hfs = self._vec_dev("output_hc_scale.weight")
        hfb = self._vec_dev("output_hc_base.weight")
        dfin = os.environ.get("KINDI_DEVDBG_FINAL")
        if dfin:
            np.savez(os.path.join(os.environ.get("TEMP", "."), "opencode", "devfinal_h.npz"),
                     h=cp.asnumpy(Dh).copy())
        L.fn("k160_hc_head")((1,), (256,), A(Dh, hfn, hfs, hfb, self.Dx, H, HC, eps, hc_eps))
        if dfin:
            hc = cp.asnumpy(self.Dx).copy()
        onorm = self._vec_dev("output_norm.weight")
        L.fn("k160_rmsq8")((1,), (256,), A(self.Dx, onorm, self.Dxn, self.Dq, self.Ds, self.Da,
                                           H, eps, 1))
        if dfin:
            np.savez(os.path.join(os.environ.get("TEMP", "."), "opencode", "devfinal.npz"),
                     hc=hc, normed=cp.asnumpy(self.Dxn).copy())
        wo, ne, ty = self.dev("output.weight")
        K.gemmT8B(wo, c["vocab"], H, self.Dq, self.Ds, self.Dlogits, 1, c["vocab"])
        lgs = torch.from_numpy(cp.asnumpy(self.Dlogits))
        if want_h:
            # the MTP consumes the target's HC state before the output HC head
            return lgs, cp.asnumpy(self.Dh).copy()
        return lgs

    def kv_rows(self, layer):
        """The cache rows this layer holds now: the 128 attention rows (row p is
        position p) followed by the `_ncomp[layer]` compressed rows. One flat
        buffer holds every layer, so a layer starts at `row0[layer] * HD`."""
        a = self.row0[layer]
        n = 128 + self._ncomp[layer]
        return cp.asnumpy(self.Dcache[a * HD:(a + n) * HD]).reshape(n, HD)

    def kv_dump(self, path, layer=0):
        """Save one layer's KV rows to .npy (KINDI_KV_F16=0 -> float32, =1 ->
        float16) so the two write paths can be compared bit for bit. With
        KINDI_DSV4_KV_SRC=1 it also saves the pre-write source rows to
        <path minus .npy>.src.npz, which separates the write kernel from any
        difference inherited from upstream layers."""
        rows = self.kv_rows(layer)
        np.save(path, rows)
        print("kv dump: layer %d %d rows x %d (%s) -> %s"
              % (layer, rows.shape[0], rows.shape[1], rows.dtype, path), flush=True)
        s = self._kvsrc.get(layer)
        if s is not None:
            zero = np.zeros((0, HD), np.float32)
            sp = path[:-4] + ".src.npz" if path.endswith(".npy") else path + ".src.npz"
            np.savez(sp,
                     attn=np.stack(s["attn"]) if s["attn"] else zero,
                     comp=np.stack(s["comp"]) if s["comp"] else zero)
            print("kv src: layer %d attn %d comp %d -> %s"
                  % (layer, len(s["attn"]), len(s["comp"]), sp), flush=True)
        return rows

    def _vbufs(self, T):
        """T-sized work buffers for verify(), allocated once per T."""
        v = getattr(self, "_vt", None)
        if v is not None and v["T"] == T:
            return v
        D = lambda *s, t=cp.float32: cp.zeros(s, t)  # noqa: E731
        v = {"T": T}
        nt = self.c["topk"]
        v["h"] = D(T * HC * H)
        v["h2"] = D(T * HC * H)
        v["x"] = D(T * H)
        v["xn"] = D(T * H)
        v["post"] = D(T * HC)
        v["comb"] = D(T * HC * HC)
        v["qx"] = D(T * H, t=cp.int8)
        v["sx"] = D(T * H // 32)
        v["ax"] = D(T * H // 32, t=cp.int32)
        v["qr"] = D(T * 1024)
        v["qr2"] = D(T * 1024)
        v["q1024"] = D(T * 1024, t=cp.int8)
        v["s1024"] = D(T * 32)
        v["a1024"] = D(T * 32, t=cp.int32)
        v["qv"] = D(T * NH * HD)
        v["kv"] = D(T * HD)
        v["o"] = D(T * NH * HD)
        # group-major copy of v["o"] for the batched o-projection (P2-2):
        # (8 groups of 4096) x T, so each wo_a slab is contiguous over T rows
        v["og"] = D(T * NH * HD)
        v["qo"] = D(T * NH * HD, t=cp.int8)
        v["so"] = D(T * NH * HD // 32)
        v["ao"] = D(T * NH * HD // 32, t=cp.int32)
        v["oa"] = D(T * 8192)
        v["qoa"] = D(T * 8192, t=cp.int8)
        v["soa"] = D(T * 8192 // 32)
        v["aoa"] = D(T * 8192 // 32, t=cp.int32)
        v["y"] = D(T * H)
        v["moe"] = D(T * H)
        v["sh"] = D(T * H)
        v["router"] = D(T * NE)
        v["he"] = D(T * nt * FD)
        v["hq"] = D(T * nt * FD, t=cp.int8)
        v["hs"] = D(T * nt * FD // 32)
        v["ha"] = D(T * nt * FD // 32, t=cp.int32)
        v["parts"] = D(T * nt * H)
        v["pslot"] = D(T * 6, t=cp.int32)
        v["ptok"] = D(T * 6, t=cp.int32)
        v["pwt"] = D(T * 6)
        v["sg"] = D(T * FD)
        v["su"] = D(T * FD)
        v["qsh"] = D(T * FD, t=cp.int8)
        v["ssh"] = D(T * FD // 32)
        v["ash"] = D(T * FD // 32, t=cp.int32)
        v["ck"] = D(T * 1024)
        v["cg"] = D(T * 1024)
        v["pool"] = D(T * HD)
        v["qfin"] = D(T * H, t=cp.int8)
        v["sfin"] = D(T * H // 32)
        v["afin"] = D(T * H // 32, t=cp.int32)
        v["logits"] = D(T * self.c["vocab"])
        self._vt = v
        return v

    def verify(self, toks, want_h=False):
        """T tokens through all layers in one pass: per-token attention/cache (the only
        cross-token dependency), one router round trip and one expert upload for the chunk,
        batched dense GEMMs (gemmT8B/gemmF16B over T rows) and the grouped MoE pair list."""
        c = self.c
        K, L = self.K, self.L
        A = self._a
        T = len(toks)
        v = self._vbufs(T)
        # KINDI_DSV4_O_BATCH=1: one o-projection for the whole chunk instead of
        # nine launches per token (measured 11.74 ms/token at T=1 against
        # 0.716 ms/token at T=160 in tools/ds4_o_bench.py). Off by default until
        # the logits gate passes.
        OB = os.environ.get("KINDI_DSV4_O_BATCH", "1") == "1" and T >= 8
        eps, hc_eps, sink = c["rms_eps"], c["hc_eps"], c["sinkhorn"]
        pos0 = self.pos
        for t, tok in enumerate(toks):
            e = self.W.embed(int(tok)).numpy().astype(np.float32)
            v["h"][t * HC * H:(t + 1) * HC * H] = cp.asarray(np.tile(e, HC))
        Dh, Dh2 = v["h"], v["h2"]
        self._vlay = [] if os.environ.get("KINDI_VDBG") else None
        self.t_attn = self.t_moe = self.t_ffnrest = 0.0
        self.t_split = {"q": 0.0, "kv": 0.0, "comp": 0.0, "idx": 0.0, "core": 0.0, "o": 0.0}
        sync = os.environ.get("KINDI_SYNC")
        pf_on = os.environ.get("KINDI_PF", "1") != "0" and self.xs is not None
        prev_route = getattr(self, "_prev_route", None)
        routes = {}
        for l in range(c["n_layer"]):
            a = self.attrs_d(l)
            p = "blk.%d." % l
            wq_a, ne, ty = self.dev(p + "attn_q_a.weight")
            wq_b, ne, ty = self.dev(p + "attn_q_b.weight")
            wkv, ne, ty = self.dev(p + "attn_kv.weight")
            wo_a, ne, ty = self.dev(p + "attn_output_a.weight")
            rb = Q.nbytes(ty, 4096)
            wo_b, ne, ty = self.dev(p + "attn_output_b.weight")
            Dc = self.Dcache[self.row0[l] * HD:]
            if a["ratio"]:
                r, w, n, ov = a["ratio"], a["cw"], a["cn"], a["cov"]
                st = self._cs.get(l)
                if st is None:
                    st = self._cs[l] = dict(kv=cp.zeros(n * w, cp.float32),
                                           score=cp.full(n * w, -np.inf, np.float32))
            # ---- attention: per token (the KV cache orders the chunk)
            ta = time.perf_counter()
            ts = self.t_split

            def lap(key, t0):
                ts[key] += time.perf_counter() - t0
                if sync:
                    cp.cuda.Stream.null.synchronize()   # attribute the GPU work to this section
            if pf_on and prev_route and l in prev_route:
                self.xs.prefetch(l, prev_route[l])
            for t in range(T):
                pos = pos0 + t
                tq = time.perf_counter()
                hr = Dh[t * HC * H:]
                L.fn("k160_hc_pre")((1,), (256,), A(
                    hr, a["hc_attn_fn"], a["hc_attn_scale"], a["hc_attn_base"],
                    v["x"][t * H:], v["post"][t * HC:], v["comb"][t * HC * HC:],
                    H, HC, sink, eps, hc_eps))
                L.fn("k160_rmsq8")((1,), (256,), A(
                    v["x"][t * H:], a["norm"], v["xn"][t * H:], v["qx"][t * H:],
                    v["sx"][t * H // 32:], v["ax"][t * H // 32:], H, eps, 1))
                K.gemmT8B(wq_a, 1024, 4096, v["qx"][t * H:], v["sx"][t * H // 32:],
                          v["qr"][t * 1024:], 1, 1024)
                L.fn("k160_rmsq8")((1,), (256,), A(
                    v["qr"][t * 1024:], a["q_norm"], v["qr2"][t * 1024:],
                    v["q1024"][t * 1024:], v["s1024"][t * 32:], v["a1024"][t * 32:],
                    1024, eps, 1))
                K.gemmT8B(wq_b, NH * HD, 1024, v["q1024"][t * 1024:], v["s1024"][t * 32:],
                          v["qv"][t * NH * HD:], 1, NH * HD)
                L.fn("k160_head_rms")((NH,), (256,), A(v["qv"][t * NH * HD:], NH, HD, eps))
                L.fn("k160_rope")((NH,), (32,), A(v["qv"][t * NH * HD:], NH, HD, RD, a["fc"], pos, 0))
                lap("q", tq)
                tk = time.perf_counter()
                K.gemmT8B(wkv, HD, 4096, v["qx"][t * H:], v["sx"][t * H // 32:],
                          v["kv"][t * HD:], 1, HD)
                L.fn("k160_rmsq8")((1,), (256,), A(
                    v["kv"][t * HD:], a["kv_norm"], v["kv"][t * HD:], v["qx"][t * H:],
                    v["sx"][t * H // 32:], v["ax"][t * H // 32:], HD, eps, 0))
                L.fn("k160_rope")((1,), (32,), A(v["kv"][t * HD:], 1, HD, RD, a["fc"], pos, 0))
                lap("kv", tk)
                tc = time.perf_counter()
                if a["ratio"]:
                    phase = pos % r
                    slot = (r + phase) if ov else phase
                    K.gemmF16B(a["ckv"], w, H, v["xn"][t * H:], v["ck"][t * w:], 1, w)
                    K.gemmF16B(a["cgate"], w, H, v["xn"][t * H:], v["cg"][t * w:], 1, w)
                    L.fn("k160_comp_write")(((w + 255) // 256,), (256,), A(
                        st["kv"], st["score"], v["ck"][t * w:], v["cg"][t * w:], a["ape"][phase], slot, w))
                    if (pos + 1) % r == 0:
                        po = v["pool"][t * HD:]
                        L.fn("k160_comp_pool")(((HD + 255) // 256,), (256,), A(
                            st["kv"], st["score"], po, HD, w, n, ov))
                        if ov:
                            L.fn("k160_comp_shift")(((r * w + 255) // 256,), (256,), A(
                                st["kv"], st["score"], r * w))
                        L.fn("k160_rmsq8")((1,), (256,), A(
                            po, a["cnorm"], po, v["qx"][t * H:], v["sx"][t * H // 32:],
                            v["ax"][t * H // 32:], HD, eps, 0))
                        L.fn("k160_rope")((1,), (32,), A(po, 1, HD, RD, a["fc"], pos + 1 - r, 0))
                        L.fn("k160_row_write")(((HD + 255) // 256,), (256,), A(
                            Dc, po, 128 + self._ncomp[l], HD, self.KVH))
                        self._ncomp[l] += 1
                        assert self._ncomp[l] <= self.cap[l], "compressed cache full at layer %d" % l
                lap("comp", tc)
                ti = time.perf_counter()
                if self.TOPK and a["ratio"] == 4:
                    ld = self._lid.get(l)
                    if ld is None:
                        ld = self._lid[l] = dict(kv=cp.zeros(8 * 256, cp.float32),
                                                 score=cp.full(8 * 256, -np.inf, np.float32),
                                                 keys=cp.zeros(self.cap[l] * 128, cp.float32), n=0)
                    K.gemmF16B(a["lid_wkv"], 256, H, v["xn"][t * H:], self.Dlkv, 1, 256)
                    K.gemmF16B(a["lid_wgate"], 256, H, v["xn"][t * H:], self.Dlsc, 1, 256)
                    lslot = 4 + (pos % 4)
                    L.fn("k160_comp_write")((1,), (256,), A(ld["kv"], ld["score"], self.Dlkv,
                                                           self.Dlsc, a["lid_ape"][pos % 4], lslot, 256))
                    if (pos + 1) % 4 == 0:
                        L.fn("k160_comp_pool")((1,), (128,), A(ld["kv"], ld["score"], self.Dlp,
                                                              128, 256, 8, 1))
                        L.fn("k160_comp_shift")((4,), (256,), A(ld["kv"], ld["score"], 1024))
                        L.fn("k160_rmsq8")((1,), (256,), A(self.Dlp, a["lid_norm"], self.Dlp,
                                                           v["qx"][t * H:], v["sx"][t * H // 32:],
                                                           v["ax"][t * H // 32:], 128, eps, 0))
                        L.fn("k160_rope")((1,), (32,), A(self.Dlp, 1, 128, 64, a["fc"], pos - 3, 0))
                        L.fn("k160_row_write")((1,), (256,), A(ld["keys"], self.Dlp, ld["n"], 128, 0))
                        ld["n"] += 1
                L.fn("k160_cache_write")(((HD + 255) // 256,), (256,), A(Dc, v["kv"][t * HD:], 128, pos, HD, self.KVH))
                nsel = -1
                if self.TOPK and a["ratio"] == 4:
                    ld = self._lid[l]
                    nk = ld["n"]
                    # engage as soon as the selection can bound the attention
                    if nk > self.TOPK:
                        K.gemmT8B(a["idx_q_b"], 8192, 1024, v["q1024"][t * 1024:],
                                  v["s1024"][t * 32:], self.Dlq, 1, 8192)
                        L.fn("k160_rope")((64,), (32,), A(self.Dlq, 64, 128, 64, a["fc"], pos, 0))
                        K.gemmF16B(a["idx_proj"], 64, H, v["xn"][t * H:], self.Dlw, 1, 64)
                        L.fn("k160_idx_score_w" if self.IDX_W else "k160_idx_score")((nk,), (128,), A(
                            self.Dlq, ld["keys"], self.Dlw, self.Dlscore, 64, nk, 128,
                            1.0 / (128.0 * 64) ** 0.5))
                        if os.environ.get("KINDI_IDX_HOST"):
                            sc = cp.asnumpy(self.Dlscore[:nk])
                            sel = np.sort(np.argpartition(-sc, self.TOPK - 1)[:self.TOPK])
                            self.Dcidx[:self.TOPK] = cp.asarray(sel.astype(np.int32))
                        else:
                            L.fn("k160_topk_radix" if self.RADIX_TOPK else "k160_topk")(
                                (1,), (256,), A(self.Dlscore, nk, self.TOPK, self.Dcidx))
                        nsel = self.TOPK
                        self.idx_calls = getattr(self, "idx_calls", 0) + 1
                lap("idx", ti)
                tcore = time.perf_counter()
                if nsel >= 0:
                    L.fn("k160_attn_idx")((NH,), (128,), A(
                        v["qv"][t * NH * HD:], Dc, a["sink"], v["o"][t * NH * HD:],
                        NH, HD, 128, pos, HD ** -0.5, self.Dcidx, nsel, self.KVH))
                else:
                    L.fn("k160_attn")((NH,), (128,), A(
                        v["qv"][t * NH * HD:], Dc, a["sink"], v["o"][t * NH * HD:],
                        NH, HD, 128, pos, HD ** -0.5, self._ncomp[l], self.KVH))
                L.fn("k160_rope")((NH,), (32,), A(v["o"][t * NH * HD:], NH, HD, RD, a["fc"], pos, 1))
                lap("core", tcore)
                if not OB:
                    to = time.perf_counter()
                    K.q8_into(v["o"][t * NH * HD:], NH * HD, v["qo"][t * NH * HD:],
                              v["so"][t * NH * HD // 32:], v["ao"][t * NH * HD // 32:])
                    if os.environ.get("KINDI_DSV4_O1", "1") == "1":
                        K.fn("k_moe_gemm8o")((4096,), (32,), A(
                            wo_a, v["qo"][t * NH * HD:], v["so"][t * NH * HD // 32:],
                            v["oa"][t * 8192:], np.int32(4096), np.int32(1024), np.int32(4096)))
                    else:
                        for gi in range(8):
                            K.gemmT8B(wo_a[gi * 1024 * rb:], 1024, 4096,
                                      v["qo"][t * NH * HD + gi * 4096:],
                                      v["so"][t * NH * HD // 32 + gi * 128:],
                                      v["oa"][t * 8192 + gi * 1024:], 1, 1024)
                    K.q8_into(v["oa"][t * 8192:], 8192, v["qoa"][t * 8192:],
                              v["soa"][t * 256:], v["aoa"][t * 256:])
                    K.gemmT8B(wo_b, 4096, 8192, v["qoa"][t * 8192:], v["soa"][t * 256:],
                              v["y"][t * H:], 1, 4096)
                    L.fn("k160_hc_post")(((HC * H + 255) // 256,), (256,), A(
                        v["y"][t * H:], hr, v["post"][t * HC:], v["comb"][t * HC * HC:],
                        Dh2[t * HC * H:], H, HC))
                    lap("o", to)
            if OB:
                # one o-projection for the chunk: repack o to group-major, quantize
                # all T rows in one pass (32-element blocks never cross a 4096
                # group boundary, so this is the per-token q8 bit for bit), then
                # one T-row GEMM per wo_a group and one for wo_b. hc_post stays
                # per token, after y exists for every token.
                to = time.perf_counter()
                OD = os.environ.get("KINDI_DSV4_O_DEBUG") == "1"
                if os.environ.get("KINDI_DSV4_O_SYNC") == "1":
                    cp.cuda.Stream.null.synchronize()
                if os.environ.get("KINDI_DSV4_O_SYNC") == "4":
                    cp.cuda.runtime.deviceSynchronize()
                _n = T * NH * HD
                if os.environ.get("KINDI_DSV4_O_REPACK", "hip") == "hip":
                    L.fn("k160_repack_o")(((_n + 255) // 256,), (256,), A(v["o"], v["og"], np.int32(T)))
                else:
                    v["og"].reshape(8, T, 4096)[:] = v["o"].reshape(T, 8, 4096).transpose(1, 0, 2)
                if os.environ.get("KINDI_DSV4_O_DUMP") == "1" and l in (0, 42):
                    dd = os.path.join(os.environ.get("TEMP", "."), "opencode")
                    np.save(os.path.join(dd, "dbg_o_l%d.npy" % l), cp.asnumpy(v["o"]))
                    np.save(os.path.join(dd, "dbg_og_l%d.npy" % l), cp.asnumpy(v["og"]))
                    print("o dump L%d T=%d ptr %d/%d" % (l, T, v["o"].data.ptr, v["og"].data.ptr), flush=True)
                if os.environ.get("KINDI_DSV4_O_SYNC") == "2":
                    cp.cuda.Stream.null.synchronize()
                if os.environ.get("KINDI_DSV4_O_SYNC") == "3":
                    cp.cuda.runtime.deviceSynchronize()
                t_rp = time.perf_counter()
                if OD:
                    cp.cuda.Stream.null.synchronize()
                K.q8_into(v["og"], T * NH * HD, v["qo"], v["so"], v["ao"])
                t_q8 = time.perf_counter()
                if OD:
                    cp.cuda.Stream.null.synchronize()
                for gi in range(8):
                    K.gemmT8B(wo_a[gi * 1024 * rb:], 1024, 4096,
                              v["qo"][gi * T * 4096:], v["so"][gi * T * 128:],
                              v["oa"][gi * 1024:], T, 8192)
                t_ga = time.perf_counter()
                if OD:
                    cp.cuda.Stream.null.synchronize()
                K.q8_into(v["oa"], T * 8192, v["qoa"], v["soa"], v["aoa"])
                t_qb = time.perf_counter()
                if OD:
                    cp.cuda.Stream.null.synchronize()
                K.gemmT8B(wo_b, 4096, 8192, v["qoa"], v["soa"], v["y"], T, 4096)
                t_wb = time.perf_counter()
                if OD:
                    cp.cuda.Stream.null.synchronize()
                for t in range(T):
                    L.fn("k160_hc_post")(((HC * H + 255) // 256,), (256,), A(
                        v["y"][t * H:], Dh[t * HC * H:], v["post"][t * HC:],
                        v["comb"][t * HC * HC:], Dh2[t * HC * H:], H, HC))
                if OD:
                    cp.cuda.Stream.null.synchronize()
                    print("o parts L%d: repack %.2f q8 %.2f gemm %.2f q8b %.2f wo_b %.2f hc %.2f ms"
                          % (l, 1e3 * (t_rp - to), 1e3 * (t_q8 - t_rp), 1e3 * (t_ga - t_q8),
                             1e3 * (t_qb - t_ga), 1e3 * (t_wb - t_qb),
                             1e3 * (time.perf_counter() - t_wb)), flush=True)
                lap("o", to)
            # ---- FFN: batched across the chunk
            # PROMPT_SKIP: past layer L only the last 128 rows need the experts (older
            # rows are outside every later token's 128-row window); they keep h_attn.
            ps = int(os.environ.get("KINDI_PROMPT_SKIP", "0"))
            s0 = T - 128 if (ps and l >= ps and T > 128) else 0
            na = T - s0
            if s0:
                self.pskipped = getattr(self, "pskipped", 0) + s0
            for t in range(s0, T):
                hrow = Dh2[t * HC * H:]
                L.fn("k160_hc_pre")((1,), (256,), A(
                    hrow, a["hc_ffn_fn"], a["hc_ffn_scale"], a["hc_ffn_base"],
                    v["x"][(t - s0) * H:], v["post"][(t - s0) * HC:],
                    v["comb"][(t - s0) * HC * HC:], H, HC, sink, eps, hc_eps))
                L.fn("k160_rmsq8")((1,), (256,), A(
                    v["x"][(t - s0) * H:], a["ffn_norm"], v["xn"][(t - s0) * H:],
                    v["qx"][(t - s0) * H:], v["sx"][(t - s0) * H // 32:],
                    v["ax"][(t - s0) * H // 32:], H, eps, 1))
            wgi, ne, ty = self.dev(p + "ffn_gate_inp.weight")
            if sync:
                cp.cuda.Stream.null.synchronize()
            self.t_attn += time.perf_counter() - ta
            tm = time.perf_counter()
            K.gemmF16B(wgi, NE, H, v["xn"], v["router"], na, NE)
            lg = cp.asnumpy(v["router"][:na * NE]).reshape(na, NE)
            xn_host = None
            if os.environ.get("KINDI_TRACE"):
                tr = getattr(self, "_trace", None)
                if tr is None:
                    tr = self._trace = {}
                if xn_host is None:
                    xn_host = cp.asnumpy(v["xn"][:na * H]).reshape(na, H)
                tr.setdefault(l, []).append((lg.copy(), xn_host.copy()))
            pairs = []
            if a["tid2eid"] is None:
                bias_np = a["gate_bias"].numpy()
                wnp, ixn = self._route_np(lg, bias_np, c["topk"], c["route_scale"])
                for t in range(na):
                    for k in range(c["topk"]):
                        pairs.append((int(ixn[t, k]), t, float(wnp[t, k])))
            else:
                for t in range(na):
                    wt, idx = R.route(torch.from_numpy(np.ascontiguousarray(lg[t:t + 1])),
                                      a["gate_bias"], a["tid2eid"], torch.tensor([toks[t + s0]]),
                                      c["topk"], c["route_scale"])
                    ids_t = [int(e) for e in idx[0]]
                    for k in range(c["topk"]):
                        pairs.append((ids_t[k], t, float(wt[0, k])))
            union = sorted(set(e for e, _, _ in pairs))
            routes[l] = union
            # light-expert skip: pairs below tau x the token's max weight run on the
            # CPU (which is idle while the GPU works), the rest on the GPU
            tau = float(os.environ.get("KINDI_SKIP", "0"))
            light = []
            if tau > 0 and a["tid2eid"] is None:
                mxw = {}
                for e, t, w in pairs:
                    if w > mxw.get(t, 0.0):
                        mxw[t] = w
                heavy = [q for q in pairs if q[2] >= tau * mxw[q[1]]]
                light = [q for q in pairs if q[2] < tau * mxw[q[1]]]
                if not heavy:
                    heavy, light = pairs, []
                pairs = heavy
                union = sorted(set(e for e, _, _ in pairs))
                routes[l] = union
            rank = {e: i for i, e in enumerate(union)}
            pairs.sort(key=lambda q: rank[q[0]])
            npair = len(pairs)
            v["pslot"][:npair] = cp.asarray(np.array([rank[e] for e, _, _ in pairs], np.int32))
            v["ptok"][:npair] = cp.asarray(np.array([t for _, t, _ in pairs], np.int32))
            v["pwt"][:npair] = cp.asarray(np.array([wt for _, _, wt in pairs], np.float32))
            wg, wu, wd, tyg, tyd, miss = self._upload_experts(l, union)
            K.gate_upT(tyg, wg, wu, FD, H, v["qx"], v["sx"], v["ax"], v["pslot"], v["ptok"],
                       npair, v["he"], limit=c["swiglu"])
            K.q8_into(v["he"], npair * FD, v["hq"], v["hs"], v["ha"])
            K.downT(tyd, wd, H, FD, v["hq"], v["hs"], v["ha"], v["pslot"], npair, v["parts"])
            K.combineT(v["parts"], v["pwt"], v["ptok"], npair, H, na, v["moe"])
            if light:
                # runs while the GPU kernels above are in flight; fetched only when needed
                if xn_host is None:
                    xn_host = cp.asnumpy(v["xn"][:na * H]).reshape(na, H)
                cpu_part = self._cpu_experts(l, light, xn_host)
                v["moe"][:na * H] += cp.asarray(cpu_part.reshape(-1))
                self.skipped = getattr(self, "skipped", 0) + len(light)
            if sync:
                cp.cuda.Stream.null.synchronize()
            self.t_moe += time.perf_counter() - tm
            tf = time.perf_counter()
            wsg, ne, ty = self.dev(p + "ffn_gate_shexp.weight")
            wsu, ne, ty = self.dev(p + "ffn_up_shexp.weight")
            wsd, ne, ty = self.dev(p + "ffn_down_shexp.weight")
            K.gemmT8B(wsg, FD, H, v["qx"], v["sx"], v["sg"], na, FD)
            K.gemmT8B(wsu, FD, H, v["qx"], v["sx"], v["su"], na, FD)
            for t in range(na):
                K.silu_mul_clamp(v["sg"][t * FD:], v["su"][t * FD:], v["sg"][t * FD:],
                                 FD, c["swiglu"])
            K.q8_into(v["sg"], na * FD, v["qsh"], v["ssh"], v["ash"])
            K.gemmT8B(wsd, H, FD, v["qsh"], v["ssh"], v["sh"], na, H)
            L.fn("k160_add")(((na * H + 255) // 256,), (256,), A(v["moe"], v["sh"], na * H))
            if os.environ.get("KINDI_VDBG") and l == int(os.environ.get("KINDI_VDBG_LAYER", "0")):
                np.savez(os.path.join(os.environ.get("TEMP", "."), "opencode", "vdbg.npz"),
                         yattn=cp.asnumpy(v["y"]).copy(), h_attn=cp.asnumpy(Dh2).copy(),
                         moe=cp.asnumpy(v["moe"]).copy(), sh=cp.asnumpy(v["sh"]).copy(),
                         router=cp.asnumpy(v["router"]).copy(),
                         pslot=cp.asnumpy(v["pslot"]).copy(), pwt=cp.asnumpy(v["pwt"]).copy(),
                         x=cp.asnumpy(v["x"]).copy(), xn=cp.asnumpy(v["xn"]).copy(),
                         post=cp.asnumpy(v["post"]).copy(), comb=cp.asnumpy(v["comb"]).copy())
            for t in range(s0, T):
                L.fn("k160_hc_post")(((HC * H + 255) // 256,), (256,), A(
                    v["moe"][(t - s0) * H:], Dh2[t * HC * H:], v["post"][(t - s0) * HC:],
                    v["comb"][(t - s0) * HC * HC:], Dh[t * HC * H:], H, HC))
            if s0:
                # rows the skip left out keep their attention output (no FFN residual)
                Dh[:s0 * HC * H] = Dh2[:s0 * HC * H]
            if self._vlay is not None:
                self._vlay.append(cp.asnumpy(Dh[:HC * H]).copy())
            if sync:
                cp.cuda.Stream.null.synchronize()
            self.t_ffnrest += time.perf_counter() - tf
        th = time.perf_counter()
        if pf_on:
            self._prev_route = routes
        hfn = self._raw("output_hc_fn.weight")
        hfs = self._vec_dev("output_hc_scale.weight")
        hfb = self._vec_dev("output_hc_base.weight")
        onorm = self._vec_dev("output_norm.weight")
        for t in range(T):
            L.fn("k160_hc_head")((1,), (256,), A(Dh[t * HC * H:], hfn, hfs, hfb,
                                                v["x"][t * H:], H, HC, eps, hc_eps))
            L.fn("k160_rmsq8")((1,), (256,), A(
                v["x"][t * H:], onorm, v["xn"][t * H:], v["qfin"][t * H:],
                v["sfin"][t * H // 32:], v["afin"][t * H // 32:], H, eps, 1))
        wo, ne, ty = self.dev("output.weight")
        K.gemmT8B(wo, c["vocab"], H, v["qfin"], v["sfin"], v["logits"], T, c["vocab"])
        if sync:
            cp.cuda.Stream.null.synchronize()
        self.t_head = time.perf_counter() - th
        if os.environ.get("KINDI_VDBG"):
            np.savez(os.path.join(os.environ.get("TEMP", "."), "opencode", "vfinal.npz"),
                     h=cp.asnumpy(Dh).copy(), hc=cp.asnumpy(v["x"]).copy(),
                     normed=cp.asnumpy(v["xn"]).copy(),
                     logits=cp.asnumpy(v["logits"][:c["vocab"]]).copy(),
                     layers=np.stack(self._vlay))
        lgs = torch.from_numpy(cp.asnumpy(v["logits"]).reshape(T, c["vocab"]))
        if want_h:
            # the MTP consumes the target's HC state before the output HC head
            return lgs, cp.asnumpy(Dh[:T * HC * H]).reshape(T, HC, H).copy()
        return lgs

    def reset(self):
        """Clear every piece of sequence state (KV, compressor, indexer)."""
        self.Dcache[:] = 0
        self._ncomp = [0] * self.c["n_layer"]
        self._lid = {}
        self._cs = {}
        self.pos = 0

    # ------------------------------------------------------- speculation ---
    def _spec_snapshot(self):
        """Checkpoint the state a rejected block must undo: the 128-row window
        ring of every layer (a plain pos rewind leaves stale slots that later
        tokens would read as older positions), the compressor ring, the indexer
        ring, and the append counters."""
        n = self.c["n_layer"]
        if getattr(self, "_wsnap", None) is None:
            self._wsnap = cp.empty(n * 128 * HD, self.Dcache.dtype)
        for l in range(n):
            r0 = self.row0[l] * HD
            self._wsnap[l * 128 * HD:(l + 1) * 128 * HD] = self.Dcache[r0:r0 + 128 * HD]
        cs = {}
        for l, st in self._cs.items():
            a = self.attrs_d(l)
            m = a["cn"] * a["cw"]          # cn = (1+ov)*ratio: the whole ring
            cs[l] = (m, st["kv"][:m].copy(), st["score"][:m].copy())
        lid = {l: (d["n"], d["kv"].copy(), d["score"].copy())
               for l, d in self._lid.items()}
        return dict(ncomp=list(self._ncomp), cs=cs, lid=lid)

    def _spec_restore(self, s):
        self._ncomp = list(s["ncomp"])
        # entries created after the snapshot did not exist before the block
        for l in list(self._cs):
            if l not in s["cs"]:
                del self._cs[l]
        for l in list(self._lid):
            if l not in s["lid"]:
                del self._lid[l]
        for l, (m, kv, sc) in s["cs"].items():
            self._cs[l]["kv"][:m] = kv
            self._cs[l]["score"][:m] = sc
        for l, (n, kv, sc) in s["lid"].items():
            d = self._lid[l]
            d["n"] = n
            d["kv"][:] = kv
            d["score"][:] = sc
        for l in range(self.c["n_layer"]):
            r0 = self.row0[l] * HD
            self.Dcache[r0:r0 + 128 * HD] = self._wsnap[l * 128 * HD:(l + 1) * 128 * HD]

    def speculate(self, history, n_new, k, next_tok, pos0):
        """Suffix-proposed speculative decode, target-verified.

        history ends with the committed token at pos0-1 (next_tok is appended by
        the caller before the first round). A block is [next_tok] + drafts; each
        draft is compared with the target's argmax at the preceding input
        position. On full acceptance the state is kept; otherwise it is restored
        and the accepted prefix is replayed, so KV/compressor/indexer state is
        exactly what a target-only run would have written.
        """
        out = []
        stats = dict(rounds=0, drafts=0, accepted=0, replays=0, t_ver=0.0, t_prop=0.0,
                     proposed=0)
        while len(out) < n_new:
            t0 = time.perf_counter()
            drafts = suffix_propose(history, k)
            stats["t_prop"] += time.perf_counter() - t0
            if not drafts:
                self.pos = pos0
                t = int(torch.argmax(self.forward(next_tok)))
                out.append(t)
                history.append(t)
                next_tok = t
                pos0 += 1
                stats["rounds"] += 1
                continue
            snap = self._spec_snapshot()
            self.pos = pos0
            stats["proposed"] += 1
            t1 = time.perf_counter()
            logits = self.verify([next_tok] + drafts)
            a = 0
            while a < len(drafts) and int(torch.argmax(logits[a])) == drafts[a]:
                a += 1
            extra = int(torch.argmax(logits[a]))
            if a < len(drafts):
                # checkpoint-replay: undo the block, write only the accepted prefix
                self._spec_restore(snap)
                self.pos = pos0
                lg2 = self.verify([next_tok] + drafts[:a])
                extra = int(torch.argmax(lg2[a]))
                stats["replays"] += 1
            stats["t_ver"] += time.perf_counter() - t1
            out.extend(drafts[:a])
            history.extend(drafts[:a])
            out.append(extra)
            history.append(extra)
            next_tok = extra
            pos0 += a + 1
            stats["rounds"] += 1
            stats["drafts"] += len(drafts)
            stats["accepted"] += a
        return out[:n_new], stats

    @staticmethod
    def _route_np(lg, bias, topk, route_scale):
        """R.route over T rows at once in numpy (softplus -> sqrt -> +bias -> top-k ->
        normalise the pre-bias scores). Bit-compatible with the torch path for the
        hash-free layers; the caller keeps R.route for hash layers (tid2eid)."""
        x = lg.astype(np.float32)
        sc = np.sqrt(np.logaddexp(0.0, x))          # softplus
        if bias is not None:
            sc = sc + bias
        idx = np.argpartition(-sc, topk - 1, axis=1)[:, :topk]
        # exact order: sort the selected scores descending to match topk's return order
        order = np.argsort(-np.take_along_axis(sc, idx, 1), axis=1, kind="stable")
        idx = np.take_along_axis(idx, order, 1)
        orig = np.sqrt(np.logaddexp(0.0, np.take_along_axis(x, idx, 1)))
        w = orig / orig.sum(1, keepdims=True) * route_scale
        return w, idx

    def mv(self, name, x, off=0, rows=None, cols=None):
        """host matvec on the main GGUF mapping (the MTP drafter's output head)."""
        ne, ty, toff = self.W.t[name]
        rows = int(rows if rows is not None else ne[1])
        cols = int(cols if cols is not None else ne[0])
        ptr = self.xs.base + self.W.g.data_start + toff + off
        x32 = np.asarray(x.detach().cpu().numpy() if torch.is_tensor(x) else x, np.float32)
        y = np.zeros(rows, np.float32)
        if ty in (8, 10, 16):
            xq, xs = self.q8c(x32)
            self.plib.dsv4_mv(ty, ctypes.c_void_p(ptr), rows, cols, pv(xq), pv(xs), None, pv(y))
        else:
            self.plib.dsv4_mv(ty, ctypes.c_void_p(ptr), rows, cols, None, None, pv(x32), pv(y))
        return torch.from_numpy(y)

    def q8c(self, x):
        """CPU q8 (per-32 amax/127) into thread-local buffers, for the light-expert path."""
        tl = getattr(self, "_tl", None)
        if tl is None:
            import threading
            tl = self._tl = threading.local()
        buf = getattr(tl, "qb", None)
        if buf is None:
            buf = tl.qb = {}
        x32 = np.ascontiguousarray(x, np.float32)
        n = x32.size
        if n not in buf:
            buf[n] = (np.empty(n, np.int8), np.empty(n // 32, np.float32))
        q, sc = buf[n]
        self.plib.dsv4_q8_rows(pv(x32), 1, n, pv(q), pv(sc))
        return q, sc

    def cmv(self, ty, ptr, rows, cols, xq, xs):
        y = np.zeros(rows, np.float32)
        self.plib.dsv4_mv(ty, ctypes.c_void_p(ptr), rows, cols, pv(xq), pv(xs), None, pv(y))
        return torch.from_numpy(y)

    def _cpu_experts(self, l, pairs, x32):
        """Light experts on the CPU from the mapped file, while the GPU runs the heavy ones.
        pairs: [(eid, token, weight)]; x32: [T, H] float32. Returns [T, H] float32."""
        c = self.c
        H, FD = c["hidden"], c["ff_exp"]
        p = "blk.%d." % l
        gne, gty, goff = self.W.t[p + "ffn_gate_exps.weight"]
        une, uty, uoff = self.W.t[p + "ffn_up_exps.weight"]
        dne, dty, doff = self.W.t[p + "ffn_down_exps.weight"]
        rows, cols = int(gne[1]), int(gne[0])
        drows, dcols = int(dne[1]), int(dne[0])
        rbg = Q.nbytes(gty, cols) * rows
        rbu = Q.nbytes(uty, cols) * rows
        rbd = Q.nbytes(dty, dcols) * drows
        base = self.xs.base + self.W.g.data_start
        out = np.zeros((x32.shape[0], H), np.float32)
        po = getattr(self, "_pool", None)
        if po is None:
            from concurrent.futures import ThreadPoolExecutor
            import multiprocessing
            po = self._pool = ThreadPoolExecutor(max_workers=int(
                os.environ.get("KINDI_CPU_WORKERS", str(max(1, multiprocessing.cpu_count() // 2)))))

        def one(item):
            eid, items = item
            ts = [t for t, _ in items]
            xr = x32[ts]
            g_ = self.cmvb(gty, base + goff + rbg * eid, FD, H, xr)
            u_ = self.cmvb(uty, base + uoff + rbu * eid, FD, H, xr)
            he = R.swiglu(g_, u_, c["swiglu"])
            part = self.cmvb(dty, base + doff + rbd * eid, H, FD, he.numpy())
            for i, (t, w) in enumerate(items):
                out[t] += w * part[i].numpy()

        groups = {}
        for eid, t, w in pairs:
            groups.setdefault(eid, []).append((t, float(w)))
        list(po.map(one, list(groups.items())))
        return out

    def cmvb(self, ty, ptr, rows, cols, xrows):
        """batched (N-row) expert matvec: one weight pass for all rows of an expert."""
        x = np.ascontiguousarray(xrows, np.float32)
        n = x.shape[0]
        q, s = self.q8b(x)
        y = np.zeros(n * rows, np.float32)
        self.plib.dsv4_mv_batch(ty, ctypes.c_void_p(ptr), rows, cols, pv(q), pv(s), None, n, pv(y))
        return torch.from_numpy(y.reshape(n, rows))

    def q8b(self, xrows):
        """per-32 q8 of N rows into reusable buffers (same kernel as the batch MV)."""
        x = np.ascontiguousarray(xrows, np.float32)
        n, cols = x.shape
        key = (n, cols)
        if key not in self._qb:
            self._qb[key] = (np.empty(n * cols, np.int8), np.empty(n * cols // 32, np.float32))
        q, s = self._qb[key]
        self.plib.dsv4_q8_rows(pv(x), n, cols, pv(q), pv(s))
        return q, s

    def _vec_dev(self, name):
        if not hasattr(self, "_vd"):
            self._vd = {}
        if name in self._vd:
            return self._vd[name]
        ne, ty, off = self.W.t[name]
        n = int(np.prod(ne))
        nb = n * 4 if ty == 26 else Q.nbytes(ty, ne[0]) * (n // int(ne[0]))
        raw = self.W._mm[self.W.g.data_start + off: self.W.g.data_start + off + nb]
        v = cp.asarray(Q.decode(ty, raw, n).astype(np.float32))
        self._vd[name] = v
        return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get(
        "KINDI_DSV4_MODEL",
        r"E:\DeepSeek-V4-Flash-0731-K160-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf"))
    ap.add_argument("--ids", default="100")
    ap.add_argument("--max", type=int, default=2)
    ap.add_argument("--xs", type=float, default=0.0)
    ap.add_argument("--maxpos", type=int, default=4096)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--dump", default="", help="save the per-position logits to this .npy")
    ap.add_argument("--kv-dump", default="", help="save KV cache rows to <prefix>.l<N>.npy after the run "
                    "(KINDI_KV_F16=0 stores float32, =1 float16; the P1-2 write-path diff)")
    ap.add_argument("--kv-layer", default="0", help="comma-separated layers whose rows --kv-dump saves")
    a = ap.parse_args()
    ids = [int(v) for v in a.ids.split(",") if v.strip()]
    e = DevEngine(a.model, xstore_gb=a.xs, maxpos=a.maxpos)
    dumps = []
    t0 = time.time()
    if a.chunk >= 1:
        for s in range(0, len(ids[:a.max]), a.chunk):
            chunk = ids[s:s + a.chunk]
            e.pos = s
            e.t_up = e.t_cp = e.t_h2d = e.t_sy = e.t_acq = 0.0
            t1 = time.time()
            lgs = e.verify(chunk)
            dt = time.time() - t1
            if a.dump:
                dumps.append(np.asarray(lgs, dtype=np.float32))
            for j in range(len(chunk)):
                top = torch.topk(lgs[j], 5)
                print("pos %d tok %d -> argmax %d top5 %s (%.2f s; upload %.2f acq %.2f attn %.2f [q %.2f kv %.2f comp %.2f idx %.2f core %.2f o %.2f] moe %.2f rest %.2f head %.2f)"
                      % (s + j, chunk[j], int(top.indices[0]), top.indices.tolist(), dt / len(chunk),
                         e.t_up, e.t_acq, e.t_attn,
                         e.t_split["q"], e.t_split["kv"], e.t_split["comp"],
                         e.t_split["idx"], e.t_split["core"], e.t_split["o"],
                         e.t_moe, e.t_ffnrest, e.t_head), flush=True)
        if getattr(e, "_xcb", None) is not None:
            hh, hm = e._xchit, e._xcmiss
            print("expert VRAM cache: %d hits / %d misses (%.0f%%), fills %d, one-shot %d, "
                  "%d slots (%.2f per layer)"
                  % (hh, hh + hm, 100.0 * hh / max(1, hh + hm), getattr(e, "_xcfill", 0),
                     getattr(e, "_xcnoadmit", 0), e._xcn, e._xcn / 43.0), flush=True)
        try:
            free, total = cp.cuda.runtime.memGetInfo()
            print("VRAM free %.2f / %.2f GiB" % (free / 2 ** 30, total / 2 ** 30), flush=True)
        except Exception:
            pass
        if e.xs is not None:
            st, sec = e.xs.stats()
            print("xstore miss %d bytes %.0f MB resident %d fallbacks %d rfail %d wait_s %.1f read_s %.1f"
                  % (st[3], st[11] / 1e6, st[15], st[5], st[10], sec[0], sec[1]), flush=True)
        print("indexer: %d selections of top-%d; light experts on CPU: %d; prompt-skip rows: %d"
              % (getattr(e, "idx_calls", 0), e.TOPK, getattr(e, "skipped", 0),
                 getattr(e, "pskipped", 0)), flush=True)
        tr = getattr(e, "_trace", None)
        if tr:
            np.savez(os.path.join(os.environ.get("TEMP", "."), "opencode", "route_trace.npz"),
                     **{"l%d_logits" % l: np.concatenate([a for a, _ in v]) for l, v in tr.items()},
                     **{"l%d_x" % l: np.concatenate([b for _, b in v]) for l, v in tr.items()})
            print("trace saved: %d layers" % len(tr), flush=True)
        if a.dump and dumps:
            np.save(a.dump, np.concatenate(dumps, axis=0))
            print("logits saved: %s %s" % (a.dump, np.concatenate(dumps, axis=0).shape), flush=True)
        e.close()
        return
    for step, tok in enumerate(ids[:a.max]):
        e.pos = step
        e.t_up = e.t_exp = 0.0
        e.t_cp = e.t_h2d = e.t_sy = 0.0
        t1 = time.time()
        lg = e.forward(tok)
        dt = time.time() - t1
        if a.dump:
            dumps.append(np.asarray(lg, dtype=np.float32))
        top = torch.topk(lg, 5)
        print("pos %d tok %d -> argmax %d top5 %s (%.2f s; upload %.2f = cp %.2f h2d %.2f sync %.2f)"
              % (step, tok, int(top.indices[0]), top.indices.tolist(), dt, e.t_up,
                 e.t_cp, e.t_h2d, e.t_sy), flush=True)
    if a.dump and dumps:
        np.save(a.dump, np.stack(dumps, axis=0))
        print("logits saved: %s %s" % (a.dump, np.stack(dumps, axis=0).shape), flush=True)
    if a.kv_dump:
        for l in [int(v) for v in a.kv_layer.split(",") if v.strip()]:
            e.kv_dump("%s.l%d.npy" % (a.kv_dump, l), layer=l)
    if e.xs is not None:
        st, sec = e.xs.stats()
        print("xstore miss %d bytes %.0f MB resident %d fallbacks %d rfail %d wait_s %.1f read_s %.1f"
              % (st[3], st[11] / 1e6, st[15], st[5], st[10], sec[0], sec[1]), flush=True)
    e.close()


if __name__ == "__main__":
    main()
