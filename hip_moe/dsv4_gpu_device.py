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
from test_deepseek4_cpu import XStore, build_cpu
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


class DevEngine(ResidentEngine):
    def __init__(self, path, xstore_gb=28.0, maxpos=4096, verbose=True):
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
        self.NCOMP = int(os.environ.get("KINDI_DSV4_NCOMP", str(maxpos // 4 + 16)))
        self.Dcache = D(self.c["n_layer"] * (128 + self.NCOMP) * HD)
        self._cs = {}
        self._ncomp = [0] * self.c["n_layer"]
        self.Dck = D(1024)
        self.Dcg = D(1024)
        self.Dcpool = D(HD)
        self.Dhe = D(NE // NE * 6 * FD) if False else D(6 * FD)
        self.Dq_he = D(6 * FD, t=cp.int8)
        self.Ds_he = D(6 * FD // 32)
        self.Da_he = D(6 * FD // 32, t=cp.int32)
        self.Dparts = D(6 * H)
        self.Dsg = D(FD)
        self.Dsu = D(FD)
        self.Dsh = D(H)
        self.Drouter = D(NE)
        self._dbg = None
        self.Dlogits = D(self.c["vocab"])
        self.Dpwt = D(6)
        pslot = np.arange(6, dtype=np.int32)
        self.Dpslot = cp.asarray(pslot)
        self.Dptok = cp.zeros(6, cp.int32)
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
        self._attrs_d[l] = d
        return d

    @staticmethod
    def _a(*args):
        return tuple(np.int32(x) if isinstance(x, (int, np.integer)) else
                     np.float32(x) if isinstance(x, (float, np.floating)) else x for x in args)

    def forward(self, tok):
        c = self.c
        eps, hc_eps, sink = c["rms_eps"], c["hc_eps"], c["sinkhorn"]
        K, L = self.K, self.L
        A = self._a
        e = self.W.embed(int(tok)).numpy().astype(np.float32)
        self.Dh[...] = cp.asarray(np.tile(e, HC))
        pos = self.pos
        if pos == 0:
            self._ncomp = [0] * c["n_layer"]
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
            Dc = self.Dcache[l * (128 + self.NCOMP) * HD:]
            L.fn("k160_cache_write")(((HD + 255) // 256,), (256,), A(Dc, self.Dkv, 128, pos, HD))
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
                    if dbg and l == DBGL:
                        self._dbg["pooled_rope"] = cp.asnumpy(self.Dcpool).copy()
                        self._dbg["ncomp"] = np.array([self._ncomp[l]])
                    L.fn("k160_row_write")(((HD + 255) // 256,), (256,), A(
                        Dc, self.Dcpool, 128 + self._ncomp[l], HD))
                    self._ncomp[l] += 1
            L.fn("k160_attn")((NH,), (128,), A(self.Dqvec, Dc, a["sink"], self.Do,
                                               NH, HD, 128, pos, HD ** -0.5, self._ncomp[l]))
            if dbg and l == DBGL:
                self._dbg["o_pre"] = cp.asnumpy(self.Do).copy()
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
            w, idx = R.route(torch.from_numpy(lg).unsqueeze(0), a["gate_bias"], a["tid2eid"],
                             torch.tensor([int(tok)]), c["topk"], c["route_scale"])
            ids = [int(e) for e in idx[0]]
            wg, wu, wd, tyg, tyd, miss = self._upload_experts(l, ids)
            self.Dpwt[...] = cp.asarray(w[0].numpy().astype(np.float32))
            K.gate_upT(tyg, wg, wu, FD, H, self.Dq, self.Ds, self.Da, self.Dpslot, self.Dptok, 6,
                       self.Dhe, limit=c["swiglu"])
            K.q8_into(self.Dhe, 6 * FD, self.Dq_he, self.Ds_he, self.Da_he)
            K.downT(tyd, wd, H, FD, self.Dq_he, self.Ds_he, self.Da_he, self.Dpslot, 6, self.Dparts)
            K.combineT(self.Dparts, self.Dpwt, self.Dptok, 6, H, 1, self.Dy)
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
        return torch.from_numpy(cp.asnumpy(self.Dlogits))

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
    ap.add_argument("--xs", type=float, default=28.0)
    a = ap.parse_args()
    ids = [int(v) for v in a.ids.split(",") if v.strip()]
    e = DevEngine(a.model, xstore_gb=a.xs)
    t0 = time.time()
    for step, tok in enumerate(ids[:a.max]):
        e.pos = step
        e.t_up = e.t_exp = 0.0
        t1 = time.time()
        lg = e.forward(tok)
        dt = time.time() - t1
        top = torch.topk(lg, 5)
        print("pos %d tok %d -> argmax %d top5 %s (%.2f s; upload %.2f)"
              % (step, tok, int(top.indices[0]), top.indices.tolist(), dt, e.t_up), flush=True)
    e.close()


if __name__ == "__main__":
    main()
