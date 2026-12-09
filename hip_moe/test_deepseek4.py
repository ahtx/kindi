"""DeepSeek-V4-Flash K160 token engine: GPU dense GEMMs + validated expert path + CPU mHC.

One token at a time. The dense attention/output matrices are uploaded as the GGUF's own
Q8_0/F16 bytes and run through the big-T gmv kernels (gemmT8B/gemmF16B/gemmKB); the routed
experts use the validated gate_upT/downT path (IQ2_XXS gate/up, Q2_K down, SwiGLU clamp 10);
the mHC mixes, per-head RMS, rope and (short-context) attention use the reference math.
The compressor/indexer are not needed for the first token (no compressed row exists yet).

Run: python hip_moe/test_deepseek4.py --ids 100
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import torch

from kindi_hip import install
install()
import cupy as cp

from hip_moe.moe import Kernels
from kindi import deepseek4_ref as R
from kindi import qwen4exp_quant as Q

torch.set_grad_enabled(False)


class Engine:
    def __init__(self, path):
        self.m = R.Model(path)
        self.W = self.m.W
        self.c = self.m.c
        self.K = Kernels()
        self.D = {}
        self.cache = {}
        self.pos = 0

    def dev(self, name):
        if name in self.D:
            return self.D[name]
        raw, ne, ty = self.W.raw(name)
        a = cp.asarray(np.frombuffer(raw, np.uint8))
        self.D[name] = (a, ne, ty)
        return self.D[name]

    def gmv(self, name, x, rows, cols, byte_off=0):
        w, ne, ty = self.dev(name)
        if byte_off:
            w = w[byte_off:]
        xf = cp.asarray(np.asarray(x, dtype=np.float32))
        y = cp.zeros(rows, cp.float32)
        if ty == 8:
            xq = cp.zeros(cols, cp.int8); xs = cp.zeros(cols // 32, cp.float32)
            xa = cp.zeros(cols // 32, cp.int32)
            self.K.q8_into(xf, cols, xq, xs, xa)
            self.K.gemmT8B(w, rows, cols, xq, xs, y, 1, rows)
        elif ty == 1:
            self.K.gemmF16B(w, rows, cols, xf, y, 1, rows)
        elif ty == 0:
            self.K.gemmT32B(w, rows, cols, xf, y, 1, rows)
        elif ty == 30:
            self.K.gemmBF16B(w, rows, cols, xf, y, 1, rows)
        else:
            xq = cp.zeros(cols, cp.int8); xs = cp.zeros(cols // 32, cp.float32)
            xa = cp.zeros(cols // 32, cp.int32)
            self.K.q8_into(xf, cols, xq, xs, xa)
            self.K.gemmKB(ty, w, rows, cols, xq, xs, xa, y, 1, rows)
        return torch.from_numpy(cp.asnumpy(y))

    def attn(self, l, x, pos):
        a = self.m._attrs(l)
        c = self.c
        hd, rd, H = c["head_dim"], c["qk_rope"], c["n_head"]
        eps = c["rms_eps"]
        p = "blk.%d." % l
        qr = self.gmv(p + "attn_q_a.weight", x, 1024, 4096)
        qr = R.rmsnorm(qr, a["q_norm"], eps)
        q = self.gmv(p + "attn_q_b.weight", qr, H * hd, 1024).reshape(H, hd)
        q = q * torch.rsqrt(q.square().mean(-1, keepdim=True) + eps)
        fc = self.m.fc_comp if a["ratio"] else self.m.fc_plain
        q = torch.cat([q[:, :hd - rd], R.apply_rope(q[:, hd - rd:], fc[pos])], dim=-1)
        kv = self.gmv(p + "attn_kv.weight", x, hd, 4096)
        kv = R.rmsnorm(kv, a["kv_norm"], eps)
        kv = torch.cat([kv[:hd - rd], R.apply_rope(kv[hd - rd:], fc[pos])], dim=-1)
        win = c["window"]
        if l not in self.cache:
            self.cache[l] = (torch.zeros(win + 4096, hd), [0],
                             R.CompressorState(a["ratio"], hd) if a["ratio"] else None)
        cache, nc, cs = self.cache[l]
        cache[pos % win] = kv
        n = min(pos + 1, win)
        idxs = [(pos - k) % win for k in range(n)] + [-1] * (win - n)
        idxs += [win + i for i in range(nc[0])]
        o = R.sparse_attn(q, cache, a["sink"], torch.tensor(idxs, dtype=torch.long), hd ** -0.5)
        o = torch.cat([o[:, :hd - rd], R.apply_rope(o[:, hd - rd:], fc[pos], inverse=True)], dim=-1)
        g, gr = c["o_groups"], c["o_lora"]
        gw = H * hd // g
        w, ne, ty = self.dev(p + "attn_output_a.weight")
        rb = Q.nbytes(ty, gw)
        oa = [self.gmv(p + "attn_output_a.weight", o.reshape(g, gw)[gi], gr, gw,
                       byte_off=gi * gr * rb) for gi in range(g)]
        return self.gmv(p + "attn_output_b.weight", torch.cat(oa), c["hidden"], gr * g)

    def ffn(self, l, x, tok):
        a = self.m._attrs(l)
        c = self.c
        p = "blk.%d." % l
        logits = x.unsqueeze(0) @ a["gate"].float().T
        w, idx = R.route(logits, a["gate_bias"], a["tid2eid"], torch.tensor([tok]),
                         c["topk"], c["route_scale"])
        ids = [int(e) for e in idx[0]]
        gbuf = bytearray(); ubuf = bytearray(); dbuf = bytearray()
        tyg = tyd = None
        for e in ids:
            for which, buf, ty_out in (("w1", gbuf, "g"), ("w3", ubuf, "u"), ("w2", dbuf, "d")):
                names = {"w1": "ffn_gate_exps", "w3": "ffn_up_exps", "w2": "ffn_down_exps"}
                ne, ty, off = self.W.t[p + names[which] + ".weight"]
                rb = Q.nbytes(ty, ne[0])
                b = self.W.g.data_start + off + rb * ne[1] * e
                buf += self.W._mm[b:b + rb * ne[1]]
                if ty_out == "g": tyg = ty
                elif ty_out == "u": assert ty == tyg
                else: tyd = ty
        K = self.K
        wg = cp.asarray(np.frombuffer(bytes(gbuf), np.uint8))
        wu = cp.asarray(np.frombuffer(bytes(ubuf), np.uint8))
        wd = cp.asarray(np.frombuffer(bytes(dbuf), np.uint8))
        n = c["hidden"]; fd = c["ff_exp"]; nt = c["topk"]
        xq = cp.zeros(n, cp.int8); xs = cp.zeros(n // 32, cp.float32); xa = cp.zeros(n // 32, cp.int32)
        K.q8_into(cp.asarray(x.numpy().astype(np.float32)), n, xq, xs, xa)
        pslot = cp.arange(nt, dtype=cp.int32); ptok = cp.zeros(nt, cp.int32)
        pwt = cp.asarray(w[0].numpy().astype(np.float32))
        he = cp.zeros(nt * fd, cp.float32); hq = cp.zeros(nt * fd, cp.int8)
        hs = cp.zeros(nt * fd // 32, cp.float32); ha = cp.zeros(nt * fd // 32, cp.int32)
        parts = cp.zeros(nt * n, cp.float32); y = cp.zeros(n, cp.float32)
        K.gate_upT(tyg, wg, wu, fd, n, xq, xs, xa, pslot, ptok, nt, he, limit=c["swiglu"])
        K.q8_into(he, nt * fd, hq, hs, ha)
        K.downT(tyd, wd, n, fd, hq, hs, ha, pslot, nt, parts)
        K.combineT(parts, pwt, ptok, nt, n, 1, y)
        # shared expert (silu clamp 10)
        sg = self.gmv(p + "ffn_gate_shexp.weight", x, fd, n)
        su = self.gmv(p + "ffn_up_shexp.weight", x, fd, n)
        sg = cp.asarray(sg); su = cp.asarray(su)
        K.silu_mul_clamp(sg, su, sg, fd, c["swiglu"])
        shq = cp.zeros(fd, cp.int8); shs = cp.zeros(fd // 32, cp.float32); sha = cp.zeros(fd // 32, cp.int32)
        K.q8_into(sg, fd, shq, shs, sha)
        wsd, ne, tyd2 = self.dev(p + "ffn_down_shexp.weight")
        sh = cp.zeros(n, cp.float32)
        if tyd2 == 8:
            K.gemmT8B(wsd, n, fd, shq, shs, sh, 1, n)
        elif tyd2 == 1:
            K.gemmF16B(wsd, n, fd, sg, sh, 1, n)
        else:
            K.gemmKB(tyd2, wsd, n, fd, shq, shs, sha, sh, 1, n)
        return torch.from_numpy(cp.asnumpy(y)).float() + torch.from_numpy(cp.asnumpy(sh))

    def forward(self, tok):
        c = self.c
        h = self.W.embed(tok).repeat(self.m.hc, 1)
        for l in range(c["n_layer"]):
            a = self.m._attrs(l)
            residual = h
            x, post, comb = R.hc_pre(h, a["hc_attn_fn"], a["hc_attn_scale"], a["hc_attn_base"],
                                     self.m.hc, c["rms_eps"], c["hc_eps"], c["sinkhorn"])
            x = R.rmsnorm(x, a["norm"], c["rms_eps"])
            x = self.attn(l, x, self.pos)
            h = R.hc_post(x, residual, post, comb, self.m.hc)
            residual = h
            x, post, comb = R.hc_pre(h, a["hc_ffn_fn"], a["hc_ffn_scale"], a["hc_ffn_base"],
                                     self.m.hc, c["rms_eps"], c["hc_eps"], c["sinkhorn"])
            x = R.rmsnorm(x, a["ffn_norm"], c["rms_eps"])
            x = self.ffn(l, x, tok)
            h = R.hc_post(x, residual, post, comb, self.m.hc)
            if l % 8 == 0:
                print("  L%02d |h| %.3f" % (l, float(h.norm())), flush=True)
        fn = self.W.dense("output_hc_fn.weight", torch.float32)
        fs = self.W.dense("output_hc_scale.weight", torch.float32)
        fb = self.W.dense("output_hc_base.weight", torch.float32)
        x = R.hc_head(h, fn, fs, fb, self.m.hc, c["rms_eps"], c["hc_eps"])
        x = R.rmsnorm(x, self.W.dense("output_norm.weight", torch.float32), c["rms_eps"])
        return self.gmv("output.weight", x, c["vocab"], c["hidden"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get(
        "KINDI_DSV4_MODEL",
        r"E:\DeepSeek-V4-Flash-0731-K160-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf"))
    ap.add_argument("--ids", default="100")
    ap.add_argument("--max", type=int, default=1)
    a = ap.parse_args()
    ids = [int(x) for x in a.ids.split(",") if x.strip()]
    e = Engine(a.model)
    t0 = time.time()
    for step, tok in enumerate(ids[:a.max]):
        e.pos = step
        lg = e.forward(tok)
        top = torch.topk(lg, 5)
        print("pos %d tok %d -> argmax %d top5 %s (%.1f s)" % (
            step, tok, int(top.indices[0]), top.indices.tolist(), time.time() - t0), flush=True)
    e.W.close()


if __name__ == "__main__":
    main()
