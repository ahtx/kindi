"""DeepSeek-V4 K160 MTP drafter (the 1.3 GB deepseek4-dspark file) on the CPU engine.

The file has no markov/selector/fc tensors: it is the DeepSeek-V3-style single MTP
block with the split eh_proj (`e_proj`, `h_proj`), i.e. exactly llama.cpp's
`graph_mtp`:

    x[j] = e_proj(rms(emb[token], enorm)) + h_proj(rms(h[j], hnorm)), j in [0,hc)
    x = HC-attn -> attention (raw SWA window + sink) -> HC-post -> HC-ffn -> 160-expert
        MoE (top6, sqrtsoftplus, SwiGLU clamp) + shared -> HC-post
    out = hc_head(x); logits = target output head(rms(out, mtp.norm))

The draft step at position p pairs token[p] with the target hidden h[p-1] and
predicts token[p+1] (llama.cpp process()/draft() shift). The MTP keeps its own
sliding-window KV cache, warmed by a `process` step over previously consumed tokens.

Validate: python hip_moe/dsv4_mtp.py --ids 100 --xs 28
"""
import argparse
import ctypes
import mmap
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "hip_moe"))

import numpy as np
import torch

from kindi import deepseek4_ref as R
from kindi import qwen4exp_quant as Q
from kindi.gguf import GGUF
from test_deepseek4_cpu import CpuModel, q8, pv

torch.set_grad_enabled(False)


class MapFile:
    """Read-only kernel32 mapping (stable address for the C kernels)."""
    def __init__(self, path):
        self.path = path
        self.size = os.path.getsize(path)
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateFileW.restype = ctypes.c_void_p
        k32.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32,
                                    ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
        k32.CreateFileMappingW.restype = ctypes.c_void_p
        k32.CreateFileMappingW.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
                                           ctypes.c_uint32, ctypes.c_uint32, ctypes.c_wchar_p]
        k32.MapViewOfFile.restype = ctypes.c_void_p
        k32.MapViewOfFile.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
                                      ctypes.c_uint32, ctypes.c_size_t]
        self.k32 = k32
        self.hf = k32.CreateFileW(path, 0x80000000, 1, None, 3, 0x80, None)
        self.hm = k32.CreateFileMappingW(self.hf, None, 2, 0, 0, None)
        self.base = k32.MapViewOfFile(self.hm, 4, 0, 0, 0)
        if not self.base:
            raise OSError("MapViewOfFile failed")

    def close(self):
        self.k32.UnmapViewOfFile(ctypes.c_void_p(self.base))
        self.k32.CloseHandle(ctypes.c_void_p(self.hm))
        self.k32.CloseHandle(ctypes.c_void_p(self.hf))


class MTPModel:
    def __init__(self, main, path, verbose=True):
        self.main = main
        self.lib = getattr(main, "lib", None) or main.plib
        self.M = MapFile(path)
        self.g = GGUF(path)
        self.T = {n: (tuple(int(v) for v in ne), int(ty), int(off)) for n, ne, ty, off in self.g.tensors}
        self.data_start = self.g.data_start
        self.pmm = mmap.mmap(os.open(path, os.O_RDONLY), 0, access=mmap.ACCESS_READ)
        c = main.c
        self.hc = getattr(main, "hc", int(c.get("hc", 4)))
        self.hidden = c["hidden"]
        self.win = c["window"]
        self.cache = torch.zeros(self.win, c["head_dim"])
        self.fc = getattr(main, "fc_plain", getattr(getattr(main, "m", None), "fc_plain", None))
        # small dense tensors (norms, scales, bias) straight from the file
        self.enorm = self._vec("mtp.0.enorm.weight")
        self.hnorm = self._vec("mtp.0.hnorm.weight")
        self.attn_norm = self._vec("mtp.0.attn_norm.weight")
        self.ffn_norm = self._vec("mtp.0.ffn_norm.weight")
        self.out_norm = self._vec("mtp.0.norm.weight")
        self.q_norm = self._vec("mtp.0.attn_q_a_norm.weight")
        self.kv_norm = self._vec("mtp.0.attn_kv_a_norm.weight")
        self.sink = self._vec("mtp.0.attn_sinks.weight")
        self.bias = self._vec("mtp.0.exp_probs_b.bias")
        self.hc_attn_scale = self._vec("mtp.0.hc_attn_scale.weight")
        self.hc_attn_base = self._vec("mtp.0.hc_attn_base.weight")
        self.hc_ffn_scale = self._vec("mtp.0.hc_ffn_scale.weight")
        self.hc_ffn_base = self._vec("mtp.0.hc_ffn_base.weight")
        self.hc_head_scale = self._vec("mtp.0.hc_head_scale.weight")
        self.hc_head_base = self._vec("mtp.0.hc_head_base.weight")
        self._qb = {}
        if verbose:
            print("mtp: %d tensors, %.2f GB, window %d, hc %d"
                  % (len(self.T), self.M.size / 1e9, self.win, self.hc), flush=True)

    # ---------------------------------------------------------------- tensors
    def _vec(self, name):
        ne, ty, off = self.T[name]
        n = int(np.prod(ne))
        nb = n * 4 if ty == 26 else Q.nbytes(ty, ne[0]) * (n // ne[0])
        raw = self.pmm[self.data_start + off: self.data_start + off + nb]
        x = Q.decode(ty, raw, n).astype(np.float32)
        return torch.from_numpy(x.copy())

    def q8c(self, x):
        x32 = np.ascontiguousarray(x.detach().cpu().numpy() if torch.is_tensor(x) else x, np.float32)
        n = x32.size
        if n not in self._qb:
            self._qb[n] = (np.empty(n, np.int8), np.empty(n // 32, np.float32))
        q, sc = self._qb[n]
        self.lib.dsv4_q8_rows(pv(x32), 1, n, pv(q), pv(sc))
        return q, sc

    def mv(self, name, x, eid=None, off=0, rows=None, cols=None):
        ne, ty, toff = self.T[name]
        n2 = int(ne[2]) if len(ne) > 2 else 1
        rows = int(rows if rows is not None else ne[1])
        cols = int(cols if cols is not None else ne[0])
        ptr = self.M.base + self.data_start + toff + off
        if eid is not None:
            ptr += Q.nbytes(ty, cols) * rows * int(eid)
        x32 = np.ascontiguousarray(x.detach().cpu().numpy() if torch.is_tensor(x) else x, np.float32)
        y = np.zeros(rows, np.float32)
        if ty in (8, 10, 16):
            xq, xs = self.q8c(x32)
            self.lib.dsv4_mv(ty, ctypes.c_void_p(ptr), rows, cols, pv(xq), pv(xs), None, pv(y))
        else:
            self.lib.dsv4_mv(ty, ctypes.c_void_p(ptr), rows, cols, None, None, pv(x32), pv(y))
        return torch.from_numpy(y)

    def cmv(self, ty, ptr, rows, cols, xq, xs):
        y = np.zeros(rows, np.float32)
        self.lib.dsv4_mv(ty, ctypes.c_void_p(ptr), rows, cols, pv(xq), pv(xs), None, pv(y))
        return torch.from_numpy(y)

    # ------------------------------------------------------------------- math
    def _hc_pre(self, x, which):
        c = self.main.c
        flat = x.reshape(-1).float()
        rsqrt = torch.rsqrt(flat.square().mean() + c["rms_eps"])
        p = "mtp.0.hc_%s_" % which
        mixes = self.mv(p + "fn.weight", flat) * rsqrt
        pre, post, comb = R.hc_split_sinkhorn(
            mixes, getattr(self, "hc_%s_scale" % which), getattr(self, "hc_%s_base" % which),
            self.hc, c["sinkhorn"], c["hc_eps"])
        return (pre.unsqueeze(-1) * x.float()).sum(0), post, comb

    def _attention(self, x, pos):
        c = self.main.c
        hd, rd, H = c["head_dim"], c["qk_rope"], c["n_head"]
        eps = c["rms_eps"]
        qr = R.rmsnorm(self.mv("mtp.0.attn_q_a.weight", x), self.q_norm, eps)
        q = self.mv("mtp.0.attn_q_b.weight", qr).reshape(H, hd)
        q = q * torch.rsqrt(q.square().mean(-1, keepdim=True) + eps)
        q = torch.cat([q[:, :hd - rd], R.apply_rope(q[:, hd - rd:], self.fc[pos])], dim=-1)
        kv = R.rmsnorm(self.mv("mtp.0.attn_kv.weight", x), self.kv_norm, eps)
        kv = torch.cat([kv[:hd - rd], R.apply_rope(kv[hd - rd:], self.fc[pos])], dim=-1)
        self.cache[pos % self.win] = kv
        n = min(pos + 1, self.win)
        idxs = [(pos - k) % self.win for k in range(n)] + [-1] * (self.win - n)
        o = CpuModel.sparse_attn_fast(q, self.cache, self.sink,
                                      torch.tensor(idxs, dtype=torch.long), hd ** -0.5)
        o = torch.cat([o[:, :hd - rd], R.apply_rope(o[:, hd - rd:], self.fc[pos], inverse=True)], dim=-1)
        g, gr = c["o_groups"], c["o_lora"]
        gw = H * hd // g
        wne, wty, _ = self.T["mtp.0.attn_output_a.weight"]
        rb = Q.nbytes(wty, gw)
        oa = [self.mv("mtp.0.attn_output_a.weight", o.reshape(g, gw)[gi],
                      off=gi * gr * rb, rows=gr, cols=gw) for gi in range(g)]
        return self.mv("mtp.0.attn_output_b.weight", torch.cat(oa))

    def _ffn(self, x, tok):
        c = self.main.c
        p = "mtp.0."
        n, fd, nt = c["hidden"], c["ff_exp"], c["topk"]
        logits = self.mv(p + "ffn_gate_inp.weight", x)
        w, idx = R.route(logits.unsqueeze(0), self.bias, None, torch.tensor([tok]),
                         nt, c["route_scale"])
        ids = [int(e) for e in idx[0]]
        tyg = self.T[p + "ffn_gate_exps.weight"][1]
        tyd = self.T[p + "ffn_down_exps.weight"][1]
        xq, xs = self.q8c(x)
        y = torch.zeros(n)
        for k in range(nt):
            g_ = self.mv(p + "ffn_gate_exps.weight", x, eid=ids[k], rows=fd, cols=n)
            u_ = self.mv(p + "ffn_up_exps.weight", x, eid=ids[k], rows=fd, cols=n)
            he = R.swiglu(g_, u_, c["swiglu"])
            y = y + float(w[0, k]) * self.mv(p + "ffn_down_exps.weight", he, eid=ids[k], rows=n, cols=fd)
        gs = self.mv(p + "ffn_gate_shexp.weight", x)
        us = self.mv(p + "ffn_up_shexp.weight", x)
        y = y + self.mv(p + "ffn_down_shexp.weight", R.swiglu(gs, us, c["swiglu"]))
        return y

    def forward(self, tok, pos, h):
        """One MTP step: token pos paired with target hidden h (hc x hidden)."""
        c = self.main.c
        eps = c["rms_eps"]
        e = R.rmsnorm(self.main.W.embed(int(tok)), self.enorm, eps)
        x = torch.zeros(self.hc, c["hidden"])
        ep = self.mv("mtp.0.e_proj.weight", e)
        for j in range(self.hc):
            hn = R.rmsnorm(h[j].float(), self.hnorm, eps)
            x[j] = ep + self.mv("mtp.0.h_proj.weight", hn)
        residual = x
        cur, post, comb = self._hc_pre(x, "attn")
        cur = R.rmsnorm(cur, self.attn_norm, eps)
        cur = self._attention(cur, pos)
        x = R.hc_post(cur, residual, post, comb, self.hc)
        residual = x
        cur, post, comb = self._hc_pre(x, "ffn")
        cur = R.rmsnorm(cur, self.ffn_norm, eps)
        cur = self._ffn(cur, int(tok))
        x = R.hc_post(cur, residual, post, comb, self.hc)
        flat = x.reshape(-1).float()
        rsqrt = torch.rsqrt(flat.square().mean() + eps)
        mixes = self.mv("mtp.0.hc_head_fn.weight", flat) * rsqrt
        pre = torch.sigmoid(mixes * self.hc_head_scale[0] + self.hc_head_base) + c["hc_eps"]
        out = (pre.unsqueeze(-1) * x.float()).sum(0)
        out = R.rmsnorm(out, self.out_norm, eps)
        return self.main.mv("output.weight", out), x

    def close(self):
        self.M.close()
        self.pmm.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get(
        "KINDI_DSV4_MODEL",
        r"E:\DeepSeek-V4-Flash-0731-K160-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf"))
    ap.add_argument("--mtp", default=os.environ.get(
        "KINDI_DSV4_MTP",
        r"E:\DeepSeek-V4-Flash-0731-K160-REAP-MTP-IQ2XXS-w2Q2K-AttnQ8-SExpQ8-ROCm.gguf"))
    ap.add_argument("--ids", default="100")
    ap.add_argument("--xs", type=float, default=28.0)
    ap.add_argument("--logits", default="")
    a = ap.parse_args()
    ids = [int(x) for x in a.ids.split(",") if x.strip()]

    main_m = CpuModel(a.model, xstore_gb=a.xs)
    mtp = MTPModel(main_m, a.mtp)

    t0 = time.time()
    # target: token 0 -> h0, sampled token 1
    main_m.pos = 0
    lg0 = main_m.forward([ids[0]])
    h0 = main_m.last_h.clone()
    top0 = torch.topk(lg0, 5)
    tok1 = int(top0.indices[0])
    print("target pos0 tok %d -> argmax %d top5 %s (%.1f s)" % (
        ids[0], tok1, top0.indices.tolist(), time.time() - t0), flush=True)

    # MTP warm step at pos 0 (llama.cpp process(): token 0 paired with zero h)
    t1 = time.time()
    mtp.forward(ids[0], 0, torch.zeros(main_m.hc, main_m.c["hidden"]))
    t_warm = time.time() - t1

    # target pos 1 with tok1 -> target's token at pos 2
    main_m.pos = 1
    lg1 = main_m.forward([tok1])
    top1 = torch.topk(lg1, 5)
    t_tgt = time.time() - t1
    print("target pos1 tok %d -> argmax %d top5 %s (%.1f s)" % (
        tok1, int(top1.indices[0]), top1.indices.tolist(), t_tgt), flush=True)

    # MTP draft at pos 1: token tok1 + h0 -> predicted token at pos 2
    t2 = time.time()
    lg2, _ = mtp.forward(tok1, 1, h0)
    top2 = torch.topk(lg2, 5)
    t_draft = time.time() - t2
    same = int(top2.indices[0]) == int(top1.indices[0])
    print("MTP    pos1 tok %d -> argmax %d top5 %s (%.2f s)  match %s" % (
        tok1, int(top2.indices[0]), top2.indices.tolist(), t_draft, same), flush=True)
    print("warm %.2f s, target1 %.2f s, draft %.2f s" % (t_warm, t_tgt, t_draft), flush=True)
    if a.logits:
        np.savez(a.logits, target=lg0.numpy(), target1=lg1.numpy(), mtp=lg2.numpy())
    if main_m.xs is not None:
        main_m.xs.close()
    mtp.close()
    main_m.W.close()


if __name__ == "__main__":
    main()
