"""DeepSeek-V4-Flash K160 CPU-first engine: int8 kernels + 36 GB xstore resident plan.

- the dense Q8/F16 matmuls and the IQ2_XXS/Q2_K experts run through kindi/dsv4_cpu.c
  (integer dots on the stored blocks, no weight dequantisation);
- the experts come from the xstore 36 GB resident cache (`xs_acquire`), so only the
  active 6/160 per layer are touched and the 57.46 GB file is never resident;
- mHC, rope, per-head RMS, the sink and the (short-context) attention stay in the
  reference torch math.

Run: python hip_moe/test_deepseek4_cpu.py --ids 100
"""
import argparse
import ctypes
import mmap
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import torch

from kindi import deepseek4_ref as R
from kindi import qwen4exp_quant as Q
from kindi.gguf import GGUF

torch.set_grad_enabled(False)
TEMP = os.environ.get("TEMP", ".")
GCC = os.environ.get("KINDI_GCC", r"C:\Strawberry\c\bin\gcc.exe")
os.add_dll_directory(r"C:\Strawberry\c\bin")


def build_cpu():
    dll = os.path.join(TEMP, "opencode", "dsv4_cpu.dll")
    src = os.path.join(ROOT, "kindi", "dsv4_cpu.c")
    if not os.path.exists(dll) or os.path.getmtime(src) > os.path.getmtime(dll):
        subprocess.check_call([GCC, "-O3", "-march=native", "-fopenmp", "-shared", "-static-libgcc",
                               "-Wl,--export-all-symbols", "-o", dll, src, "-I", os.path.join(ROOT, "kindi")])
    return dll


def build_xstore():
    dll = os.path.join(TEMP, "opencode", "xstore.dll")
    src = os.path.join(ROOT, "kindi", "xstore.c")
    if not os.path.exists(dll) or os.path.getmtime(src) > os.path.getmtime(dll):
        subprocess.check_call([GCC, "-O3", "-std=c11", "-shared", "-static", "-static-libgcc",
                               "-Wl,--export-all-symbols", "-o", dll, src, "-I", os.path.join(ROOT, "kindi")])
    return dll


def q8(x):
    b = np.asarray(x, np.float32).reshape(-1, 32)
    amax = np.abs(b).max(1)
    dx = (amax / 127.0).astype(np.float32)
    q = np.rint(b / np.maximum(dx, 1e-30)[:, None]).astype(np.int32)
    q = np.clip(q, -127, 127).astype(np.int8)
    return q.reshape(-1), dx


def pv(a):
    return a.ctypes.data_as(ctypes.c_void_p)


class XStore:
    def __init__(self, W, budget_gb):
        self.lib = ctypes.CDLL(build_xstore())
        L = self.lib
        L.xs_add_file.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_char_p]
        L.xs_add_file.restype = ctypes.c_int
        L.xs_add_layer.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                   ctypes.c_int64, ctypes.c_int64]
        L.xs_add_layer.restype = ctypes.c_int
        L.xs_start.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_long]
        L.xs_start.restype = ctypes.c_int
        L.xs_acquire.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
                                 ctypes.POINTER(ctypes.c_void_p)]
        L.xs_release.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        L.xs_prefetch.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        L.xs_prefetch.restype = ctypes.c_int
        L.xs_stats.argtypes = [ctypes.POINTER(ctypes.c_longlong), ctypes.POINTER(ctypes.c_double)]
        self.W = W
        self.size = os.path.getsize(W.path)
        self.layers = []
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
        self.hf = k32.CreateFileW(W.path, 0x80000000, 1, None, 3, 0x80, None)
        self.hm = k32.CreateFileMappingW(self.hf, None, 2, 0, 0, None)
        self.base = k32.MapViewOfFile(self.hm, 4, 0, 0, 0)
        if not self.base:
            raise OSError("MapViewOfFile failed")
        if L.xs_add_file(ctypes.c_void_p(self.base), self.size, W.path.encode()) != 0:
            raise RuntimeError("xs_add_file")
        for l in range(W.cfg["n_layer"]):
            p = "blk.%d." % l
            gne, gty, goff = W.t[p + "ffn_gate_exps.weight"]
            une, uty, uoff = W.t[p + "ffn_up_exps.weight"]
            dne, dty, doff = W.t[p + "ffn_down_exps.weight"]
            gb = Q.nbytes(gty, gne[0]) * gne[1]
            db = Q.nbytes(dty, dne[0]) * dne[1]
            self.layers.append((self.base + W.g.data_start + goff,
                                self.base + W.g.data_start + uoff,
                                self.base + W.g.data_start + doff, gb, db))
            assert L.xs_add_layer(int(gne[2]), ctypes.c_void_p(self.base + W.g.data_start + goff),
                                  ctypes.c_void_p(self.base + W.g.data_start + uoff),
                                  ctypes.c_void_p(self.base + W.g.data_start + doff), gb, db) == l
        # mapped mode: no arena at all, experts are read straight from the file
        # mapping and the OS page cache decides what stays in RAM (Strata-style)
        self.mapped = budget_gb <= 0
        if self.mapped:
            print("xstore: mapped mode (OS page cache, no arena)", flush=True)
            self.ids = (ctypes.c_int * 6)()
            self.ptrs = (ctypes.c_void_p * 18)()
            self._ncap = 6
            return
        # 8 I/O threads: the slot-release race is fixed (drop_slot at pend == 0),
        # so concurrent reads no longer corrupt; one thread is the safe fallback.
        n = L.xs_start(float(budget_gb) * 1e9, int(os.environ.get("KINDI_XS_THREADS", "8")), 1 << 20)
        if n < 1:
            raise RuntimeError("xs_start %d" % n)
        print("xstore: %d experts resident budget (%.0f GB)" % (n, budget_gb), flush=True)
        self.ids = (ctypes.c_int * 6)()
        self.ptrs = (ctypes.c_void_p * 18)()
        self._ncap = 6

    def _reserve(self, n):
        if n > self._ncap:
            self.ids = (ctypes.c_int * n)()
            self.ptrs = (ctypes.c_void_p * (3 * n))()
            self._ncap = n

    def acquire(self, l, ids):
        n = len(ids)
        self._n = n
        if self.mapped:
            g, u, d, gb, db = self.layers[l]
            p = []
            for e in ids:
                p += [g + gb * e, u + gb * e, d + db * e]
            return p, 0
        self._reserve(n)
        for i, e in enumerate(ids):
            self.ids[i] = int(e)
        miss = self.lib.xs_acquire(l, n, self.ids,
                                   ctypes.cast(self.ptrs, ctypes.POINTER(ctypes.c_void_p)))
        return [int(self.ptrs[i]) for i in range(3 * n)], miss

    def release(self, l):
        if self.mapped:
            return
        self.lib.xs_release(l, self._n, self.ids)

    def prefetch(self, l, ids):
        """start background reads for a predicted route (previous token's ids for this layer)"""
        if self.mapped:
            return 0
        n = len(ids)
        self._reserve(n)
        buf = (ctypes.c_int * n)(*[int(e) for e in ids])
        return self.lib.xs_prefetch(l, n, buf)

    def stats(self):
        st = (ctypes.c_longlong * 16)(); sec = (ctypes.c_double * 2)()
        self.lib.xs_stats(st, sec)
        return list(st), list(sec)

    def close(self):
        self.k32.UnmapViewOfFile(ctypes.c_void_p(self.base))
        self.k32.CloseHandle(ctypes.c_void_p(self.hm))
        self.k32.CloseHandle(ctypes.c_void_p(self.hf))


class CpuModel(R.Model):
    def __init__(self, path, xstore_gb=36.0, use_xstore=True, verbose=True):
        super().__init__(path, verbose)
        self.lib = ctypes.CDLL(build_cpu())
        self.lib.dsv4_mv.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                     ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        self._small = {}
        self._qb = {}
        self.lid = {}
        self.xs = XStore(self.W, xstore_gb) if use_xstore else None

    def q8c(self, x):
        """C quantiser (per-32 amax/127) into reusable buffers; identical to q8()."""
        x32 = np.ascontiguousarray(x.detach().cpu().numpy() if torch.is_tensor(x) else x, np.float32)
        n = x32.size
        if n not in self._qb:
            self._qb[n] = (np.empty(n, np.int8), np.empty(n // 32, np.float32))
        q, sc = self._qb[n]
        self.lib.dsv4_q8_rows(pv(x32), 1, n, pv(q), pv(sc))
        return q, sc

    def _attrs(self, l):
        if l in self._small:
            return self._small[l]
        p = "blk.%d." % l
        W = self.W
        f32 = torch.float32
        a = dict(
            q_norm=W.dense(p + "attn_q_a_norm.weight", f32), kv_norm=W.dense(p + "attn_kv_a_norm.weight", f32),
            sink=W.dense(p + "attn_sinks.weight", f32), norm=W.dense(p + "attn_norm.weight", f32),
            ffn_norm=W.dense(p + "ffn_norm.weight", f32),
            hc_attn_fn=W.dense(p + "hc_attn_fn.weight", f32), hc_attn_scale=W.dense(p + "hc_attn_scale.weight", f32),
            hc_attn_base=W.dense(p + "hc_attn_base.weight", f32),
            hc_ffn_fn=W.dense(p + "hc_ffn_fn.weight", f32), hc_ffn_scale=W.dense(p + "hc_ffn_scale.weight", f32),
            hc_ffn_base=W.dense(p + "hc_ffn_base.weight", f32),
            ratio=self.c["ratios"][l])
        if l < self.c["hash_layers"]:
            a["tid2eid"] = W.dense(p + "ffn_gate_tid2eid.weight")
            a["gate_bias"] = None
        else:
            a["tid2eid"] = None
            a["gate_bias"] = W.dense(p + "exp_probs_b.bias", f32)
        if a["ratio"]:
            a["c_ape"] = W.dense(p + "attn_compressor_ape.weight", f32)
            a["c_norm"] = W.dense(p + "attn_compressor_norm.weight", f32)
        if a["ratio"] == 4 and self.c.get("indexer_top_k"):
            a["lid_ape"] = W.dense(p + "indexer_compressor_ape.weight", f32)
            a["lid_norm"] = W.dense(p + "indexer_compressor_norm.weight", f32)
        self._small[l] = a
        return a

    def mv(self, name, x, off=0, rows=None, cols=None):
        # zero-copy: point straight into the read-only model mapping (no W.raw bytes copy)
        ne, ty, toff = self.W.t[name]
        rows = int(rows if rows is not None else ne[1])
        cols = int(cols if cols is not None else ne[0])
        ptr = self.xs.base + self.W.g.data_start + toff + off
        x32 = np.asarray(x.detach().cpu().numpy() if torch.is_tensor(x) else x, np.float32)
        y = np.zeros(rows, np.float32)
        if ty in (8, 10, 16):
            xq, xs = self.q8c(x32)
            self.lib.dsv4_mv(ty, ctypes.c_void_p(ptr), rows, cols, pv(xq), pv(xs), None, pv(y))
        else:
            self.lib.dsv4_mv(ty, ctypes.c_void_p(ptr), rows, cols, None, None, pv(x32), pv(y))
        return torch.from_numpy(y)

    @staticmethod
    def sparse_attn_fast(q, kv, sink, idxs, scale):
        # numpy BLAS: torch's CPU GEMM is ~100x slower than numpy here (small M)
        qn = q.detach().numpy()
        kn = kv.detach().numpy()
        sn = sink.detach().numpy()
        ix = idxs.numpy()
        valid = ix >= 0
        g = kn[np.maximum(ix, 0)]
        s = (qn @ g.T) * scale
        s[:, ~valid] = -np.inf
        mx = s.max(1, keepdims=True)
        mx[~np.isfinite(mx)] = 0.0
        e = np.exp(s - mx)
        e[:, ~valid] = 0.0
        den = e.sum(1, keepdims=True) + np.exp(sn[:, None] - mx)
        return torch.from_numpy((e @ g) / den)

    def cmv(self, ty, ptr, rows, cols, xq, xs):
        y = np.zeros(rows, np.float32)
        self.lib.dsv4_mv(ty, ptr, rows, cols, pv(xq), pv(xs), None, pv(y))
        return torch.from_numpy(y)

    def _attention(self, x, a, l, pos, cache, cs, n_comp):
        c = self.c
        hd, rd, H = c["head_dim"], c["qk_rope"], c["n_head"]
        eps = c["rms_eps"]
        p = "blk.%d." % l
        qr = R.rmsnorm(self.mv(p + "attn_q_a.weight", x), a["q_norm"], eps)
        q = self.mv(p + "attn_q_b.weight", qr).reshape(H, hd)
        q = q * torch.rsqrt(q.square().mean(-1, keepdim=True) + eps)
        fc = self.fc_comp if a["ratio"] else self.fc_plain
        q = torch.cat([q[:, :hd - rd], R.apply_rope(q[:, hd - rd:], fc[pos])], dim=-1)
        kv = R.rmsnorm(self.mv(p + "attn_kv.weight", x), a["kv_norm"], eps)
        kv = torch.cat([kv[:hd - rd], R.apply_rope(kv[hd - rd:], fc[pos])], dim=-1)
        win = c["window"]
        cache[pos % win] = kv
        if a["ratio"]:
            ck = self.mv(p + "attn_compressor_kv.weight", x)
            csc = self.mv(p + "attn_compressor_gate.weight", x)
            pooled = R.compress_step(cs, ck, csc, a["c_ape"], pos)
            if pooled is not None:
                pooled = R.rmsnorm(pooled, a["c_norm"], eps)
                pooled = torch.cat([pooled[:hd - rd],
                                    R.apply_rope(pooled[hd - rd:], fc[pos + 1 - a["ratio"]])], dim=-1)
                cache[win + n_comp[0]] = pooled
                n_comp[0] += 1
        n = min(pos + 1, win)
        idxs = [(pos - k) % win for k in range(n)] + [-1] * (win - n)
        if a["ratio"] == 4 and c.get("indexer_top_k"):
            # lightning indexer (CPU reference): its own ratio-4 compressor at 128 dims,
            # then sum_h relu(q_h . k) * w_h and top-k over the compressed slots.
            lid = self.lid.get(l)
            if lid is None:
                lid = self.lid[l] = dict(cs=R.CompressorState(4, 128), keys=[])
            lkv = self.mv(p + "indexer_compressor_kv.weight", x)
            lsc = self.mv(p + "indexer_compressor_gate.weight", x)
            lp = R.compress_step(lid["cs"], lkv, lsc, a["lid_ape"], pos)
            if lp is not None:
                lp = R.rmsnorm(lp, a["lid_norm"], eps)
                lp = torch.cat([lp[:64], R.apply_rope(lp[64:], fc[pos + 1 - 4])], dim=-1)
                lid["keys"].append(lp)
            nk = len(lid["keys"])
            if nk > c["indexer_top_k"]:
                Kk = torch.stack(lid["keys"])                       # [nk, 128]
                ql = self.mv(p + "indexer.attn_q_b.weight", qr).reshape(c["indexer_head"], 128)
                ql = torch.cat([ql[:, :64], R.apply_rope(ql[:, 64:], fc[pos])], dim=-1)
                wl = self.mv(p + "indexer.proj.weight", x) / (128.0 * c["indexer_head"]) ** 0.5
                sc = torch.relu(ql @ Kk.T).mul(wl[:, None]).sum(0)  # [nk]
                sel = torch.topk(sc, c["indexer_top_k"]).indices.sort().values
                idxs += [win + int(j) for j in sel]
            else:
                idxs += [win + i for i in range(nk)]
        else:
            idxs += [win + i for i in range(n_comp[0])]
        o = self.sparse_attn_fast(q, cache, a["sink"], torch.tensor(idxs, dtype=torch.long), hd ** -0.5)
        o = torch.cat([o[:, :hd - rd], R.apply_rope(o[:, hd - rd:], fc[pos], inverse=True)], dim=-1)
        g, gr = c["o_groups"], c["o_lora"]
        gw = H * hd // g
        wne, wty, _ = self.W.t[p + "attn_output_a.weight"]
        rb = Q.nbytes(wty, gw)
        oa = [self.mv(p + "attn_output_a.weight", o.reshape(g, gw)[gi], off=gi * gr * rb, rows=gr, cols=gw)
              for gi in range(g)]
        return self.mv(p + "attn_output_b.weight", torch.cat(oa))

    def _ffn(self, x, a, l, tok):
        c = self.c
        p = "blk.%d." % l
        n, fd, nt = c["hidden"], c["ff_exp"], c["topk"]
        logits = self.mv(p + "ffn_gate_inp.weight", x)
        w, idx = R.route(logits.unsqueeze(0), a["gate_bias"], a["tid2eid"], torch.tensor([tok]),
                         nt, c["route_scale"])
        ids = [int(e) for e in idx[0]]
        tyg = self.W.t[p + "ffn_gate_exps.weight"][1]
        tyd = self.W.t[p + "ffn_down_exps.weight"][1]
        xq, xs = self.q8c(x)
        y = torch.zeros(n)
        if self.xs is not None:
            ptrs, miss = self.xs.acquire(l, ids)
        else:
            ptrs = None
        for k in range(nt):
            if ptrs is not None:
                gp, up, dp = ptrs[3 * k], ptrs[3 * k + 1], ptrs[3 * k + 2]
            else:
                gp, up, dp = self._expert_ptr(l, k, ids[k])
            g_ = self.cmv(tyg, gp, fd, n, xq, xs)
            u_ = self.cmv(tyg, up, fd, n, xq, xs)
            he = R.swiglu(g_, u_, c["swiglu"])
            hq, hs = self.q8c(he)
            part = self.cmv(tyd, dp, n, fd, hq, hs)
            y = y + float(w[0, k]) * part
        if self.xs is not None:
            self.xs.release(l)
        gs = self.mv(p + "ffn_gate_shexp.weight", x)
        us = self.mv(p + "ffn_up_shexp.weight", x)
        sh = R.swiglu(gs, us, c["swiglu"])
        y = y + self.mv(p + "ffn_down_shexp.weight", sh)
        return y

    def _expert_ptr(self, l, k, e):
        raise RuntimeError("no xstore: use --xs 36")

    def forward(self, ids):
        c = self.c
        h = self.W.embed(int(ids[0])).repeat(self.hc, 1)
        for l in range(c["n_layer"]):
            a = self._attrs(l)
            residual = h
            x, post, comb = R.hc_pre(h, a["hc_attn_fn"], a["hc_attn_scale"], a["hc_attn_base"],
                                     self.hc, c["rms_eps"], c["hc_eps"], c["sinkhorn"])
            x = R.rmsnorm(x, a["norm"], c["rms_eps"])
            if l not in self.caches:
                cap = (self.maxpos // a["ratio"] + 16) if a["ratio"] else 0
                self.caches[l] = (torch.zeros(c["window"] + cap, c["head_dim"]),
                                  R.CompressorState(a["ratio"], c["head_dim"]) if a["ratio"] else None, [0])
            cache, cs, nc = self.caches[l]
            x = self._attention(x, a, l, self.pos, cache, cs, nc)
            h = R.hc_post(x, residual, post, comb, self.hc)
            residual = h
            x, post, comb = R.hc_pre(h, a["hc_ffn_fn"], a["hc_ffn_scale"], a["hc_ffn_base"],
                                     self.hc, c["rms_eps"], c["hc_eps"], c["sinkhorn"])
            x = R.rmsnorm(x, a["ffn_norm"], c["rms_eps"])
            x = self._ffn(x, a, l, int(ids[0]))
            h = R.hc_post(x, residual, post, comb, self.hc)
            if l % 8 == 0:
                print("  L%02d |h| %.3f" % (l, float(h.norm())), flush=True)
        self.last_h = h
        fn = self.W.dense("output_hc_fn.weight", torch.float32)
        fs = self.W.dense("output_hc_scale.weight", torch.float32)
        fb = self.W.dense("output_hc_base.weight", torch.float32)
        x = R.hc_head(h, fn, fs, fb, self.hc, c["rms_eps"], c["hc_eps"])
        x = R.rmsnorm(x, self.W.dense("output_norm.weight", torch.float32), c["rms_eps"])
        return self.mv("output.weight", x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get(
        "KINDI_DSV4_MODEL",
        r"E:\DeepSeek-V4-Flash-0731-K160-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf"))
    ap.add_argument("--ids", default="100")
    ap.add_argument("--max", type=int, default=1)
    ap.add_argument("--xs", type=float, default=28.0)
    a = ap.parse_args()
    ids = [int(x) for x in a.ids.split(",") if x.strip()]
    m = CpuModel(a.model, xstore_gb=a.xs)
    t0 = time.time()
    for step, tok in enumerate(ids[:a.max]):
        m.pos = step
        lg = m.forward([tok])
        top = torch.topk(lg, 5)
        print("pos %d tok %d -> argmax %d top5 %s (%.1f s)" % (
            step, tok, int(top.indices[0]), top.indices.tolist(), time.time() - t0), flush=True)
        if m.xs is not None:
            st, sec = m.xs.stats()
            print("xstore miss %d bytes %.0f MB resident %d fallbacks %d rfail %d" % (
                st[3], st[11] / 1e6, st[15], st[5], st[10]), flush=True)
    if m.xs is not None:
        m.xs.close()
    m.W.close()


if __name__ == "__main__":
    main()
