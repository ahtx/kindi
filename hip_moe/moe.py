"""Loader for the HIP MoE kernels. CuPy RawModule only: no CUDA transpiler, no compat shim.

The kernels keep the GGUF's own formats (Q8_0 / Q4_K / Q6_K) and decode fp16 scales by integer
arithmetic. The 27B's substrate (kindi/spec.py's RawModule path, tc_hip.cu) is the reference.
"""
import os
_LAUNCHES = 0
_LAUNCH_COUNT = os.environ.get("KINDI_LAUNCH_COUNT") == "1"

import numpy as np

from . import fence

HERE = os.path.dirname(os.path.abspath(__file__))


class Kernels(object):
    def __init__(self, source="moe_mv.cu"):
        import cupy as cp
        self.cp = cp
        code = open(os.path.join(HERE, source), encoding="utf-8").read()
        grids = os.path.join(HERE, "moe_iq_grids.h")
        if os.path.exists(grids):
            code = open(grids, encoding="utf-8").read() + "\n" + code
        self.mod = cp.RawModule(code=code, options=("-std=c++17",))
        self._fn = {}

    def _pin(self, nbytes):
        """page-locked host staging buffer (grown on demand)."""
        from kindi_hip.rocm import get_runtime
        import ctypes
        rt = get_runtime(); h = rt.hip
        buf = getattr(self, "_pbuf", None)
        if buf is not None and buf[1] >= nbytes:
            return buf
        if buf is not None:
            h.hipHostFree(ctypes.c_void_p(buf[0]))
        ptr = ctypes.c_void_p()
        rt.check(h.hipHostMalloc(ctypes.byref(ptr), ctypes.c_size_t(nbytes), 0), "hipHostMalloc")
        self._pbuf = (ptr.value, nbytes)
        return self._pbuf

    def upload_pinned(self, src, dst, offset):
        """src (numpy bytes) -> dst[offset:offset+len] by pinned staging + an async H2D copy."""
        import ctypes
        from kindi_hip.rocm import get_runtime, HIP_MEMCPY_HOST_TO_DEVICE
        rt = get_runtime(); h = rt.hip
        n = src.nbytes
        ptr, _ = self._pin(n)
        ctypes.memmove(ctypes.c_void_p(ptr), src.ctypes.data, n)
        d = getattr(dst, "data", None)
        dp = int(d.ptr) if d is not None and hasattr(d, "ptr") else int(dst.ctypes.data)
        h.hipMemcpyAsync(ctypes.c_void_p(dp + offset), ctypes.c_void_p(ptr),
                         ctypes.c_size_t(n), HIP_MEMCPY_HOST_TO_DEVICE, ctypes.c_void_p(0))
        rt.check(h.hipStreamSynchronize(ctypes.c_void_p(0)), "hipStreamSynchronize")

    def fn(self, name):
        global _LAUNCHES
        if _LAUNCH_COUNT:
            _LAUNCHES += 1
        if name not in self._fn:
            self._fn[name] = self.mod.get_function(name)
        return self._fn[name]

    def mv8(self, w, rows, cols, x, y):
        """y[rows] = W_q8[rows, cols] @ x[cols], one warp per row."""
        self.fn("k_moe_mv8")((int(rows),), (32,), (w, np.int32(rows), np.int32(cols), x, y))

    def q8(self, x, n):
        """quantize x[n] per 32 values: int8 q, per-block scale dx, per-block sum of q."""
        nb = int(n) // 32
        xq = self.cp.empty(nb * 32, dtype=self.cp.int8)
        xs = self.cp.empty(nb, dtype=self.cp.float32)
        xa = self.cp.empty(nb, dtype=self.cp.int32)
        self.fn("k_moe_q8")((nb,), (32,), (x, np.int32(n), xq, xs, xa))
        return xq, xs, xa

    def mv4k(self, ty, w, rows, cols, xq, xs, xa, y):
        """y[rows] = W[rows, cols] @ x by integer dot (Q8_0 / K-quants / MXFP4)."""
        fence.matrix(w, ty, rows, cols, "mv4k W")
        fence.need(xq, 0, cols, "mv4k xq"); fence.need(xs, 0, 4 * (cols // 32), "mv4k xs")
        fence.need(y, 0, 4 * rows, "mv4k y")
        self.fn("k_moe_mv4k")(((int(rows) + 7) // 8,), (256,),
                              (np.int32(ty), w, np.int32(rows), np.int32(cols), xq, xs, xa, y))

    def q8_into(self, x, n, xq, xs, xa):
        """q8() with caller-owned buffers (for graph capture)."""
        self.fn("k_moe_q8")((int(n) // 32,), (32,), (x, np.int32(n), xq, xs, xa))

    def gate_up_into(self, ty, wg, wu, idx, nu, fd, k, xq, xs, xa, h):
        """gate_up() with a caller-owned output buffer."""
        rbg = fence.matrix(wg, ty, fd, k, "gate_up Wg"); fence.matrix(wu, ty, fd, k, "gate_up Wu")
        for nm, w in (("Wg", wg), ("Wu", wu)):
            if fence.nbytes(w) % (rbg * fd):
                raise ValueError("fence: gate_up %s buffer (%d B) is not a whole number of %d-byte experts"
                                 % (nm, fence.nbytes(w), rbg * fd))
        fence.need(xq, 0, k, "gate_up xq"); fence.need(xs, 0, 4 * (k // 32), "gate_up xs")
        fence.need(h, 0, 4 * nu * fd, "gate_up H")
        self.fn("k_moe_gate_up")((int(nu) * int(fd),), (32,),
                                 (np.int32(ty), wg, wu, idx, np.int32(nu), np.int32(fd), np.int32(k),
                                  xq, xs, xa, h))

    def down_into(self, ty, wd, idx, nu, k, fd, hq, hs, ha, top, y):
        """down() with a caller-owned output buffer."""
        rbd = fence.matrix(wd, ty, k, fd, "down Wd")
        if fence.nbytes(wd) % (rbd * k):
            raise ValueError("fence: down Wd buffer (%d B) is not a whole number of %d-byte experts"
                             % (fence.nbytes(wd), rbd * k))
        fence.need(hq, 0, nu * fd, "down hq"); fence.need(hs, 0, 4 * (nu * fd // 32), "down hs")
        fence.need(y, 0, 4 * k, "down y")
        self.fn("k_moe_down")((int(k),), (32,),
                              (np.int32(ty), wd, idx, np.int32(nu), np.int32(k), np.int32(fd),
                               hq, hs, ha, top, y))

    def gdn(self, qkv, z, b, a, cw, prev, kw, ssma, dtb, norm, s, o, nk, nv, dk, dv, c, eps):
        """one Gated DeltaNet token: conv + q/k norms + beta/g + recurrence + gated norm."""
        self.fn("k_moe_gdn")((int(nv),), (int(dk),),
                             (qkv, z, b, a, cw, prev, np.int32(kw), ssma, dtb, norm, s, o,
                              np.int32(nk), np.int32(nv), np.int32(dk), np.int32(dv), np.int32(c), np.float32(eps)))

    def attn_rot4(self, qg, kx, vx, qn, kn, invf, pos, kc, vc, o, nh, nkv, hd, rdim, lay, eps, scale):
        """one token's full attention over a rot4 (3-bit rotated) cache with an online softmax"""
        self.fn("k_moe_attn_rot4")((int(nh),), (int(hd),),
                                   (qg, kx, vx, qn, kn, invf, pos, kc, vc, o, np.int32(nh),
                                    np.int32(nkv), np.int32(hd), np.int32(rdim), np.int32(lay),
                                    np.float32(eps), np.float32(scale)))

    def attn_rows(self, qg, kx, vx, qn, kn, invf, pos, kc, vc, rows, nrows, o,
                  nh, nkv, hd, rdim, eps, scale):
        """one token's attention over the positions in ROWS (QSA), online softmax"""
        self.fn("k_moe_attn_rows")((int(nh),), (int(hd),),
                                   (qg, kx, vx, qn, kn, invf, pos, kc, vc, rows, np.int32(nrows),
                                    o, np.int32(nh), np.int32(nkv), np.int32(hd), np.int32(rdim),
                                    np.float32(eps), np.float32(scale)))

    def attn_rot4_kg(self, qg, kx, vx, qn, kn, invf, pos, kc, vc, pm, pl, part, o,
                     nh, nkv, hd, rdim, lay, splits, eps, scale):
        """split-K GQA rot4 attention: nkv*splits blocks, then a per-head combine"""
        rep = int(nh) // int(nkv)
        self.fn("k_moe_attn_rot4_kg")((int(nkv) * int(splits),), (rep * 32,),
            (qg, kx, vx, qn, kn, invf, pos, kc, vc, pm, pl, part, np.int32(nh), np.int32(nkv),
             np.int32(hd), np.int32(rdim), np.int32(lay), np.int32(splits), np.float32(eps),
             np.float32(scale)))
        self.fn("k_moe_attn_rot4_combine")((int(nh),), (int(hd),),
            (qg, pm, pl, part, o, np.int32(nh), np.int32(nkv), np.int32(hd), np.int32(splits),
             np.int32(lay)))

    def attn_rows_rot4(self, qg, kx, vx, qn, kn, invf, pos, kc, vc, rows, nrows, o,
                       nh, nkv, hd, rdim, lay, eps, scale):
        """QSA rows attention over a rot4 cache"""
        self.fn("k_moe_attn_rows_rot4")((int(nh),), (int(hd),),
            (qg, kx, vx, qn, kn, invf, pos, kc, vc, rows, np.int32(nrows), o, np.int32(nh),
             np.int32(nkv), np.int32(hd), np.int32(rdim), np.int32(lay), np.float32(eps),
             np.float32(scale)))

    def attn(self, qg, kx, vx, qn, kn, invf, pos, kc, vc, o, nh, nkv, hd, rdim, eps, scale):
        """one token's full attention (grid = nh, block = hd); pos is a device int32 scalar."""
        fence.need(qg, 0, 4 * 2 * nh * hd, "attn qg"); fence.need(kx, 0, 4 * nkv * hd, "attn kx")
        fence.need(o, 0, 4 * nh * hd, "attn O")
        self.fn("k_moe_attn")((int(nh),), (int(hd),),
                              (qg, kx, vx, qn, kn, invf, pos, kc, vc, o,
                               np.int32(nh), np.int32(nkv), np.int32(hd), np.int32(rdim),
                               np.float32(eps), np.float32(scale)))


    def gate_up(self, ty, wg, wu, idx, nu, fd, k, xq, xs, xa):
        """H[nu*fd] = silu(gate) * up for the nu routed experts, one launch."""
        h = self.cp.empty(int(nu) * int(fd), dtype=self.cp.float32)
        self.fn("k_moe_gate_up")((int(nu) * int(fd),), (32,),
                                 (np.int32(ty), wg, wu, idx, np.int32(nu), np.int32(fd), np.int32(k),
                                  xq, xs, xa, h))
        return h

    def down(self, ty, wd, idx, nu, k, fd, hq, hs, ha, top):
        """Y[k] = sum_e top[e] * (Wd[idx[e]] . h_e), combine fused."""
        y = self.cp.empty(int(k), dtype=self.cp.float32)
        self.fn("k_moe_down")((int(k),), (32,),
                              (np.int32(ty), wd, idx, np.int32(nu), np.int32(k), np.int32(fd),
                               hq, hs, ha, top, y))
        return y

    def mv8_into(self, w, rows, cols, x, y):
        self.fn("k_moe_mv8")((int(rows),), (32,), (w, np.int32(rows), np.int32(cols), x, y))

    def rms(self, x, w, y, n, eps):
        self.fn("k_moe_rms")((1,), (256,), (x, w, y, np.int32(n), np.float32(eps)))

    def addscale(self, a, b, y, n, s):
        self.fn("k_moe_addscale")(((int(n) + 255) // 256,), (256,), (a, b, y, np.int32(n), np.float32(s)))

    def silu_mul(self, g, u, y, n):
        self.fn("k_moe_silu_mul")(((int(n) + 255) // 256,), (256,), (g, u, y, np.int32(n)))

    def silu_mul_clamp(self, g, u, y, n, limit):
        """DeepSeek SwiGLU clamp (gate<=limit, up in [-limit,limit]); limit<=0 is silu_mul."""
        self.fn("k_moe_silu_mul_clamp")(((int(n) + 255) // 256,), (256,),
                                        (g, u, y, np.int32(n), np.float32(limit)))

    def f32mv(self, w, rows, cols, x, y):
        fence.need(w, 0, 4 * rows * cols, "f32mv W"); fence.need(x, 0, 4 * cols, "f32mv x")
        fence.need(y, 0, 4 * rows, "f32mv y")
        self.fn("k_moe_f32mv")((int(rows),), (32,), (w, np.int32(rows), np.int32(cols), x, y))

    def topk(self, logits, n, k, idx, wt):
        """softmax + top-K + renormalise; the block-wide version when it fits (bit-identical output)."""
        if int(n) <= 256 and int(k) <= 32:
            self.fn("k_moe_topk_par")((1,), (256,), (logits, np.int32(n), np.int32(k), idx, wt))
            return
        self.fn("k_moe_topk")((1,), (256,), (logits, np.int32(n), np.int32(k), idx, wt))

    def addgated(self, a, b, sg, y, n):
        self.fn("k_moe_addgated")(((int(n) + 255) // 256,), (256,), (a, b, sg, y, np.int32(n)))

    def lookup(self, idx, slotmap, n, out, w, wout):
        """expert ids -> resident slots; a miss gets slot 0 and weight 0."""
        self.fn("k_moe_lookup")((1,), (int(n),), (idx, slotmap, np.int32(n), out, w, wout))

    def mv8i(self, w, rows, cols, xq, xs, y):
        """Q8_0 GEMV by integer dot (xq/xs from q8())."""
        fence.matrix(w, 8, rows, cols, "mv8i W")
        fence.need(xq, 0, cols, "mv8i xq"); fence.need(xs, 0, 4 * (cols // 32), "mv8i xs")
        fence.need(y, 0, 4 * rows, "mv8i y")
        self.fn("k_moe_mv8i")((int(rows),), (32,), (w, np.int32(rows), np.int32(cols), xq, xs, y))

    def gemm8i(self, w, rows, cols, xq, xs, y, T, ldy):
        """Y[T][ldy] = W[rows, cols] @ X[T, cols] by integer dot (T <= 32)."""
        self.fn("k_moe_gemm8i")((int(rows),), (32,), (w, np.int32(rows), np.int32(cols), xq, xs, y,
                                                     np.int32(T), np.int32(ldy)))

    def gemm8t(self, w, rows, cols, xq, xs, y, T, ldy):
        """tiled prefill GEMM: 8 rows x 4 tokens per warp (activation read shared by 8 rows)."""
        self.fn("k_moe_gemm8t")(((int(rows) + 7) // 8, (int(T) + 3) // 4), (32,),
                                (w, np.int32(rows), np.int32(cols), xq, xs, y, np.int32(T), np.int32(ldy)))

    def gemm8c(self, w, rows, cols, xq, xs, y, T, ldy):
        """full-chunk tiled GEMM: 8 rows x 32 tokens per warp, weights read once per row."""
        self.fn("k_moe_gemm8c")(((int(rows) + 7) // 8,), (32,),
                                (w, np.int32(rows), np.int32(cols), xq, xs, y, np.int32(T), np.int32(ldy)))

    def gemmT8B(self, w, rows, cols, xq, xs, y, T, ldy):
        """one-launch Q8_0 GEMM for a whole slab: grid (rows, ceil(T/32)), bit-equal to gemmT8."""
        self.fn("k_moe_gemmT8B")((int(rows), (int(T) + 31) // 32), (32,),
                                 (w, np.int32(rows), np.int32(cols), xq, xs, y, np.int32(T), np.int32(ldy)))

    def gemmT32B(self, w, rows, cols, x, y, T, ldy):
        """one-launch F32 GEMM for a whole slab: grid (rows, ceil(T/32)), bit-equal to f32mvT."""
        self.fn("k_moe_gemmT32B")((int(rows), (int(T) + 31) // 32), (32,),
                                  (w, np.int32(rows), np.int32(cols), x, y, np.int32(T), np.int32(ldy)))

    def gemmF16B(self, w, rows, cols, x, y, T, ldy):
        """one-launch big-T F16 GEMM, bit-equal to f16mv per token"""
        self.fn("k_moe_gemmF16B")(((int(rows) + 7) // 8, (int(T) + 7) // 8), (256,),
            (w, np.int32(rows), np.int32(cols), x, y, np.int32(T), np.int32(ldy)))

    def gemmBF16B(self, w, rows, cols, x, y, T, ldy):
        """one-launch big-T BF16 GEMM, bit-equal to bf16mv per token"""
        self.fn("k_moe_gemmBF16B")(((int(rows) + 7) // 8, (int(T) + 7) // 8), (256,),
            (w, np.int32(rows), np.int32(cols), x, y, np.int32(T), np.int32(ldy)))

    def gemmKB(self, ty, w, rows, cols, xq, xs, xa, y, T, ldy):
        """one-launch big-T GEMM for every type moe_block_acc decodes (Q4_K/IQ/...), bit-equal to mv4k"""
        self.fn("k_moe_gemmKB")(((int(rows) + 7) // 8, (int(T) + 7) // 8), (256,),
            (np.int32(ty), w, np.int32(rows), np.int32(cols), xq, xs, xa, y, np.int32(T), np.int32(ldy)))

    def gate_upT(self, ty, wg, wu, fd, k, xq, xs, xa, pslot, ptok, np_, h, stride=0, limit=0.0):
        """gate/up for the chunk's (token, slot) pairs; limit is the DeepSeek SwiGLU clamp."""
        self.fn("k_moe_gate_upT")((int(np_) * ((int(fd) + 7) // 8),), (256,),
                                  (np.int32(ty), wg, wu, np.int32(fd), np.int32(k), xq, xs, xa,
                                   pslot, ptok, np.int32(np_), np.int32(stride), h,
                                   np.float32(limit)))

    def downT(self, ty, wd, k, fd, hq, hs, ha, pslot, np_, parts, stride=0):
        """down for the chunk's pairs: 512-wide rows put two pairs in one warp (two 16-lane halves)."""
        if int(fd) == 512 and not stride and int(np_) <= 32:
            self.fn("k_moe_downT16")(((int(np_) + 1) // 2 * int(k),), (32,),
                                     (np.int32(ty), wd, np.int32(k), np.int32(fd), hq, hs, ha,
                                      pslot, np.int32(np_), np.int32(0), parts))
            return
        self.fn("k_moe_downT")((int(np_) * ((int(k) + 7) // 8),), (256,),
                               (np.int32(ty), wd, np.int32(k), np.int32(fd), hq, hs, ha,
                                pslot, np.int32(np_), np.int32(stride), parts))

    def combineT(self, parts, wt, ptok, np_, k, T, y):
        """one thread per (token, row): T*K outputs in one launch."""
        nel = int(T) * int(k)
        self.fn("k_moe_combineT")(((nel + 255) // 256,), (256,),
                                  (parts, wt, ptok, np.int32(np_), np.int32(k), np.int32(T), y))

    def route(self, idx, slot, wt, nk, T, pslot, ptok, pwt, ns, sstart, slen):
        """top-k -> (slot, token, weight) pairs sorted by slot, plus per-slot ranges, on the device."""
        fence.need(idx, 0, 4 * int(nk) * int(T), "route idx"); fence.need(wt, 0, 4 * int(nk) * int(T), "route wt")
        fence.need(pslot, 0, 4 * int(nk) * int(T), "route pslot"); fence.need(ptok, 0, 4 * int(nk) * int(T), "route ptok")
        fence.need(pwt, 0, 4 * int(nk) * int(T), "route pwt")
        self.fn("k_moe_route")((1,), (256,), (idx, slot, wt, np.int32(nk), np.int32(T),
                                              pslot, ptok, pwt, np.int32(ns), sstart, slen))

    def build_tiles(self, sstart, slen, n_exp, step, tmax, tile_e, tile_t0, ntiles):
        self.fn("k_moe_build_tiles")((1,), (1,), (sstart, slen, np.int32(n_exp), np.int32(step),
            np.int32(tmax), tile_e, tile_t0, ntiles))

    def gate_up_multi8(self, ty, wg, wu, fd, k, xq, xs, xa, ptok, sstart, slen,
                       tile_e, tile_t0, ntiles, h, ntiles_dev=None, limit=0.0):
        if ntiles_dev is None:
            ntiles_dev = self.cp.asarray(np.int32(ntiles))
        self.fn("k_moe_gate_up_multi8")(((int(fd) + 7) // 8, int(ntiles)), (256,),
            (np.int32(ty), wg, wu, np.int32(fd), np.int32(k), xq, xs, xa, ptok, sstart, slen,
             tile_e, tile_t0, ntiles_dev, np.int32(0), h, np.float32(limit)))

    def down_multi8(self, ty, wd, k, fd, hq, hs, ha, sstart, slen, tile_e, tile_t0, ntiles, parts,
                    ntiles_dev=None):
        if ntiles_dev is None:
            ntiles_dev = self.cp.asarray(np.int32(ntiles))
        self.fn("k_moe_down_multi8")(((int(k) + 7) // 8, int(ntiles)), (256,),
            (np.int32(ty), wd, np.int32(k), np.int32(fd), hq, hs, ha, sstart, slen,
             tile_e, tile_t0, ntiles_dev, np.int32(0), parts))

    def gemm_k32(self, ty, w, rows, cols, xq, xs, xa, ptok, sstart, slen, tile_e, tile_t0,
                 ntiles, per_pair, y, ldy, ntiles_dev=None, rt=0):
        # 32-token tile (rt=0) or the row-tiled 16-token kernels (rt=2/4, bit-equal)
        if ntiles_dev is None:
            ntiles_dev = self.cp.asarray(np.int32(ntiles))
        if int(rt) == 2:
            name, rg = "k_moe_gemm_k32r2", 16
        else:
            name, rg = "k_moe_gemm_k32", 8
        self.fn(name)(((int(rows) + rg - 1) // rg, int(ntiles)), (256,),
            (np.int32(ty), w, np.int32(rows), np.int32(cols), xq, xs, xa, ptok, sstart, slen,
             tile_e, tile_t0, ntiles_dev, np.int32(per_pair), y, np.int32(ldy)))

    def combineT_list_silu(self, parts, wt, tlist, nk, K, T, y):
        self.fn("k_moe_combineT_list_silu")((int(T),), (256,),
            (parts, wt, tlist, np.int32(nk), np.int32(K), np.int32(T), y))

    def route_list(self, idx, slot, wt, nk, T, pslot, ptok, pwt, ns, sstart, slen, tlist):
        self.fn("k_moe_route_list")((1,), (256,), (idx, slot, wt, np.int32(nk), np.int32(T),
            pslot, ptok, pwt, np.int32(ns), sstart, slen, tlist))

    def combineT_list(self, parts, wt, tlist, pslot, nk, K, T, y):
        self.fn("k_moe_combineT_list")((int(T),), (256,),
            (parts, wt, tlist, pslot, np.int32(nk), np.int32(K), np.int32(T), y))

    def gdnT(self, qkv, z, b, a, cw, prev, kw, ssma, dtb, norm, s, o, nk, nv, dk, dv, c, eps, T, gsig=0):
        """T Gated DeltaNet tokens in one launch (state and conv history advance across the chunk).
        gsig=1: the qwen4exp output gate sigmoid(z) instead of qwen35moe's SiLU z*sigmoid(z)."""
        self.fn("k_moe_gdnT")((int(nv),), (int(dk),),
                              (qkv, z, b, a, cw, prev, np.int32(kw), ssma, dtb, norm, s, o,
                               np.int32(nk), np.int32(nv), np.int32(dk), np.int32(dv), np.int32(c),
                               np.float32(eps), np.int32(T), np.int32(gsig)))

    # ---- batched qwen4exp glue (prefill chunks) ----
    def rmsq8gT(self, x, w, y, H, hc, eps, xq, xs, xa, T, do_q8=1):
        """grouped RMS norm of T rows of hc streams; optional q8 of the result (per group)."""
        self.fn("k_moe_rmsq8gT")((int(T) * int(hc),), (256,),
                                 (x, w, y, np.int32(H), np.int32(hc), np.float32(eps),
                                  xq, xs, xa, np.int32(T), np.int32(do_q8)))

    def silu_q8T(self, v, n, s, xq, xs, xa, T):
        """silu(v*s) then per-32 q8, one block per row."""
        self.fn("k_moe_silu_q8T")((int(T),), (256,),
                                  (v, np.int32(n), np.float32(s), xq, xs, xa, np.int32(T)))

    def hc_mixT(self, g, hn, x, hc, H, T):
        n = int(T) * int(H)
        self.fn("k_moe_hc_mixT")(((n + 255) // 256,), (256,),
                                 (g, hn, x, np.int32(hc), np.int32(H), np.int32(T)))

    def hc_wrT(self, inj, wr, hc, s, T):
        self.fn("k_moe_hc_wrT")((int(T),), (32,), (inj, wr, np.int32(hc), np.float32(s), np.int32(T)))

    def hc_writeT(self, hin, y, wr, hc, H, T):
        n = int(T) * int(hc) * int(H)
        self.fn("k_moe_hc_writeT")(((n + 255) // 256,), (256,),
                                   (hin, y, wr, np.int32(hc), np.int32(H), np.int32(T)))

    def ple_gateT(self, key, qry, gate, hc, H, T):
        self.fn("k_moe_ple_gateT")((int(T) * int(hc),), (256,),
                                   (key, qry, gate, np.int32(hc), np.int32(H), np.int32(T)))

    def sig_bcastT(self, sig, val, gv, hc, H, T):
        n = int(T) * int(hc) * int(H)
        self.fn("k_moe_sig_bcastT")(((n + 255) // 256,), (256,),
                                    (sig, val, gv, np.int32(hc), np.int32(H), np.int32(T)))

    def ple_convT(self, prev, cur, cw, y, C, kw, dil, T):
        self.fn("k_moe_ple_convT")(((int(C) + 255) // 256, int(T)), (256,),
                                   (prev, cur, cw, y, np.int32(C), np.int32(kw), np.int32(dil), np.int32(T)))

    def ple_pushT(self, prev, cur, dst, R, C, T):
        n = int(R) * int(C)
        self.fn("k_moe_ple_pushT")(((n + 255) // 256,), (256,),
                                   (prev, cur, dst, np.int32(R), np.int32(C), np.int32(T)))

    def attnKV_rot4(self, kx, vx, kn, invf, pos, kc, vc, nkv, hd, rdim, lay, eps, T, cap):
        self.fn("k_moe_attnKV_rot4")((int(nkv), int(T)), (int(hd),),
                                     (kx, vx, kn, invf, pos, kc, vc, np.int32(nkv), np.int32(hd),
                                      np.int32(rdim), np.int32(lay), np.float32(eps), np.int32(T),
                                      np.int32(cap)))

    def attn_rows_rot4T(self, qg, kx, vx, qn, kn, invf, pos, kc, vc, rows, nr, o, nh, nkv, hd,
                        rdim, lay, T, rmax, eps, scale):
        rep = max(1, int(nh) // int(nkv))
        self.fn("k_moe_attn_rows_rot4T")((int(nkv), int(T)), (max(256, rep * 32),),
            (qg, kx, vx, qn, kn, invf, pos, kc, vc, rows, nr, o, np.int32(nh), np.int32(nkv),
             np.int32(hd), np.int32(rdim), np.int32(lay), np.int32(T), np.int32(rmax),
             np.float32(eps), np.float32(scale)))

    # ---- qwen4exp glue (hyper-connection mixers, PLE, sigmoid-gated GDN output) ----
    def hc_mix(self, g, hn, x, hc, H):
        """x[h] = mean_g sigmoid(g[g*H+h]) * hn[g*H+h] (the mixer's branch input)."""
        fence.need(g, 0, 4 * int(hc) * int(H), "hc_mix G"); fence.need(hn, 0, 4 * int(hc) * int(H), "hc_mix HN")
        fence.need(x, 0, 4 * int(H), "hc_mix X")
        self.fn("k_moe_hc_mix")(((int(H) + 255) // 256,), (256,), (g, hn, x, np.int32(hc), np.int32(H)))

    def hc_wr(self, inj, wr, hc, s=1.0):
        """wr[g] = 2 sigmoid(inj[g] * s): the mixer's write gates (s = 1/hc)."""
        fence.need(inj, 0, 4 * int(hc), "hc_wr INJ"); fence.need(wr, 0, 4 * int(hc), "hc_wr WR")
        self.fn("k_moe_hc_wr")((1,), (32,), (inj, wr, np.int32(hc), np.float32(s)))

    def hc_write(self, hin, y, wr, hc, H):
        """hin[g*H+h] += y[h] * wr[g]."""
        n = int(hc) * int(H)
        fence.need(hin, 0, 4 * n, "hc_write HIN"); fence.need(y, 0, 4 * int(H), "hc_write Y")
        fence.need(wr, 0, 4 * int(hc), "hc_write WR")
        self.fn("k_moe_hc_write")(((n + 255) // 256,), (256,), (hin, y, wr, np.int32(hc), np.int32(H)))

    def silu_scale(self, v, n, s):
        """v[i] = silu(v[i] * s) in place."""
        self.fn("k_moe_silu_scale")(((int(n) + 255) // 256,), (256,), (v, np.int32(n), np.float32(s)))

    def rmsq8g(self, x, w, y, H, hc, eps, xq, xs, xa):
        """hc grouped RMS norms with the q8 quantisation of y fused: rms_g + q8_into in one launch."""
        n = int(hc) * int(H)
        fence.need(x, 0, 4 * n, "rmsq8g x"); fence.need(y, 0, 4 * n, "rmsq8g y")
        fence.need(xq, 0, n, "rmsq8g xq"); fence.need(xs, 0, 4 * (n // 32), "rmsq8g xs")
        self.fn("k_moe_rmsq8g")((int(hc),), (256,),
                                (x, w, y, np.int32(H), np.int32(hc), np.float32(eps), xq, xs, xa))

    def silu_q8(self, v, n, s, xq, xs, xa):
        """silu(v*s) in place, then the per-32 q8 quantisation of the result."""
        fence.need(v, 0, 4 * int(n), "silu_q8 v"); fence.need(xq, 0, int(n), "silu_q8 xq")
        fence.need(xs, 0, 4 * (int(n) // 32), "silu_q8 xs")
        self.fn("k_moe_silu_q8")((1,), (256,), (v, np.int32(n), np.float32(s), xq, xs, xa))

    def ple_gate(self, key, qry, gate, hc, H):
        """gate[g] = sqrt(max(|key.qry|/sqrt(H), 1e-6)) * sign(...): the PLE branch's gate."""
        fence.need(key, 0, 4 * int(hc) * int(H), "ple_gate KEY"); fence.need(qry, 0, 4 * int(hc) * int(H), "ple_gate QRY")
        fence.need(gate, 0, 4 * int(hc), "ple_gate GATE")
        self.fn("k_moe_ple_gate")((int(hc),), (256,), (key, qry, gate, np.int32(hc), np.int32(H)))

    def sig_bcast(self, sig, val, gv, hc, H):
        """gv[g*H+h] = sigmoid(sig[g]) * val[h]."""
        n = int(hc) * int(H)
        fence.need(val, 0, 4 * int(H), "sig_bcast VAL"); fence.need(gv, 0, 4 * n, "sig_bcast GV")
        self.fn("k_moe_sig_bcast")(((n + 255) // 256,), (256,), (sig, val, gv, np.int32(hc), np.int32(H)))

    def ple_conv(self, prev, cur, cw, y, C, kw, dil):
        """y[c] = silu(sum_j cw[c*kw+j] * x_j) with the taps at lags (kw-1-j)*dil before the token."""
        fence.need(prev, 0, 4 * int(kw - 1) * int(dil) * int(C), "ple_conv PREV")
        fence.need(cur, 0, 4 * int(C), "ple_conv CUR"); fence.need(y, 0, 4 * int(C), "ple_conv Y")
        self.fn("k_moe_ple_conv")(((int(C) + 255) // 256,), (256,),
                                  (prev, cur, cw, y, np.int32(C), np.int32(kw), np.int32(dil)))

    def ple_push(self, prev, cur, dst, R, C):
        """dst = prev shifted up one row with cur appended (host swaps the two buffers)."""
        n = int(R) * int(C)
        fence.need(prev, 0, 4 * n, "ple_push PREV"); fence.need(dst, 0, 4 * n, "ple_push DST")
        self.fn("k_moe_ple_push")(((n + 255) // 256,), (256,), (prev, cur, dst, np.int32(R), np.int32(C)))

    def attn_plain(self, qg, kx, vx, invf, pos, kc, vc, o, nh, nkv, hd, rdim, scale):
        """K2-Horizon attention: qwen3moe layout, no QK norm, NeoX RoPE, fp32 causal cache"""
        self.fn("k_moe_attn_plain")((int(nh),), (int(hd),),
            (qg, kx, vx, invf, pos, kc, vc, o, np.int32(nh), np.int32(nkv), np.int32(hd),
             np.int32(rdim), np.float32(scale)))

    def attnKV_rot4_plain(self, kx, vx, invf, pos, kc, vc, nkv, hd, rdim, lay, T, cap):
        """K2 hd=128 KV writer: no k RMS, rope, rotate, 3-bit quantise"""
        self.fn("k_moe_attnKV_rot4_plain")((int(nkv), int(T)), (int(hd),),
            (kx, vx, invf, pos, kc, vc, np.int32(nkv), np.int32(hd), np.int32(rdim),
             np.int32(lay), np.int32(T), np.int32(cap)))

    def attn_rows_rot4_plain(self, qg, kx, vx, invf, pos, kc, vc, o, nh, nkv, hd, rdim,
                             lay, T, scale):
        """K2 hd=128 dense causal rows attention over the rot4 cache (no QK norm)"""
        self.fn("k_moe_attn_rows_rot4_plain")((int(nkv), int(T)), (128,),
            (qg, kx, vx, invf, pos, kc, vc, o, np.int32(nh), np.int32(nkv), np.int32(hd),
             np.int32(rdim), np.int32(lay), np.int32(T), np.float32(scale)))

    def softplus_mul(self, a, g, y, n):
        self.fn("k_moe_softplus_mul")(((int(n) + 255) // 256,), (256,), (a, g, y, np.int32(n)))

    def attn_ng(self, qg, kx, vx, qn, kn, invf, posd, kc, vc, o, nh, nkv, hd, rdim, eps, scale):
        """one token, qwen3moe layout: q is nh*hd, no interleaved gate, ungated output."""
        self.fn("k_moe_attn_ng")((int(nh),), (int(hd),),
                                 (qg, kx, vx, qn, kn, invf, posd, kc, vc, o, np.int32(nh),
                                  np.int32(nkv), np.int32(hd), np.int32(rdim), np.float32(eps),
                                  np.float32(scale)))

    def attnT(self, qg, kx, vx, qn, kn, invf, pos0, kc, vc, o, nh, nkv, hd, rdim, eps, scale, T):
        fence.need(qg, 0, 4 * T * 2 * nh * hd, "attnT qg"); fence.need(kx, 0, 4 * T * nkv * hd, "attnT kx")
        fence.need(o, 0, 4 * T * nh * hd, "attnT O")
        fence.need(kc, 0, 4 * (pos0 + T) * nkv * hd, "attnT KC"); fence.need(vc, 0, 4 * (pos0 + T) * nkv * hd, "attnT VC")
        self.fn("k_moe_attnT")((int(nh), int(T)), (int(hd),),
                               (qg, kx, vx, qn, kn, invf, np.int32(pos0), kc, vc, o,
                                np.int32(nh), np.int32(nkv), np.int32(hd), np.int32(rdim),
                                np.float32(eps), np.float32(scale), np.int32(T)))

    def attnT2(self, qg, kx, vx, qn, kn, invf, pos0, posd, kc, vc, o, nh, nkv, hd, rdim, eps, scale, T, cap):
        """tiled chunked attention: KV rows written by their own launch, then a warp per key.
        The position itself is read from the device scalar POSD, so a graph replay can advance it."""
        fence.need(qg, 0, 4 * T * 2 * nh * hd, "attnT2 qg"); fence.need(kx, 0, 4 * T * nkv * hd, "attnT2 kx")
        fence.need(vx, 0, 4 * T * nkv * hd, "attnT2 vx"); fence.need(o, 0, 4 * T * nh * hd, "attnT2 O")
        fence.need(kc, 0, 4 * (pos0 + T) * nkv * hd, "attnT2 KC"); fence.need(vc, 0, 4 * (pos0 + T) * nkv * hd, "attnT2 VC")
        self.fn("k_moe_attnKV")((int(nkv), int(T)), (int(hd),),
                                (kx, vx, kn, invf, posd, kc, vc, np.int32(nkv), np.int32(hd),
                                 np.int32(rdim), np.float32(eps), np.int32(T), np.int32(cap)))
        self.fn("k_moe_attnT2")((int(nh), int(T)), (int(hd),),
                                (qg, qn, invf, posd, kc, vc, o, np.int32(nh), np.int32(nkv),
                                 np.int32(hd), np.int32(rdim), np.float32(eps), np.float32(scale),
                                 np.int32(T), np.int32(cap)))

    def rmsq8(self, x, w, y, n, T, eps, xq, xs, xa):
        """fused RMS norm + Q8 activation: one block per row, one launch."""
        fence.need(x, 0, 4 * int(T) * int(n), "rmsq8 x"); fence.need(y, 0, 4 * int(T) * int(n), "rmsq8 y")
        self.fn("k_moe_rmsq8")((int(T),), (256,), (x, w, y, xq, xs, xa, np.int32(n), np.float32(eps)))

    def qkv(self, d, cols, xq, xs, xa, qg, kk, vv, nh, nkv, hd):
        """q/k/v projections of one token in one dispatch (ty taken from d)."""
        self.fn("k_moe_qkv")((int(nh * hd + 2 * nkv * hd),), (32,),
                             (np.int32(d["ty_q"]), d["q"], np.int32(nh * hd),
                              np.int32(d["ty_k"]), d["k"], np.int32(nkv * hd),
                              np.int32(d["ty_v"]), d["v"], np.int32(nkv * hd), np.int32(cols),
                              xq, xs, xa, qg, kk, vv))

    def rmsT(self, x, w, y, n, T, eps):
        """RMS norm of T rows in one launch."""
        fence.need(x, 0, 4 * int(T) * int(n), "rmsT x"); fence.need(y, 0, 4 * int(T) * int(n), "rmsT y")
        self.fn("k_moe_rmsT")((int(T),), (256,), (x, w, y, np.int32(n), np.float32(eps), np.int32(T)))

    def addgatedT(self, a, b, sg, y, n, T):
        """y[t][k] = a + sigmoid(sg[t]) * b for a chunk."""
        fence.need(a, 0, 4 * int(T) * int(n), "addgatedT a"); fence.need(b, 0, 4 * int(T) * int(n), "addgatedT b")
        fence.need(sg, 0, 4 * int(T), "addgatedT sg")
        self.fn("k_moe_addgatedT")(((int(n) + 255) // 256,), (256,), (a, b, sg, y, np.int32(n), np.int32(T)))

    def f16mv(self, w, rows, cols, x, y):
        """F16 row dot: one warp per row, fp32 activation."""
        fence.need(w, 0, 2 * int(rows) * int(cols), "f16mv W"); fence.need(x, 0, 4 * int(cols), "f16mv x")
        self.fn("k_moe_f16mv")((int(rows),), (32,), (w, np.int32(rows), np.int32(cols), x, y))

    def bf16mv(self, w, rows, cols, x, y):
        """BF16 row dot: one warp per row, fp32 activation."""
        fence.need(w, 0, 2 * int(rows) * int(cols), "bf16mv W"); fence.need(x, 0, 4 * int(cols), "bf16mv x")
        self.fn("k_moe_bf16mv")((int(rows),), (32,), (w, np.int32(rows), np.int32(cols), x, y))

    def gemmT8(self, w, rows, cols, xq, xs, y, T, ldy):
        """batched Q8_0 GEMM, bit-equal to mv8i; the weight block is read once for all T tokens."""
        fence.matrix(w, 8, rows, cols, "gemmT8 W"); fence.need(xq, 0, int(T) * int(cols), "gemmT8 xq")
        fence.need(xs, 0, 4 * int(T) * (int(cols) // 32), "gemmT8 xs")
        self.fn("k_moe_gemmT8")((int(rows),), (32,), (w, np.int32(rows), np.int32(cols), xq, xs, y,
                                                     np.int32(T), np.int32(ldy)))

    def f32mvT(self, w, rows, cols, x, y, T, ldy):
        """batched F32 row dot, one warp per (row, token); bit-equal to f32mv per token."""
        fence.need(w, 0, 4 * int(rows) * int(cols), "f32mvT W"); fence.need(x, 0, 4 * int(T) * int(cols), "f32mvT x")
        self.fn("k_moe_f32mvT")((int(rows), int(T)), (32,),
                                (w, np.int32(rows), np.int32(cols), x, y, np.int32(T), np.int32(ldy)))

    def gemmT32(self, w, rows, cols, x, y, T, ldy):
        """batched F32 GEMM, bit-equal to f32mv."""
        fence.need(w, 0, 4 * int(rows) * int(cols), "gemmT32 W"); fence.need(x, 0, 4 * int(T) * int(cols), "gemmT32 x")
        self.fn("k_moe_gemmT32")((int(rows),), (32,), (w, np.int32(rows), np.int32(cols), x, y, np.int32(T), np.int32(ldy)))

    def topkT(self, logits, n, k, idx, wt, T):
        self.fn("k_moe_topkT")((int(T),), (256,), (logits, np.int32(n), np.int32(k), idx, wt, np.int32(T)))

if _LAUNCH_COUNT:
    import atexit
    atexit.register(lambda: print("[launch-count] %d kernel launches" % _LAUNCHES, flush=True))
