"""K-quant weights (Q4_K, Q6_K) on the Arc card: the plane repack of kindi/arc/kq.cl, numpy dequantization (the test
reference), and the matrix-vector launches.

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import os

import numpy as np

Q4_K, Q6_K = 12, 14                      # GGUF type ids
BLOCK = {Q4_K: 144, Q6_K: 210}
KQ_CL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kq.cl")
NCOLS = (1, 2, 3, 4, 5, 6, 8)


def planes(ty, raw, rows, K):
    """the planes of a [rows, K] tensor from its file bytes (uint8, rows * K / 256 blocks in row order)"""
    nb = K // 256
    b = np.frombuffer(raw, np.uint8).reshape(rows * nb, BLOCK[ty])
    if ty == Q4_K:
        return {"QS": np.ascontiguousarray(b[:, 16:]), "HD": np.ascontiguousarray(b[:, :16])}
    if ty == Q6_K:
        return {"QL": np.ascontiguousarray(b[:, :128]), "QH": np.ascontiguousarray(b[:, 128:192]),
                "SC": np.ascontiguousarray(b[:, 192:208]), "D": np.ascontiguousarray(b[:, 208:210])}
    raise ValueError("type %d" % ty)


def dequant(ty, raw, rows, K):
    """fp32 [rows, K] from the file bytes"""
    nb = K // 256
    b = np.frombuffer(raw, np.uint8).reshape(rows * nb, BLOCK[ty])
    if ty == Q4_K:
        d = b[:, 0:2].copy().view(np.float16).astype(np.float32)[:, 0]
        dm = b[:, 2:4].copy().view(np.float16).astype(np.float32)[:, 0]
        q = b[:, 4:16].astype(np.int32)
        sc = np.empty((len(b), 8), np.int32)
        mn = np.empty((len(b), 8), np.int32)
        for j in range(8):
            if j < 4:
                sc[:, j], mn[:, j] = q[:, j] & 63, q[:, j + 4] & 63
            else:
                sc[:, j] = (q[:, j + 4] & 15) | ((q[:, j - 4] >> 6) << 4)
                mn[:, j] = (q[:, j + 4] >> 4) | ((q[:, j] >> 6) << 4)
        qs = b[:, 16:].reshape(-1, 4, 32)
        codes = np.empty((len(b), 8, 32), np.int32)
        codes[:, 0::2] = qs & 15
        codes[:, 1::2] = qs >> 4
        w = d[:, None, None] * sc[:, :, None] * codes - dm[:, None, None] * mn[:, :, None]
        return w.reshape(rows, K).astype(np.float32)
    if ty == Q6_K:
        ql, qh = b[:, :128].astype(np.int32), b[:, 128:192].astype(np.int32)
        sc = b[:, 192:208].view(np.int8).astype(np.int32)
        d = b[:, 208:210].copy().view(np.float16).astype(np.float32)[:, 0]
        out = np.empty((len(b), 256), np.float32)
        for n in range(2):
            for p in range(4):
                lq = ql[:, 64 * n + 32 * (p & 1): 64 * n + 32 * (p & 1) + 32]
                code = ((lq >> (4 * (p >> 1))) & 15) | (((qh[:, 32 * n: 32 * n + 32] >> (2 * p)) & 3) << 4)
                s = np.repeat(sc[:, 8 * n + 2 * p: 8 * n + 2 * p + 2], 16, axis=1)
                out[:, 128 * n + 32 * p: 128 * n + 32 * p + 32] = d[:, None] * s * (code - 32)
        return out.reshape(rows, K)
    raise ValueError("type %d" % ty)


def quant256(x):
    """the activation quantization of k_quant256 in numpy: (int8 [.., K], fp32 scales [.., K / 256])"""
    x = np.asarray(x, np.float32)
    xb = x.reshape(-1, 256)
    amax = np.abs(xb).max(1)
    xs = (amax / np.float32(127)).astype(np.float16).astype(np.float32)
    with np.errstate(divide="ignore"):
        idv = np.where(amax != 0, np.float32(127) / amax, 0).astype(np.float32)
    q = np.rint(xb * idv[:, None]).astype(np.int8)
    return q.reshape(x.shape), xs.reshape(x.shape[:-1] + (-1,))


class KMat(object):
    """one K-quant matrix [rows, K] in card memory"""

    def __init__(self, dev, ty, raw, rows, K):
        assert K % 512 == 0 or K % 256 == 0, K
        self.dev, self.ty, self.rows, self.K = dev, ty, rows, K
        self.p = {k: dev.to_dev(v) for k, v in planes(ty, raw, rows, K).items()}
        self.nbytes = sum(b.nbytes for b in self.p.values())
        self.mod = dev.build(KQ_CL)

    def kernel(self, nc):
        return getattr(self.mod, ("gemv_q4k_%d" if self.ty == Q4_K else "gemv_q6k_%d") % nc)

    def args(self, xq, xs, y, ystride, acc):
        if self.ty == Q4_K:
            return [self.p["QS"], self.p["HD"], self.rows, self.K, xq, xs, y, ystride, acc]
        return [self.p["QL"], self.p["QH"], self.p["SC"], self.p["D"], self.rows, self.K, xq, xs, y, ystride, acc]

    def append(self, cl, nc, xq, xs, y, ystride=None, acc=0, rows_per_wg=4):
        """y[c * ystride + r] (+)= W[r] . x[c] for c < nc (xq, xs: the quantized activations)"""
        k = self.kernel(nc)
        k.append(cl, ((self.rows + rows_per_wg - 1) // rows_per_wg,), (16 * rows_per_wg,),
                 self.args(xq, xs, y, self.rows if ystride is None else ystride, acc))
