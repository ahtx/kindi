"""Kernel-level check of the KV cache paths (f32 vs f16) - no model needed.

1. k160_cache_write / k160_row_write round-trip: f16 storage must equal the
   IEEE half rounding of the input exactly; f32 storage must be bit-identical.
2. k160_attn / k160_attn_idx against a numpy emulation of the same online
   softmax: the f16 arm must match the emulation fed the f16-rounded cache
   (if it does not, the f16 kernel has a bug, not just rounding error), and
   attn_idx must read compressed row cidx[i] at win + cidx[i].

Run: python hip_moe/test_kv_cache.py        (needs the GPU)
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from kindi_hip import install  # noqa: E402
install()

import numpy as np  # noqa: E402
import cupy as cp  # noqa: E402

from hip_moe.moe import Kernels  # noqa: E402

L = Kernels(source="dsv4_layer.cu")
HD, WIN, NH = 128, 128, 1


def A(*args):
    return tuple(np.int32(x) if isinstance(x, (int, np.integer))
                 else np.float32(x) if isinstance(x, float)
                 else x.data.ptr for x in args)


def attn_ref(q, cache, sink, pos, ncomp, cidx=None, cidx_off=WIN):
    """Exact float32 emulation of k160_attn / k160_attn_idx (one head)."""
    q = q.astype(np.float32)
    sink = np.float32(sink)
    n = min(pos + 1, WIN)
    ntot = n + (len(cidx) if cidx is not None else ncomp)
    scale = np.float32(HD ** -0.5)
    mx, den = np.float32(-1e30), np.float32(0)
    acc = np.zeros(HD, np.float32)
    for r in range(ntot):
        if r < n:
            row = (pos - r) % WIN
        else:
            row = cidx_off + (cidx[r - n] if cidx is not None else (r - n))
        k = cache[row]
        p = np.float32(np.dot(q, k))
        pp = np.float32(p * scale)
        m2 = max(mx, pp)
        e1 = np.exp(np.float32(mx - m2)).astype(np.float32)
        e2 = np.exp(np.float32(pp - m2)).astype(np.float32)
        den = np.float32(den * e1 + e2)
        acc = (acc * e1 + e2 * k).astype(np.float32)
        mx = m2
    m2 = max(mx, sink)
    e1 = np.exp(np.float32(mx - m2)).astype(np.float32)
    e2 = np.exp(np.float32(sink - m2)).astype(np.float32)
    den = np.float32(den * e1 + e2)
    return (acc * e1 / den).astype(np.float32)


def main():
    rng = np.random.default_rng(3)
    ok = True

    # ---- 1. cache write round-trips ----
    cap = 8
    nrows = WIN + cap
    kv = rng.standard_normal(HD).astype(np.float32)
    pos = 5
    for kvh, name in ((0, "f32"), (1, "f16")):
        cache = cp.zeros(nrows * HD, cp.float16 if kvh else cp.float32)
        d = cp.asarray(kv)
        L.fn("k160_cache_write")(((HD + 255) // 256,), (256,), A(cache, d, WIN, pos, HD, kvh))
        L.fn("k160_row_write")(((HD + 255) // 256,), (256,), A(cache, d, WIN + 3, HD, kvh))
        got = cp.asnumpy(cache).reshape(nrows, HD)
        want = (kv.astype(np.float16).astype(np.float32) if kvh else kv)
        err = float(np.abs(got[pos] - want).max()) + float(np.abs(got[WIN + 3] - want).max())
        row_err = float(np.abs(got[1]).max())  # untouched row
        good = err == 0.0 and row_err == 0.0
        print("cache_write/row_write %s: max err %.3e, untouched row %.3e  %s"
              % (name, err, row_err, "PASS" if good else "FAIL"))
        ok &= good

    # ---- 2. attention vs the emulation, f32 and f16 cache ----
    ncomp = 2
    pos = 42
    raw = rng.standard_normal((nrows, HD)).astype(np.float32)
    q = rng.standard_normal(HD).astype(np.float32)
    sink = np.float32(rng.standard_normal())
    o = cp.zeros(HD, cp.float32)
    dq = cp.asarray(q)
    dsink = cp.asarray(np.array([sink], np.float32))
    cidx = np.array([1, 6], np.int32)
    dcidx = cp.asarray(cidx)
    for kvh, name in ((0, "f32"), (1, "f16")):
        cache = cp.asarray(raw.astype(np.float16) if kvh else raw)
        eff = cp.asnumpy(cache).astype(np.float32)  # what the kernel actually reads
        L.fn("k160_attn")((NH,), (128,), A(dq, cache, dsink, o, NH, HD, WIN, pos, HD ** -0.5,
                                          ncomp, kvh))
        got = cp.asnumpy(o)
        want = attn_ref(q, eff, sink, pos, ncomp)
        e1 = float(np.abs(got - want).max())
        L.fn("k160_attn_idx")((NH,), (128,), A(dq, cache, dsink, o, NH, HD, WIN, pos, HD ** -0.5,
                                               dcidx, len(cidx), kvh))
        got2 = cp.asnumpy(o)
        want2 = attn_ref(q, eff, sink, pos, ncomp, cidx)
        e2 = float(np.abs(got2 - want2).max())
        # what the old (buggy) row mapping would give: cidx used as absolute rows
        old = attn_ref(q, eff, sink, pos, ncomp, cidx, cidx_off=0)
        gap = float(np.abs(got2 - old).max())
        good = e1 < 1e-4 and e2 < 1e-4
        print("attn %s: vs emulation %.2e, attn_idx %.2e (old mapping differs by %.2e)  %s"
              % (name, e1, e2, gap, "PASS" if good else "FAIL"))
        ok &= good
    print("ALL PASS" if ok else "FAILURES")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
