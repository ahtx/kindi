"""CPU validation of the k160_topk_radix selection algorithm (no GPU needed).

Mirrors the kernel exactly in numpy - the 4 byte-passes of radix select over
monotonic float keys, then the threshold collection - and checks that it
selects the same value multiset as a full sort, across adversarial score
distributions (all-equal, heavy duplicates at the k boundary, negatives,
extremes, n == k).

The kernel itself is gated on the GPU separately; this proves the algorithm.

Run: python hip_moe/test_topk_radix.py
"""
import os

import numpy as np


def _keys(score):
    """The kernel's monotonic mapping: key ascending == score descending."""
    u = score.astype(np.float32).view(np.uint32)
    m = u ^ ((u.astype(np.int32) >> 31).astype(np.uint32) | np.uint32(0x80000000))
    return ~m


def radix_select_topk(score, k):
    """Exact emulation of k160_topk_radix (one block, any thread count)."""
    score = np.asarray(score, dtype=np.float32)
    key = _keys(score)
    n = score.size
    assert n >= k
    rank = k - 1  # 0-based rank among keys ascending
    pre = np.uint32(0)
    premask = np.uint32(0)
    nless = 0
    for sh in (24, 16, 8, 0):
        sel = (key & premask) == pre
        hist = np.bincount(((key[sel] >> sh) & 0xFF).astype(np.int64), minlength=256)
        cum, bin_ = nless, 0
        for b in range(256):
            if cum <= rank < cum + hist[b]:
                bin_ = b
                break
            cum += hist[b]
        nless = cum
        pre |= np.uint32(bin_ << sh)
        premask |= np.uint32(0xFF << sh)
    thresh = pre
    idx = np.where(key < thresh)[0]
    ties = np.where(key == thresh)[0]
    idx = np.concatenate([idx, ties[:k - idx.size]])
    assert idx.size == k, "collected %d != k" % idx.size
    return np.sort(idx)


def check(name, score, k):
    idx = radix_select_topk(score, k)
    want = np.sort(score)[-k:]
    got = np.sort(score[idx])
    ok = np.array_equal(want, got)
    # tie check: when the boundary value is unique, the index set must be unique too
    s = np.sort(score)
    tie = s[-k] == s[-k - 1] if n_more(score, k) else False
    extra = ""
    if not tie:
        ref = np.sort(np.argsort(-score, kind="stable")[:k])
        ok_set = np.array_equal(ref, idx)
        extra = " set %s" % ("exact" if ok_set else "MISMATCH")
        ok = ok and ok_set
    else:
        extra = " (boundary ties: value multiset checked)"
    print("%-38s n=%-6d k=%-4d %s%s" % (name, score.size, k, "PASS" if ok else "FAIL", extra))
    return ok


def n_more(score, k):
    return score.size > k


def main():
    rng = np.random.default_rng(1234)
    ok = True
    ok &= check("uniform [0,1) n=16384 k=512", rng.random(16384).astype(np.float32), 512)
    ok &= check("normal(0,1)", rng.standard_normal(16384).astype(np.float32), 512)
    ok &= check("normal scaled x100", (rng.standard_normal(8192) * 100).astype(np.float32), 64)
    ok &= check("all equal", np.full(1000, 0.25, np.float32), 100)
    ok &= check("few distinct values", np.round(rng.random(4096) * 3).astype(np.float32), 512)
    ok &= check("duplicates straddling boundary",
                np.concatenate([rng.random(300).astype(np.float32),
                               np.full(5000, 0.9, np.float32),
                               rng.random(300).astype(np.float32) + 1.0]).astype(np.float32), 512)
    ok &= check("negatives only", (-rng.random(2048) - 5).astype(np.float32), 128)
    ok &= check("mixed signs", (rng.standard_normal(4096) * 1e-3).astype(np.float32), 256)
    ok &= check("extremes", np.array([1e30, -1e30, 0.0, -0.0, 1.0, -1.0,
                                      np.finfo(np.float32).max, np.finfo(np.float32).tiny],
                                     np.float32), 4)
    ok &= check("n == k", rng.random(512).astype(np.float32), 512)
    ok &= check("k == 1", rng.standard_normal(1000).astype(np.float32), 1)
    if os.environ.get("KINDI_GPU_TESTS") == "1":
        ok &= gpu_check(rng)
    print("ALL PASS" if ok else "FAILURES")
    raise SystemExit(0 if ok else 1)


def gpu_check(rng):
    """Run k160_topk and k160_topk_radix on the real GPU and compare + time them.

    Kernel-only (no model load); enabled with KINDI_GPU_TESTS=1.
    """
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from kindi_hip import install
    install()
    import cupy as cp
    from hip_moe.moe import Kernels

    L = Kernels(source="dsv4_layer.cu")

    def A(*args):
        return tuple(np.int32(x) if isinstance(x, (int, np.integer)) else x.data.ptr
                     for x in args)

    def run(name, score, k):
        n = score.size
        d = cp.asarray(score)
        out = cp.empty(k, cp.int32)
        L.fn("k160_topk")((1,), (256,), A(d, n, k, out))
        idx1 = cp.asnumpy(out)
        v1 = np.sort(np.asarray(score))[-k:]
        d = cp.asarray(score)
        out = cp.empty(k, cp.int32)
        L.fn("k160_topk_radix")((1,), (256,), A(d, n, k, out))
        idx2 = cp.asnumpy(out)
        same = np.array_equal(np.sort(np.asarray(score)[idx1]), v1) and \
            np.array_equal(np.sort(np.asarray(score)[idx2]), v1)
        s = np.sort(np.asarray(score))
        tie = s.size > k and s[-k] == s[-k - 1]
        extra = ""
        if not tie:
            extra = " set %s" % ("exact" if np.array_equal(idx1, idx2) else "MISMATCH")
            same = same and np.array_equal(idx1, idx2)
        else:
            extra = " (boundary ties)"
        # timing: 20 reps each on the real 64K-size input
        d = cp.asarray(score)
        out = cp.empty(k, cp.int32)
        t = {}
        for nm in ("k160_topk", "k160_topk_radix"):
            ev0, ev1 = cp.cuda.Event(), cp.cuda.Event()
            cp.cuda.Stream.null.synchronize()
            ev0.record()
            for _ in range(20):
                L.fn(nm)((1,), (256,), A(d, n, k, out))
            ev1.record()
            cp.cuda.Stream.null.synchronize()
            t[nm] = cp.cuda.get_elapsed_time(ev0, ev1) / 20
        print("%-30s n=%-6d k=%-4d %s%s | legacy %.3f ms radix %.3f ms (%.1fx)"
              % (name, n, k, "PASS" if same else "FAIL", extra,
                 t["k160_topk"], t["k160_topk_radix"], t["k160_topk"] / t["k160_topk_radix"]))
        return same

    ok = run("gpu uniform n=16384 k=512", rng.random(16384).astype(np.float32), 512)
    ok &= run("gpu normal n=16384 k=512", rng.standard_normal(16384).astype(np.float32), 512)
    ok &= run("gpu duplicates", np.round(rng.random(4096) * 3).astype(np.float32), 512)
    return bool(ok)


if __name__ == "__main__":
    main()
