"""CPU validation of the k160_topk_radix selection algorithm (no GPU needed).

Mirrors the kernel exactly in numpy - the 4 byte-passes of radix select over
monotonic float keys, then the threshold collection - and checks that it
selects the same value multiset as a full sort, across adversarial score
distributions (all-equal, heavy duplicates at the k boundary, negatives,
extremes, n == k).

The kernel itself is gated on the GPU separately; this proves the algorithm.

Run: python hip_moe/test_topk_radix.py
"""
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
    print("ALL PASS" if ok else "FAILURES")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
