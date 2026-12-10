"""DS4 attention read path: does the GPU's f16 KV read compute the same thing NumPy
does from the same cache rows?

`k160_attn` (hip_moe/dsv4_layer.cu) is single-head MQA: one 512-dim key per
position, the same vector is the value, plus a per-head sink term that adds
exp(sink - max) to the denominator and contributes no value. The window is 128
rows; for pos < 128 the order is pos, pos-1, ..., 0 followed by the compressed
rows at 128 + i.

With `KINDI_DEVDBG=1 KINDI_DEVDBG_LAYER=L KINDI_DEVDBG_POS=P` the engine saves
`q` (post-rope), `o_pre` (the kernel's raw attention output, before the inverse
rope), `sink` and `ncomp` into %TEMP%/opencode/devdbg.npz. `--kv-dump` saves the
same layer's cache rows. Comparing the two isolates the read kernel from
everything downstream.

Run:
  python tools/ds4_attn_ref.py --dbg devdbg.npz --cache kv.l2.npy [--src kv.l2.src.npz]
"""
import argparse
import numpy as np


def attention(q, k, sink, pos, win, scale):
    """one position, all heads. `k` must already be in kernel order: the last
    min(pos+1, win) attention rows newest-first, then the compressed rows."""
    del pos, win
    qh = q.astype(np.float64)
    kk64 = k.astype(np.float64)
    out = np.zeros_like(qh)
    for h in range(qh.shape[0]):
        s = kk64 @ qh[h] * scale
        m = max(float(s.max()), float(sink[h]))
        p = np.exp(s - m)
        ps = np.exp(float(sink[h]) - m)
        out[h] = (p @ kk64) / (p.sum() + ps)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dbg", required=True, help="devdbg.npz from the engine")
    ap.add_argument("--cache", required=True, help="kv dump (.npy) of the same layer/run")
    ap.add_argument("--src", default="", help=".src.npz of the same run (adds the pure-rounding check)")
    ap.add_argument("--attn-rows", type=int, default=128)
    a = ap.parse_args()

    d = np.load(a.dbg)
    cache = np.load(a.cache)
    hd = int(cache.shape[1])
    q = np.asarray(d["q"], np.float32).reshape(-1)
    o_gpu = np.asarray(d["o_pre"], np.float32).reshape(-1)
    heads = q.size // hd
    q = q.reshape(heads, hd)
    o_gpu = o_gpu.reshape(heads, hd)
    sink = np.asarray(d["sink"], np.float32).reshape(-1)
    pos = int(np.asarray(d["pos"]).reshape(-1)[0]) if "pos" in d else 15
    win = int(np.asarray(d["win"]).reshape(-1)[0]) if "win" in d else 128
    # the debug dump is taken inside the compressor block, before _ncomp is
    # incremented, so its value is one behind the rows the attention read. The
    # cache dump is authoritative: rows beyond the 128 window are the compressed
    # rows that exist.
    ncomp = int(cache.shape[0]) - win if cache.shape[0] > win else 0
    scale = hd ** -0.5

    if cache.shape[0] < win + ncomp:
        raise SystemExit("cache has %d rows, need %d" % (cache.shape[0], win + ncomp))
    # kernel order: last `n` attention rows newest-first, then the compressed rows
    n = min(pos + 1, win)
    attn_idx = [(pos - r) % win for r in range(n)]
    comp_idx = [win + i for i in range(ncomp)]
    k = cache[attn_idx + comp_idx]

    o_np = attention(q, k, sink, pos, win, scale)
    diff = np.abs(o_np - o_gpu.astype(np.float64))
    denom = np.abs(o_gpu).max()
    print("layer debug: pos %d, ncomp %d, heads %d, hd %d, cache %s"
          % (pos, ncomp, q.shape[0], hd, cache.dtype))
    print("GPU o_pre vs NumPy from the SAME rows: max|diff| %.3e  (max|o| %.3e)  rel %.3e"
          % (diff.max(), denom, diff.max() / max(denom, 1e-30)))
    ok_read = diff.max() <= 1e-4 * max(denom, 1e-12)

    if a.src:
        s = np.load(a.src)
        src_attn, src_comp = s["attn"], s["comp"]
        if len(src_attn) < n or len(src_comp) < ncomp:
            print("src has attn %s comp %s, need %d and %d"
                  % (src_attn.shape, src_comp.shape, n, ncomp))
        else:
            # the exact pre-write rows in the same order: newest attention row first
            k_exact = np.concatenate([src_attn[[(pos - r) for r in range(n)]],
                                      src_comp[:ncomp]], axis=0).astype(np.float32)
            o_exact = attention(q, k_exact, sink, pos, win, scale)
            o_r16 = attention(q, k_exact.astype(np.float16).astype(np.float32), sink, pos, win, scale)
            d16 = np.abs(o_r16 - o_exact)
            print("pure f16 rounding at this layer: max|diff| %.3e (rel %.3e) over %d rows"
                  % (d16.max(), d16.max() / max(np.abs(o_exact).max(), 1e-30), n + ncomp))
            print("  -> the f16 cache's own effect, with the same q, is %.2e" % d16.max())
    print("READ PATH: %s" % ("GPU matches NumPy from its own cache" if ok_read
                             else "MISMATCH - the f16 read does not compute the same attention"))
    return 0 if ok_read else 1


if __name__ == "__main__":
    raise SystemExit(main())
