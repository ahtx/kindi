"""Full attention (10 of 40 layers) against the reference, over 5 positions (KV cache tested).

Run: python hip_moe/test_attn.py
"""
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
from kindi.qwen35moe_ref import Model

P = os.environ.get("KINDI_MOE_MODEL", r"E:\Unsloth-Ornith-1.5-35B-A3B-UD-Q4_K_XL.gguf")
LAYER = int(os.environ.get("KINDI_MOE_LAYER", "3"))
T = 5
CTX = 512


def rms(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def main():
    m = Model(P)
    K = Kernels()
    rng = np.random.RandomState(0)
    pre = "blk.%d." % LAYER
    W = m.w.get
    qw, kw, vw, ow = (W(pre + n).float() for n in ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight"))
    qn, kn = W(pre + "attn_q_norm.weight").float(), W(pre + "attn_k_norm.weight").float()
    nh, nkv, hd, rdim = int(m.nh), int(m.nkv), int(m.hd), int(m.rope_dim)
    invf = m.inv_freq.float()                       # (rdim/2,)
    half = rdim // 2
    scale = 1.0 / (hd ** 0.5)
    eps = float(m.eps)
    print("layer %d: nh=%d nkv=%d hd=%d rdim=%d eps=%.1e" % (LAYER, nh, nkv, hd, rdim, eps))

    def rope(x, pos):
        ang = (torch.tensor([float(pos)])[:, None].double() * m.inv_freq[None, :]).float()
        c, s = ang.cos()[:, None, :], ang.sin()[:, None, :]
        x1, x2, rest = x[..., :half], x[..., half:rdim], x[..., rdim:]
        return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s, rest], dim=-1)

    # reference: the model's attn math up to (and including) the output projection
    kc_ref, vc_ref = None, None
    xs = [torch.from_numpy((rng.randn(1, m.H).astype(np.float32) * 0.05)) for _ in range(T)]
    outs_ref = []
    for pos, x in enumerate(xs):
        qg = x @ qw.T
        qg = qg.view(1, nh, 2 * hd)
        q, gate = qg[..., :hd], qg[..., hd:].reshape(1, nh * hd)
        q = rms(q, qn, eps)
        k = rms((x @ kw.T).view(1, nkv, hd), kn, eps)
        v = (x @ vw.T).view(1, nkv, hd)
        q, k = rope(q, pos), rope(k, pos)
        kc_ref = k if kc_ref is None else torch.cat([kc_ref, k])
        vc_ref = v if vc_ref is None else torch.cat([vc_ref, v])
        rep = nh // nkv
        kk = kc_ref.repeat_interleave(rep, dim=1)
        vv = vc_ref.repeat_interleave(rep, dim=1)
        s = torch.einsum("thd,shd->hts", q, kk) * scale
        o = torch.einsum("hts,shd->thd", torch.softmax(s, -1), vv).reshape(1, -1)
        outs_ref.append((o * torch.sigmoid(gate)))
    y_ref = outs_ref[-1] @ ow.T

    # the kernel, the same projected q/k/v per step
    kc = cp.zeros((CTX, nkv, hd), dtype=cp.float32)
    vc = cp.zeros((CTX, nkv, hd), dtype=cp.float32)
    o = cp.empty(nh * hd, dtype=cp.float32)
    invfg = cp.asarray(invf.numpy())
    qng, kng = cp.asarray(qn.numpy()), cp.asarray(kn.numpy())
    times = []
    for pos, x in enumerate(xs):
        qg = (x @ qw.T).numpy(); kx = (x @ kw.T).numpy(); vx = (x @ vw.T).numpy()
        t0 = time.perf_counter()
        K.attn(cp.asarray(qg), cp.asarray(kx), cp.asarray(vx), qng, kng, invfg, pos, kc, vc, o,
               nh, nkv, hd, rdim, eps, scale)
        cp.cuda.runtime.deviceSynchronize()
        times.append(time.perf_counter() - t0)
    ok = cp.asnumpy(o)
    ref_last = outs_ref[-1].numpy()[0]
    rel = np.linalg.norm(ok - ref_last) / (np.linalg.norm(ref_last) + 1e-9)
    yk = ok[None] @ ow.numpy().T
    rel_y = np.linalg.norm(yk - y_ref.numpy()) / (np.linalg.norm(y_ref.numpy()) + 1e-9)
    print("attn out (gated): rel = %.7f  max |d| %.6f" % (rel, np.abs(ok - ref_last).max()))
    print("after attn_output: rel = %.7f" % rel_y)
    print("attn kernel: %.1f us/launch" % (1e6 * times[-1]))


if __name__ == "__main__":
    main()
