"""Gated DeltaNet (30 of 40 layers) against the reference recurrence, two steps (state path tested).

Run: python hip_moe/test_gdn.py
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import torch
import torch.nn.functional as F

from kindi_hip import install
install()
import cupy as cp

from hip_moe.moe import Kernels
from kindi.qwen35moe_ref import Model

P = os.environ.get("KINDI_MOE_MODEL", r"E:\Unsloth-Ornith-1.5-35B-A3B-UD-Q4_K_XL.gguf")
LAYER = int(os.environ.get("KINDI_MOE_LAYER", "0"))


def main():
    m = Model(P)
    K = Kernels()
    rng = np.random.RandomState(0)
    pre = "blk.%d." % LAYER
    W = m.w.get
    qkv_w = W(pre + "attn_qkv.weight").float()
    z_w = W(pre + "attn_gate.weight").float()
    b_w = W(pre + "ssm_beta.weight").float()
    a_w = W(pre + "ssm_alpha.weight").float()
    cw = W(pre + "ssm_conv1d.weight").float()
    ssma = W(pre + "ssm_a").float()
    dtb = W(pre + "ssm_dt.bias").float()
    norm = W(pre + "ssm_norm.weight").float()
    nk, nv, dk, kv = int(m.ssm_groups), int(m.ssm_heads), int(m.ssm_state), int(m.ssm_state)
    dv = norm.numel()
    C = qkv_w.shape[0]
    kw = cw.shape[1]
    eps = float(m.eps)
    rep = nv // nk
    print("layer %d: nk=%d nv=%d dk=%d dv=%d C=%d kw=%d eps=%.1e" % (LAYER, nk, nv, dk, dv, C, kw, eps))

    # reference: the model's gdn math up to the gated norm (qwen4exp_ref.Model.gdn, before ssm_out)
    def ref_step(x, S, prev):
        qkv = x @ qkv_w.T
        z = x @ z_w.T
        b = x @ b_w.T
        a = x @ a_w.T
        qkv = torch.cat([torch.zeros(kw - 1, C) if prev is None else prev, qkv])
        prev = qkv[-(kw - 1):].clone()
        qkv = F.silu(F.conv1d(qkv.T[None], cw[:, None, :], groups=cw.shape[0]))[0].T
        q, kk, v = torch.split(qkv, [nk * dk, nk * dk, nv * dv], dim=-1)
        q = q.reshape(1, nk, dk); kk = kk.reshape(1, nk, dk); v = v.reshape(1, nv, dv)
        q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) / (dk ** 0.5)
        kk = kk * torch.rsqrt((kk * kk).sum(-1, keepdim=True) + 1e-6)
        q, kk = q.repeat(1, rep, 1), kk.repeat(1, rep, 1)
        beta = torch.sigmoid(b)
        g = ssma * F.softplus(a + dtb)
        S = torch.zeros(nv, dk, dv) if S is None else S
        out = torch.zeros(1, nv, dv)
        for t in range(1):
            S = S * g[t].exp()[:, None, None]
            mem = (S * kk[t][:, :, None]).sum(1)
            delta = (v[t] - mem) * beta[t][:, None]
            S = S + kk[t][:, :, None] * delta[:, None, :]
            out[t] = (S * q[t][:, :, None]).sum(1)
        o = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + eps) * norm
        o = o * (z.view(1, nv, dv) * torch.sigmoid(z.view(1, nv, dv)))
        return o.reshape(1, -1), S, prev

    S_ref, prev_ref = None, None
    S_k = cp.zeros((nv, dk, dv), dtype=cp.float32)
    prev_k = cp.zeros((max(kw - 1, 1), C), dtype=cp.float32)
    o = cp.empty(nv * dv, dtype=cp.float32)
    times = []
    for step in range(2):
        x = torch.from_numpy((rng.randn(1, m.H).astype(np.float32) * 0.05))
        o_ref, S_ref, prev_ref = ref_step(x, S_ref, prev_ref)
        xg = cp.asarray(x.numpy())
        qkv = cp.asarray((x @ qkv_w.T).numpy()); z = cp.asarray((x @ z_w.T).numpy())
        b = cp.asarray((x @ b_w.T).numpy()); a = cp.asarray((x @ a_w.T).numpy())
        cwg = cp.asarray(cw.numpy()); ssg = cp.asarray(ssma.numpy()); dtg = cp.asarray(dtb.numpy())
        ng = cp.asarray(norm.numpy())
        t0 = time.perf_counter()
        K.gdn(qkv, z, b, a, cwg, prev_k, kw, ssg, dtg, ng, S_k, o, nk, nv, dk, dv, C, eps)
        cp.cuda.runtime.deviceSynchronize()
        times.append(time.perf_counter() - t0)
        yk = cp.asnumpy(o)
        rel = np.linalg.norm(yk - o_ref.numpy()[0]) / (np.linalg.norm(o_ref.numpy()) + 1e-9)
        print("step %d: rel = %.7f  max |d| %.6f" % (step, rel, np.abs(yk - o_ref.numpy()[0]).max()))
    print("kernel time per GDN step: %.1f us (30 layers eager: %.2f ms/token)" % (
        1e6 * times[-1], 30 * 1000 * times[-1]))


if __name__ == "__main__":
    main()
