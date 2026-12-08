"""A numpy reference of a Ternary-Bonsai model's layer 0 (a Gated DeltaNet layer) from the GGUF, with the same
intermediate names as the Arc engine's debug dump (kindi.arc.bonsairun --taps OUT -> OUT_l0.npz): compares each
stage, so a mismatch points at one kernel or one piece of wiring.

python -m kindi.arc.bonsairef MODEL.gguf ARC_l0.npz [--ids 760,12515,...] [--cpu CPU_taps.npy]

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import sys

import numpy as np

from kindi.arc import ref
from kindi.convert import trits_from_raw
from kindi.gguf import GGUF

PTQ1_0, F32, BF16 = 143, 0, 30


class G(object):
    def __init__(self, path):
        self.g = GGUF(path)
        self.kv = self.g.kv
        self.t = {n: (ne, ty, self.g.data_start + off) for n, ne, ty, off in self.g.tensors}
        self.f = open(path, "rb")

    def raw(self, name):
        ne, ty, off = self.t[name]
        n = int(np.prod(ne))
        nb = n * 4 if ty == F32 else n * 2 if ty == BF16 else n // 128 * 28
        self.f.seek(off)
        return np.frombuffer(self.f.read(nb), np.uint8), ne, ty

    def mat(self, name, rows=None):
        b, ne, ty = self.raw(name)
        if ty == F32:
            return b.view(np.float32).reshape(ne[1], ne[0]).astype(np.float64)
        if ty == BF16:
            return (b.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(ne[1], ne[0]).astype(np.float64)
        K, R = ne[0], ne[1]
        blk = b.reshape(-1, 28)
        if rows is not None:
            blk = blk.reshape(R, K // 128, 28)[rows].reshape(-1, 28)
            R = len(rows)
        d = blk[:, 26:28].copy().view(np.float16).astype(np.float64)
        return ((trits_from_raw(blk).astype(np.float64) - 1) * d).reshape(R, K)

    def vec(self, name):
        b, ne, ty = self.raw(name)
        if ty == BF16:
            return (b.view(np.uint16).astype(np.uint32) << 16).view(np.float32).astype(np.float64)
        return b.view(np.float32).astype(np.float64)


def had(x, s, HB, post=False):
    n = x.shape[-1]
    H = np.array([[1.0]])
    while H.shape[0] < HB:
        H = np.block([[H, H], [H, -H]])
    y = np.empty_like(x)
    for b in range(n // HB):
        sl = slice(b * HB, (b + 1) * HB)
        y[..., sl] = ((x[..., sl] @ H.T) / np.sqrt(HB) * s[sl]) if post else ((x[..., sl] * s[sl]) @ H.T / np.sqrt(HB))
    return y


def rms(x, w, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def layer0(path, ids):
    m = G(path)
    kv = m.kv
    a = lambda k: kv["qwen35." + k]               # noqa: E731
    H, F, eps = a("embedding_length"), a("feed_forward_length"), float(a("attention.layer_norm_rms_epsilon"))
    NK, DK, NV = a("ssm.group_count"), a("ssm.state_size"), a("ssm.time_step_rank")
    DV = a("ssm.inner_size") // NV
    C = 2 * NK * DK + NV * DV
    HB = int(kv["prism.hadamard.block_size"])
    widths = [int(w) for w in kv["prism.hadamard.sign_widths"]]
    vals = np.asarray(kv["prism.hadamard.sign_values"], np.float64)
    sg, o = {}, 0
    for w in widths:
        sg[w] = vals[o:o + w]
        o += w
    out = {}
    T = len(ids)
    E = m.mat("token_embd.weight", rows=list(ids))
    out["embed_raw"] = E
    h = had(E, sg[H], HB, post=True)
    out["embed"] = h.copy()
    p = "blk.0."
    xn = rms(h, m.vec(p + "attn_norm.weight"), eps)
    out["norm_x"] = xn
    xr = had(xn, sg[H], HB)
    out["norm_rot"] = xr
    Win = np.concatenate([m.mat(p + "attn_qkv.weight"), m.mat(p + "attn_gate.weight")])
    pr = xr @ Win.T
    ab = xn @ np.concatenate([m.mat(p + "ssm_beta.weight"), m.mat(p + "ssm_alpha.weight")]).T
    out["proj"] = np.concatenate([pr, ab], 1)
    cw = m.vec(p + "ssm_conv1d.weight").reshape(C, 4)
    qkv = np.concatenate([np.zeros((3, C)), pr[:, :C]])
    conv = sum(cw[:, j] * qkv[j:j + T] for j in range(4))
    conv = conv / (1 + np.exp(-conv))
    z = pr[:, C:C + NV * DV].reshape(T, NV, DV)
    beta, alpha = ab[:, :NV], ab[:, NV:]
    Oraw, _, _ = ref.gdn(conv, NK, NV, DK, DV, beta, alpha, m.vec(p + "ssm_a"), m.vec(p + "ssm_dt.bias"),
                         np.zeros((NV, DK, DV)))
    o = ref.gdn_norm(Oraw, z, m.vec(p + "ssm_norm.weight"), eps)
    rep = NV // NK
    if rep > 1:                                     # the grouped v-head order ssm_out expects (kcpu.c)
        o3 = o.reshape(T, NV, DV)
        src = [g // rep + NK * (g % rep) for g in range(NV)]
        o = o3[:, src].reshape(T, NV * DV)
    out["mix_out"] = o
    orot = had(o, sg[NV * DV], HB)
    out["mix_rot"] = orot
    h = h + orot @ m.mat(p + "ssm_out.weight").T
    xn2 = rms(h, m.vec(p + "post_attention_norm.weight"), eps)
    out["norm_x_ffn"] = xn2
    xr2 = had(xn2, sg[H], HB)
    out["norm_rot_ffn"] = xr2
    gu = xr2 @ np.concatenate([m.mat(p + "ffn_gate.weight"), m.mat(p + "ffn_up.weight")]).T
    out["gu"] = gu
    sw = gu[:, :F] / (1 + np.exp(-gu[:, :F])) * gu[:, F:]
    out["swiglu"] = sw
    swr = had(sw, sg[F], HB)
    out["swiglu_rot"] = swr
    h = h + swr @ m.mat(p + "ffn_down.weight").T
    out["h1"] = h
    return out


def main(argv):
    path, arc = argv[0], argv[1]
    ids = [int(x) for x in (argv[argv.index("--ids") + 1] if "--ids" in argv else "760,12515,369,6105,1521").split(",")]
    R = layer0(path, ids)
    A = np.load(arc) if arc != "-" else {"files": []}
    A = A if arc != "-" else type("E", (), {"files": []})()
    order = ["embed_raw", "embed", "norm_x", "norm_rot", "proj", "mix_out", "mix_rot", "norm_x_ffn", "norm_rot_ffn",
             "gu", "swiglu", "swiglu_rot"]
    keys = sorted(A.files)
    for k, name in zip(keys, order):
        r = R[name].reshape(-1)
        g = A[k][:r.size]
        e = np.abs(g - r).max() / (np.abs(r).max() + 1e-30)
        print("%-16s %-14s rel max diff %.3g  |ref| %.3g  |arc| %.3g" % (k, name, e, np.abs(r).max(), np.abs(g).max()))
    if "--cpu" in argv:
        c = np.load(argv[argv.index("--cpu") + 1])
        e = np.abs(R["h1"] - c[1]).max() / np.abs(c[1]).max()
        print("numpy layer-0 output vs the CPU engine's tap 1: rel max diff %.3g" % e)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
