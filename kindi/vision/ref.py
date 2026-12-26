"""The fp32 CPU reference of the vision tower (torch), written from the spec in kindi/vision/__init__.py.

The papers leave four things open; each is an Options field. The defaults follow the reference implementation
(transformers' Qwen3.5 tower run as a black box on the same weights: first-token KL 0.000000 and top-1 60/60 on the
eval prompts):
  pos_interp    how the 48 x 48 position table is resized to the patch grid. DEFAULT "bilinear_ac": bilinear with
                align_corners True. Others: "bilinear", "bilinear_aa" (align_corners False with antialiasing: the
                closest to llama.cpp's tower), "bicubic", "bicubic_ac", "bicubic_aa", "nearest", "area"
  rope2d        the two-axis rotary positions in the attention. A head of hd dims rotates hd/2 frequency pairs:
                hd/4 for the patch row and hd/4 for the column. DEFAULT "rh_hw": rotate-half pairing (dim i with
                i + hd/2), row frequencies first. Others: "rh_wh" (column first), "pairs_hw" (adjacent pairs 2i, 2i+1),
                "none"
  rope_theta    the base of the rotary frequencies (10000)
  merger_gelu   "tanh" (DEFAULT) or "erf" for the merger MLP (the blocks use tanh: hidden_act gelu_pytorch_tanh)"""
import math

import numpy as np
import torch
import torch.nn.functional as F

from kindi.vision import preprocess as P


class Options(object):
    FIELDS = {"pos_interp": ("bilinear", "bilinear_ac", "bicubic", "bicubic_ac", "bilinear_aa", "bicubic_aa",
                             "nearest", "area"),
              "rope2d": ("rh_hw", "rh_wh", "pairs_hw", "none"),
              "merger_gelu": ("tanh", "erf")}

    def __init__(self, pos_interp="bilinear_ac", rope2d="rh_hw", rope_theta=10000.0, merger_gelu="tanh"):
        self.pos_interp, self.rope2d, self.rope_theta, self.merger_gelu = pos_interp, rope2d, rope_theta, merger_gelu
        for k, allowed in self.FIELDS.items():
            if getattr(self, k) not in allowed:
                raise ValueError("%s=%r: one of %s" % (k, getattr(self, k), ", ".join(allowed)))

    def as_dict(self):
        return {"pos_interp": self.pos_interp, "rope2d": self.rope2d, "rope_theta": self.rope_theta,
                "merger_gelu": self.merger_gelu}

    def __repr__(self):
        return "Options(%s)" % ", ".join("%s=%r" % kv for kv in sorted(self.as_dict().items()))


def _gelu(x, kind):
    return F.gelu(x, approximate="tanh" if kind == "tanh" else "none")


def pos_table(T, gh, gw, mode="bilinear"):
    """the position table resized to (gh, gw) patches: [gh, gw, D]"""
    s = T.side
    t = T.pos.reshape(s, s, T.D).permute(2, 0, 1)[None]          # [1, D, s, s]
    if (gh, gw) == (s, s):
        return t[0].permute(1, 2, 0)
    kind = mode.split("_")[0]
    if kind in ("nearest", "area"):
        r = F.interpolate(t, size=(gh, gw), mode=kind)
    else:
        r = F.interpolate(t, size=(gh, gw), mode=kind, align_corners=mode.endswith("_ac"),
                          antialias=mode.endswith("_aa"))
    return r[0].permute(1, 2, 0)


def rope_angles(pos, hd, theta=10000.0, order="rh_hw"):
    """pos int64 [N, 2] (row, col) -> angles float32 [N, hd/2]: per axis hd/4 frequencies theta^(-2k/(hd/2))"""
    q = hd // 4
    inv = 1.0 / (theta ** (torch.arange(0, q, dtype=torch.float64) * 2.0 / (hd // 2)))
    r = pos[:, 0:1].double() * inv
    c = pos[:, 1:2].double() * inv
    a = torch.cat([c, r], 1) if order == "rh_wh" else torch.cat([r, c], 1)
    return a.float()


def apply_rope(x, ang, order="rh_hw"):
    """x [N, heads, hd], ang [N, hd/2]"""
    if order == "none":
        return x
    cos, sin = torch.cos(ang)[:, None, :], torch.sin(ang)[:, None, :]
    if order.startswith("rh"):
        h = x.shape[-1] // 2
        x1, x2 = x[..., :h], x[..., h:]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)
    x1, x2 = x[..., 0::2], x[..., 1::2]                            # pairs
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x2 * cos + x1 * sin
    return out


def _ln(x, w, b, eps):
    return F.layer_norm(x, (x.shape[-1],), w, b, eps)


def block(T, b, x, ang, opt):
    N, D, H = x.shape[0], T.D, T.heads
    hd = D // H
    h = _ln(x, b["ln1_w"], b["ln1_b"], T.eps)
    qkv = (h @ b["qkv_w"].T + b["qkv_b"]).view(N, 3, H, hd)
    q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
    q, k = apply_rope(q, ang, opt.rope2d), apply_rope(k, ang, opt.rope2d)
    s = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(hd)
    a = torch.einsum("hqk,khd->qhd", torch.softmax(s, -1), v).reshape(N, D)
    x = x + a @ b["out_w"].T + b["out_b"]
    h = _ln(x, b["ln2_w"], b["ln2_b"], T.eps)
    return x + _gelu(h @ b["up_w"].T + b["up_b"], "tanh") @ b["down_w"].T + b["down_b"]


def merge(T, x, opt):
    """[N, D] patches in merge-window order -> [N/4, out]"""
    m2 = T.merge * T.merge
    h = _ln(x, T.post_w, T.post_b, T.eps).reshape(-1, m2 * T.D)
    return _gelu(h @ T.mm0_w.T + T.mm0_b, opt.merger_gelu) @ T.mm2_w.T + T.mm2_b


@torch.no_grad()
def encode_rows(T, rows, pos, gh, gw, opt=None, rows1=None, taps=None):
    """rows float32 [N, 3*p*p] (merge-window order), pos [N, 2] -> [N/4, out]. rows1: the second frame of a
    two-frame input (each frame meets its own half of the 3-D kernel); None for a still image. taps: a list that
    receives the patch embeddings and each block's output (for the card path's checks)."""
    opt = opt or Options()
    rows = torch.as_tensor(rows, dtype=torch.float32)
    pos = torch.as_tensor(pos, dtype=torch.int64)
    if rows1 is None:
        x = rows @ T.patch.T
    else:
        x = rows @ T.patch0.T + torch.as_tensor(rows1, dtype=torch.float32) @ T.patch1.T
    x = x + T.patch_b
    x = x + pos_table(T, gh, gw, opt.pos_interp)[pos[:, 0], pos[:, 1]]
    if taps is not None:
        taps.append(x.clone())
    ang = rope_angles(pos, T.head_dim, opt.rope_theta, opt.rope2d)
    for b in T.blocks:
        x = block(T, b, x, ang, opt)
        if taps is not None:
            taps.append(x.clone())
    return merge(T, x, opt)


def encode_image(T, img, opt=None, min_px=P.MIN_PIXELS, max_px=P.MAX_PIXELS, taps=None):
    """RGB uint8 [H, W, 3] -> (embeddings [n, out], (gh/2, gw/2) merged grid)"""
    img = P.prepare(img, min_px, max_px, T.patch_size, T.merge)
    rows, pos, (gh, gw) = P.patches(img, T.mean, T.std, T.patch_size, T.merge)
    e = encode_rows(T, rows, pos, gh, gw, opt, taps=taps)
    return e, (gh // T.merge, gw // T.merge)


def main(argv=None):
    """python -m kindi.vision.ref MMPROJ IMAGE [max_tokens]: encode one image, print the shape and a checksum"""
    import sys
    import time
    from kindi.vision import mmproj
    a = sys.argv[1:] if argv is None else argv
    if len(a) < 2:
        print(main.__doc__)
        return 2
    T = mmproj.load(a[0])
    print(T.describe())
    img = P.decode(open(a[1], "rb").read())
    mx = P.budget_pixels(int(a[2])) if len(a) > 2 else P.MAX_PIXELS
    t0 = time.time()
    e, g = encode_image(T, img, max_px=mx)
    print("image %dx%d -> grid %dx%d, %d tokens x %d, %.2f s, sum %.6f, |e| %.4f" % (
        img.shape[1], img.shape[0], g[1], g[0], e.shape[0], e.shape[1], time.time() - t0, float(e.sum()),
        float(e.norm() / math.sqrt(e.numel()))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
