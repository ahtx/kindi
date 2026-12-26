"""The vision tower on a card (torch): the same spec and options as kindi/vision/ref.py, with the weights resident.

Precision: on cards with fp16 tensor cores (sm_70+) the matrix products run in fp16 with fp32 accumulation; on
Pascal and older, and in the exact mode (KINDI_FAST=0), they run in fp32 (fp16 arithmetic is slow on Pascal). Either way the residual stream and the LayerNorms
stay in fp32. The fp32 path reproduces the reference (cosine 1.0000000 on the GTX 1080). The fp16 path's activation
rounding gives cosine 0.9997-0.99999 on the encoder output, and the language model's next-token distribution stays at
the engines' noise floor (VALIDATION.md, M3). KINDI_VISION_DTYPE (auto | fp16 | fp32) overrides the choice.

The attention is non-causal over the whole image with the two-axis rotary positions applied to q and k first. It runs
through torch's fused scaled-dot-product attention, which never forms the N x N score matrix (a 4,096-patch image would
need 12 heads x 4096^2 x 4 B = 805 MB for it).

  t = GpuTower(tower, device="cuda:0")      # tower: kindi.vision.mmproj.Tower
  emb = t.encode_rows(rows, pos, gh, gw)    # [N/4, out] fp32 on the card
  emb, grid = t.encode_image(img)           # RGB uint8 -> embeddings, merged grid"""
import math

import numpy as np
import torch
import torch.nn.functional as F

from kindi.vision import preprocess as P
from kindi.vision import ref as R


def default_dtype(device):
    """fp16 on sm_70+ (tensor cores) in fast mode, fp32 below and in the exact mode (KINDI_FAST=0: the reference's
    own arithmetic, cosine 1.0000000 on the 1080). KINDI_VISION_DTYPE=fp32 / fp16 forces one."""
    import os
    d = torch.device(device)
    want = os.environ.get("KINDI_VISION_DTYPE", "auto")
    if want == "fp32" or d.type != "cuda":
        return torch.float32
    if want == "auto" and os.environ.get("KINDI_FAST", "1") == "0":
        return torch.float32
    if want == "fp16":
        return torch.float16
    major, _ = torch.cuda.get_device_capability(d)
    return torch.float16 if major >= 7 else torch.float32


class GpuTower(object):
    def __init__(self, T, device="cuda:0", dtype=None, opt=None):
        self.T = T
        self.dev = torch.device(device)
        self.dtype = dtype or default_dtype(self.dev)
        self.opt = opt or R.Options()
        dt, dev = self.dtype, self.dev
        w = lambda t: t.to(dev, dt).contiguous()                      # noqa: E731  matrices: compute dtype
        f = lambda t: t.to(dev, torch.float32).contiguous()           # noqa: E731  biases, norms: fp32
        self.patch, self.patch0, self.patch1 = w(T.patch), w(T.patch0), w(T.patch1)
        self.patch_b = f(T.patch_b)
        self.pos = f(T.pos)
        self.blocks = []
        for b in T.blocks:
            self.blocks.append({"ln1_w": f(b["ln1_w"]), "ln1_b": f(b["ln1_b"]), "qkv_w": w(b["qkv_w"]),
                                "qkv_b": w(b["qkv_b"]), "out_w": w(b["out_w"]), "out_b": f(b["out_b"]),
                                "ln2_w": f(b["ln2_w"]), "ln2_b": f(b["ln2_b"]), "up_w": w(b["up_w"]),
                                "up_b": w(b["up_b"]), "down_w": w(b["down_w"]), "down_b": f(b["down_b"])})
        self.post_w, self.post_b = f(T.post_w), f(T.post_b)
        self.mm0_w, self.mm0_b = w(T.mm0_w), w(T.mm0_b)
        self.mm2_w, self.mm2_b = w(T.mm2_w), f(T.mm2_b)
        self._pos_cache = {}

    def nbytes(self):
        n = 0
        for v in [self.patch, self.patch0, self.patch1, self.patch_b, self.pos, self.post_w, self.post_b,
                  self.mm0_w, self.mm0_b, self.mm2_w, self.mm2_b]:
            n += v.numel() * v.element_size()
        for b in self.blocks:
            n += sum(v.numel() * v.element_size() for v in b.values())
        return n

    def _pos_table(self, gh, gw):
        k = (gh, gw)
        if k not in self._pos_cache:
            s, D = self.T.side, self.T.D
            t = self.pos.reshape(s, s, D).permute(2, 0, 1)[None]
            if (gh, gw) == (s, s):
                r = t[0]
            else:
                mode = self.opt.pos_interp
                kind = mode.split("_")[0]
                if kind in ("nearest", "area"):
                    r = F.interpolate(t, size=(gh, gw), mode=kind)[0]
                else:
                    r = F.interpolate(t, size=(gh, gw), mode=kind, align_corners=mode.endswith("_ac"),
                                      antialias=mode.endswith("_aa"))[0]
            if len(self._pos_cache) > 32:
                self._pos_cache.clear()
            self._pos_cache[k] = r.permute(1, 2, 0).reshape(gh * gw, D).contiguous()
        return self._pos_cache[k]

    def _rope(self, pos):
        """cos, sin [N, 1, hd/2] in the compute dtype (rotate-half layouts) for the patch positions"""
        ang = R.rope_angles(pos, self.T.head_dim, self.opt.rope_theta, self.opt.rope2d).to(self.dev)
        return torch.cos(ang)[:, None, :].to(self.dtype), torch.sin(ang)[:, None, :].to(self.dtype)

    def _apply_rope(self, x, cos, sin):
        o = self.opt.rope2d
        if o == "none":
            return x
        if o.startswith("rh"):
            h = x.shape[-1] // 2
            x1, x2 = x[..., :h], x[..., h:]
            return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1).flatten(-2)

    def _block(self, b, x, cos, sin):
        T, dt = self.T, self.dtype
        N, D, H = x.shape[0], T.D, T.heads
        hd = D // H
        h = F.layer_norm(x, (D,), b["ln1_w"], b["ln1_b"], T.eps).to(dt)
        qkv = torch.addmm(b["qkv_b"], h, b["qkv_w"].t()).view(N, 3, H, hd)
        q = self._apply_rope(qkv[:, 0], cos, sin)
        k = self._apply_rope(qkv[:, 1], cos, sin)
        v = qkv[:, 2]
        a = F.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None],
                                           v.transpose(0, 1)[None])          # [1, H, N, hd]
        a = a[0].transpose(0, 1).reshape(N, D)
        x = x + torch.addmm(b["out_b"].to(dt), a, b["out_w"].t()).float()
        h = F.layer_norm(x, (D,), b["ln2_w"], b["ln2_b"], T.eps).to(dt)
        u = F.gelu(torch.addmm(b["up_b"], h, b["up_w"].t()), approximate="tanh")
        return x + torch.addmm(b["down_b"].to(dt), u, b["down_w"].t()).float()

    @torch.no_grad()
    def encode_rows(self, rows, pos, gh, gw, rows1=None, taps=None):
        """rows [N, 3*p*p] (merge-window order, numpy or tensor), pos [N, 2] -> [N/4, out] fp32 on the card"""
        T, dt, dev = self.T, self.dtype, self.dev
        rows = torch.as_tensor(rows).to(dev, dt, non_blocking=True)
        pos = torch.as_tensor(pos, dtype=torch.int64)
        if rows1 is None:
            x = (rows @ self.patch.t()).float()
        else:
            r1 = torch.as_tensor(rows1).to(dev, dt)
            x = (rows @ self.patch0.t()).float() + (r1 @ self.patch1.t()).float()
        pd = pos.to(dev)
        x = x + self.patch_b + self._pos_table(gh, gw)[pd[:, 0] * gw + pd[:, 1]]
        if taps is not None:
            taps.append(x.clone())
        cos, sin = self._rope(pos)
        for b in self.blocks:
            x = self._block(b, x, cos, sin)
            if taps is not None:
                taps.append(x.clone())
        m2 = T.merge * T.merge
        h = F.layer_norm(x, (T.D,), self.post_w, self.post_b, T.eps).reshape(-1, m2 * T.D).to(dt)
        g = F.gelu(torch.addmm(self.mm0_b, h, self.mm0_w.t()),
                   approximate="tanh" if self.opt.merger_gelu == "tanh" else "none")
        return torch.addmm(self.mm2_b.to(dt), g, self.mm2_w.t()).float()

    def encode_image(self, img, min_px=P.MIN_PIXELS, max_px=P.MAX_PIXELS, taps=None):
        img = P.prepare(img, min_px, max_px, self.T.patch_size, self.T.merge)
        rows, pos, (gh, gw) = P.patches(img, self.T.mean, self.T.std, self.T.patch_size, self.T.merge)
        e = self.encode_rows(rows, pos, gh, gw, taps=taps)
        return e, (gh // self.T.merge, gw // self.T.merge)


def cosine(a, b):
    a, b = a.double().flatten().cpu(), b.double().flatten().cpu()
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))
