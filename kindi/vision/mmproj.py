"""The vision tower's weights, as fp32 torch tensors, from an mmproj GGUF (general.architecture "clip", projector
"qwen3vl_merger") or from a safetensors checkpoint that holds the tower under one prefix (Dexter-1:
model.vlm_with_expert.vlm.model.visual.).

Tower fields (D = width):
  patch0, patch1  [D, 3*16*16]   the 3-D patch kernel's two frames, columns in (channel, row, col) order
  patch           [D, 3*16*16]   patch0 + patch1: a still image is two identical frames, so one product does it
  patch_b         [D]
  pos             [n_pos, D]     the learned position table (n_pos = side^2, side 48)
  blocks          per block: ln1_w/b, qkv_w [3D, D], qkv_b, out_w [D, D], out_b, ln2_w/b, up_w [F, D], up_b,
                  down_w [D, F], down_b
  post_w, post_b  [D]            the LayerNorm before the 2 x 2 merge
  mm0_w [4D, 4D], mm0_b, mm2_w [out, 4D], mm2_b   the merger MLP"""
import json
import math
import mmap
import struct

import numpy as np
import torch

from kindi import qwen4exp_quant as Q
from kindi.gguf import GGUF

DEXTER_PREFIX = "model.vlm_with_expert.vlm.model.visual."


class Tower(object):
    def __init__(self):
        self.blocks = []

    @property
    def size(self):
        """"S", "M" or "L" by width; other widths are named by their numbers"""
        return {768: "S", 1024: "M", 1152: "L"}.get(self.D, "%dx%d" % (self.D, self.depth))

    @property
    def head_dim(self):
        return self.D // self.heads

    @property
    def side(self):
        return int(round(math.sqrt(self.pos.shape[0])))

    def finish(self):
        self.depth = len(self.blocks)
        self.F = self.blocks[0]["up_w"].shape[0]
        self.out = self.mm2_w.shape[0]
        self.patch = self.patch0 + self.patch1
        if self.side ** 2 != self.pos.shape[0]:
            raise ValueError("the position table has %d rows, not a square grid" % self.pos.shape[0])
        if self.D % self.heads:
            raise ValueError("width %d is not a multiple of %d heads" % (self.D, self.heads))
        if self.mm0_w.shape != (4 * self.D, 4 * self.D):
            raise ValueError("merger fc1 is %s, expected 4D x 4D" % (tuple(self.mm0_w.shape),))
        return self

    def describe(self):
        return ("vision tower %s: width %d, %d blocks, %d heads of %d, FFN %d, patch %d, merge %d, out %d, "
                "position grid %dx%d" % (self.size, self.D, self.depth, self.heads, self.head_dim, self.F,
                                        self.patch_size, self.merge, self.out, self.side, self.side))


# ------------------------------------------------------------------------------------------------ GGUF
class _GG(object):
    def __init__(self, path):
        self.g = GGUF(path)
        self.fh = open(path, "rb")
        self.mm = mmap.mmap(self.fh.fileno(), 0, access=mmap.ACCESS_READ)
        self.t = {name: (ne, ty, self.g.data_start + off) for name, ne, ty, off in self.g.tensors}

    def get(self, name):
        """fp32 tensor with the dims slowest first (GGUF ne is fastest first)"""
        ne, ty, base = self.t[name]
        n = int(np.prod(ne))
        a = Q.decode(ty, self.mm[base:base + Q.nbytes(ty, n)], n)
        return torch.from_numpy(np.array(a, np.float32).reshape(list(reversed(ne))))

    def close(self):
        self.mm.close()
        self.fh.close()


def is_mmproj(path):
    try:
        kv = GGUF(path).kv
    except (OSError, ValueError):
        return False
    return kv.get("general.architecture") == "clip" and bool(kv.get("clip.has_vision_encoder"))


def load_gguf(path):
    f = _GG(path)
    try:
        kv = f.g.kv
        if kv.get("general.architecture") != "clip":
            raise ValueError("%s: not an mmproj file (architecture %r)" % (path, kv.get("general.architecture")))
        pt = kv.get("clip.projector_type")
        if pt != "qwen3vl_merger":
            raise ValueError("%s: projector %r is not supported (qwen3vl_merger only)" % (path, pt))
        deep = kv.get("clip.vision.is_deepstack_layers") or []
        if any(deep):
            raise ValueError("%s: DeepStack layers are not supported" % path)
        T = Tower()
        T.source = path
        T.D = kv["clip.vision.embedding_length"]
        T.heads = kv["clip.vision.attention.head_count"]
        T.patch_size = kv["clip.vision.patch_size"]
        T.merge = kv.get("clip.vision.spatial_merge_size", 2)
        T.eps = float(kv.get("clip.vision.attention.layer_norm_epsilon", 1e-6))
        T.mean = list(kv.get("clip.vision.image_mean", [0.5] * 3))
        T.std = list(kv.get("clip.vision.image_std", [0.5] * 3))
        p = T.patch_size
        k0 = f.get("v.patch_embd.weight")                 # [D, 3, p, p]
        k1 = f.get("v.patch_embd.weight.1") if "v.patch_embd.weight.1" in f.t else torch.zeros_like(k0)
        T.patch0 = k0.reshape(T.D, 3 * p * p).contiguous()
        T.patch1 = k1.reshape(T.D, 3 * p * p).contiguous()
        T.patch_b = f.get("v.patch_embd.bias")
        T.pos = f.get("v.position_embd.weight")           # [n_pos, D]
        n = kv["clip.vision.block_count"]
        names = (("ln1_w", "ln1.weight"), ("ln1_b", "ln1.bias"), ("qkv_w", "attn_qkv.weight"),
                 ("qkv_b", "attn_qkv.bias"), ("out_w", "attn_out.weight"), ("out_b", "attn_out.bias"),
                 ("ln2_w", "ln2.weight"), ("ln2_b", "ln2.bias"), ("up_w", "ffn_up.weight"), ("up_b", "ffn_up.bias"),
                 ("down_w", "ffn_down.weight"), ("down_b", "ffn_down.bias"))
        for l in range(n):
            T.blocks.append({k: f.get("v.blk.%d.%s" % (l, g)) for k, g in names})
        T.post_w, T.post_b = f.get("v.post_ln.weight"), f.get("v.post_ln.bias")
        T.mm0_w, T.mm0_b = f.get("mm.0.weight"), f.get("mm.0.bias")
        T.mm2_w, T.mm2_b = f.get("mm.2.weight"), f.get("mm.2.bias")
        proj = kv.get("clip.vision.projection_dim")
        T.finish()
        if proj and proj != T.out:
            raise ValueError("%s: projection_dim %d but the merger gives %d" % (path, proj, T.out))
        return T
    finally:
        f.close()


# ------------------------------------------------------------------------------------------------ safetensors
_ST = {"F32": np.float32, "F16": np.float16}


class _ST_File(object):
    def __init__(self, path):
        self.fh = open(path, "rb")
        n = struct.unpack("<Q", self.fh.read(8))[0]
        self.h = json.loads(self.fh.read(n))
        self.h.pop("__metadata__", None)
        self.base = 8 + n
        self.mm = mmap.mmap(self.fh.fileno(), 0, access=mmap.ACCESS_READ)

    def get(self, name):
        e = self.h[name]
        s, t = e["data_offsets"]
        raw = self.mm[self.base + s:self.base + t]
        if e["dtype"] == "BF16":
            a = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
        else:
            a = np.frombuffer(raw, _ST[e["dtype"]]).astype(np.float32)
        return torch.from_numpy(a.reshape(e["shape"]).copy())

    def close(self):
        self.mm.close()
        self.fh.close()


def load_safetensors(path, prefix=DEXTER_PREFIX, heads=None, eps=1e-6):
    """heads: from the checkpoint's config (vision_config.num_heads); the tensors do not carry it"""
    if heads is None:
        raise ValueError("heads must come from the checkpoint's vision_config.num_heads")
    f = _ST_File(path)
    try:
        g = lambda k: f.get(prefix + k)       # noqa: E731
        T = Tower()
        T.source = path
        k = g("patch_embed.proj.weight")       # [D, 3, 2, p, p]
        T.D, T.patch_size = k.shape[0], k.shape[-1]
        T.heads, T.merge, T.eps = heads, 2, eps
        T.mean, T.std = [0.5] * 3, [0.5] * 3
        T.patch0 = k[:, :, 0].reshape(T.D, -1).contiguous()
        T.patch1 = k[:, :, 1].reshape(T.D, -1).contiguous()
        T.patch_b = g("patch_embed.proj.bias")
        T.pos = g("pos_embed.weight")
        l = 0
        while (prefix + "blocks.%d.norm1.weight" % l) in f.h:
            b = "blocks.%d." % l
            T.blocks.append({"ln1_w": g(b + "norm1.weight"), "ln1_b": g(b + "norm1.bias"),
                             "qkv_w": g(b + "attn.qkv.weight"), "qkv_b": g(b + "attn.qkv.bias"),
                             "out_w": g(b + "attn.proj.weight"), "out_b": g(b + "attn.proj.bias"),
                             "ln2_w": g(b + "norm2.weight"), "ln2_b": g(b + "norm2.bias"),
                             "up_w": g(b + "mlp.linear_fc1.weight"), "up_b": g(b + "mlp.linear_fc1.bias"),
                             "down_w": g(b + "mlp.linear_fc2.weight"), "down_b": g(b + "mlp.linear_fc2.bias")})
            l += 1
        T.post_w, T.post_b = g("merger.norm.weight"), g("merger.norm.bias")
        T.mm0_w, T.mm0_b = g("merger.linear_fc1.weight"), g("merger.linear_fc1.bias")
        T.mm2_w, T.mm2_b = g("merger.linear_fc2.weight"), g("merger.linear_fc2.bias")
        return T.finish()
    finally:
        f.close()


def load(path, **kw):
    """an mmproj GGUF or a safetensors checkpoint (by the file's first bytes)"""
    with open(path, "rb") as fh:
        magic = fh.read(4)
    if magic == b"GGUF":
        return load_gguf(path)
    return load_safetensors(path, **kw)
