"""Molmo3 image preprocessing (a port of transformers' Molmo2ImageProcessor and Molmo3 get_image_position_ids).

One RGB image (uint8 HWC) -> what the Molmo3 vision tower and adapter take:
  pixel_values        [crops, patches, 14*14*3]   float32: the low-resolution whole image first, then the high-res
                                                   overlapping crops, each cut into 14x14 patches (row, col, RGB)
  image_token_pooling [tokens, 4]                int64: per pooled output token, the 4 patch indices of its 2x2
                                                   window (-1 pads): the low-res view's tokens, then the crops'
  image_grids         [4]                        int64: (low-res rows, low-res cols, crop rows, crop cols) of the
                                                   pooled grids
  image_num_crops     int                        the low-res view plus the crops (<= max_crops)
  image_position_ids  [crops, patches, 3]        int64: (time, row, column) of each ViT patch: time 0 for the
                                                   low-res view, 1 for the crops, zeros for the overlap margins

Parameters (the model's processor_config.json): size 378, patch 14, pooling 2x2, max_crops 8, overlap margins 4.
The resize is torchvision's bilinear (resample 2 = PIL BILINEAR) on a float tensor, rounded and clamped to 0..255, then rescaled by 1/255 and
normalised with mean 0.5, std 0.5 (the same operations as the Hugging Face processor; checked against it in
tests/test_ai2_molmo3_vision.py)."""
import itertools

import torch
import torch.nn.functional as F

PATCH_SIZE = 14
CROP_SIZE = 378
POOLING = (2, 2)
MAX_CROPS = 8
OVERLAP_MARGINS = (4, 4)
CHANNELS = 3


def select_tiling(height, width, patch_size, max_num_crops):
    """(tiling_h, tiling_w): the tile count whose scaled canvas needs the least enlargement of the image (ties: fewer
    tiles, then the shorter height); the Transformers select_tiling, in plain floats"""
    tilings = [(th, tw) for th, tw in itertools.product(range(1, max_num_crops + 1), repeat=2) if th * tw <= max_num_crops]
    tilings.sort(key=lambda x: (x[0] * x[1], x[0]))
    div = lambda a, b: float("inf") if b == 0 else a / b   # noqa: E731  (Transformers divides in a tensor: x / 0 = inf)
    scales = [min(div(th * patch_size, height), div(tw * patch_size, width)) for th, tw in tilings]
    if all(s < 1 for s in scales):
        best = max(range(len(scales)), key=lambda i: (scales[i], -i))
    else:
        masked = [10e9 if s < 1.0 else s for s in scales]
        best = min(range(len(masked)), key=lambda i: (masked[i], i))
    return tilings[best]


def compute_crop_geometry(height, width, max_crops=MAX_CROPS, overlap_margins=OVERLAP_MARGINS, crop_size=CROP_SIZE,
                          patch_size=PATCH_SIZE):
    """(tiling_h, tiling_w, canvas_height, canvas_width) for one image"""
    left, right = overlap_margins
    crop_patches = crop_size // patch_size
    window_size = (crop_patches - (left + right)) * patch_size
    margin_size = (left + right) * patch_size
    tiling_h, tiling_w = select_tiling(height - margin_size, width - margin_size, window_size, max_crops)
    return tiling_h, tiling_w, tiling_h * window_size + margin_size, tiling_w * window_size + margin_size


def _resize_normalize(img, out_h, out_w):
    """img: float tensor [C, H, W] holding 0..255 values -> bilinear resize (align_corners False, no antialias), round,
    clamp, /255, then (x - 0.5) / 0.5. The Transformers processor's integer-input path; its resample=2 is PIL's
    BILINEAR (PILImageResampling.BILINEAR), which the TorchvisionBackend maps to InterpolationMode.BILINEAR"""
    r = F.interpolate(img.float()[None], size=(out_h, out_w), mode="bilinear", align_corners=False, antialias=False)[0]
    r = r.round().clamp(0, 255)
    r = r * (1.0 / 255.0)
    return (r - 0.5) / 0.5


def _patches(images):
    """[N, H, W, C] -> [N, n_patch, patch*patch*C]: patch rows, then cols, pixels (row, col, channel)"""
    n, h, w, c = images.shape
    ph, pw = h // PATCH_SIZE, w // PATCH_SIZE
    x = images.reshape(n, ph, PATCH_SIZE, pw, PATCH_SIZE, c).transpose(2, 3)
    return x.reshape(n, ph * pw, PATCH_SIZE * PATCH_SIZE * c)


def _arange_for_pooling(index_grid, pool_h, pool_w):
    h, w = index_grid.shape
    hp = pool_h * ((h + pool_h - 1) // pool_h) - h
    wp = pool_w * ((w + pool_w - 1) // pool_w) - w
    grid = F.pad(index_grid[None, None].to(torch.int64), (wp // 2, (wp + 1) // 2, hp // 2, (hp + 1) // 2), value=-1)[0, 0]
    rows, cols = grid.shape[0] // pool_h, grid.shape[1] // pool_w
    return grid.reshape(rows, pool_h, cols, pool_w).permute(0, 2, 1, 3).reshape(rows * cols, pool_h * pool_w), rows, cols


def image_position_ids(token_pooling, image_grid, num_crops, pooling=POOLING, patches_per_crop=(CROP_SIZE // PATCH_SIZE) ** 2):
    """(time, row, column) of every ViT patch (Transformers' get_image_position_ids, one image)"""
    pooling_h, pooling_w = pooling
    low_res_rows, low_res_cols, rows, cols = [int(x) for x in image_grid]
    ids = torch.zeros(num_crops * patches_per_crop, 3, dtype=torch.long)
    views = [(0, low_res_rows, low_res_cols), (low_res_rows * low_res_cols, rows, cols)]
    for time, (start, vr, vc) in enumerate(views):
        pg = token_pooling[start:start + vr * vc].reshape(vr, vc, pooling_h, pooling_w).permute(0, 2, 1, 3)
        pg = pg.reshape(vr * pooling_h, vc * pooling_w)
        pr, pc = (pg >= 0).nonzero(as_tuple=True)
        idx = pg[pr, pc].long()
        ids[idx] = torch.stack([torch.full_like(pr, time), pr - pr.min(), pc - pc.min()], dim=-1)
    return ids.reshape(num_crops, patches_per_crop, 3)


def preprocess(image, crop_size=CROP_SIZE, patch_size=PATCH_SIZE, pooling=POOLING, max_crops=MAX_CROPS,
               overlap_margins=OVERLAP_MARGINS):
    """image: uint8 tensor [C, H, W] (RGB, 0..255) -> dict(pixel_values, image_token_pooling, image_grids,
    image_num_crops, image_position_ids)"""
    img = image.float()
    channels, height, width = img.shape
    left, right = overlap_margins
    crop_patches = crop_size // patch_size
    window_size = (crop_patches - (left + right)) * patch_size
    patches_per_crop = crop_patches * crop_patches
    tiling_h, tiling_w, canvas_h, canvas_w = compute_crop_geometry(height, width, max_crops, overlap_margins,
                                                                    crop_size, patch_size)
    # the canvas: resize, normalise, cut into overlapping crops
    canvas = _resize_normalize(img, canvas_h, canvas_w)                       # [C, ch, cw]
    crops = canvas.unfold(1, crop_size, window_size).unfold(2, crop_size, window_size)   # [C, th, tw, crop, crop]
    crops = crops.permute(1, 2, 3, 4, 0).reshape(tiling_h * tiling_w, crop_size, crop_size, channels)
    grid = torch.arange(tiling_h * tiling_w * patch_size ** 0 * patches_per_crop, dtype=torch.int32).reshape(
        tiling_h, tiling_w, crop_patches, crop_patches)
    if left:
        grid[1:, :, :left, :] = -1
        grid[:, 1:, :, :left] = -1
    if right:
        grid[:-1, :, -right:, :] = -1
        grid[:, :-1, :, -right:] = -1
    grid = grid.permute(0, 2, 1, 3).reshape(-1)
    grid = grid[grid >= 0].reshape(canvas_h // patch_size, canvas_w // patch_size)
    pooling_indices, rows, cols = _arange_for_pooling(grid, pooling[0], pooling[1])
    # the low-resolution view of the whole image is the first crop
    low = _resize_normalize(img, crop_size, crop_size).permute(1, 2, 0)[None]     # [1, crop, crop, C]
    all_crops = torch.cat([low, crops], dim=0)
    low_grid = torch.arange(crop_patches * crop_patches, dtype=torch.int32).reshape(crop_patches, crop_patches)
    low_pool, low_rows, low_cols = _arange_for_pooling(low_grid, pooling[0], pooling[1])
    pooling_indices = torch.where(pooling_indices >= 0, pooling_indices + patches_per_crop, -1)
    pooling_indices = torch.cat([low_pool, pooling_indices])
    image_grid = [low_rows, low_cols, rows, cols]
    num_crops = all_crops.shape[0]
    pixel_values = _patches(all_crops)                                          # [crops, patches, 588]
    pos = image_position_ids(pooling_indices, image_grid, num_crops, pooling, patches_per_crop)
    return {"pixel_values": pixel_values.contiguous(), "image_token_pooling": pooling_indices,
            "image_grids": torch.tensor(image_grid, dtype=torch.int64), "image_num_crops": num_crops,
            "image_position_ids": pos}


# ---------------------------------------------------------------------------------------------- tower + adapter
import math  # noqa: E402

import torch.nn as nn  # noqa: E402

VISION_HIDDEN = 1152
VISION_HEADS = 16
VISION_HEAD_DIM = 72
VISION_LAYERS = 25
FEATURE_LAYERS = (24, 18)              # outputs of these 0-based ViT blocks, concatenated in this order
POOL_SLOTS = 9                         # learned slots of the pooling positional bias (2x2 = 4 used for images)
PATCH_POS_DIM = 512
PATCH_POS_THETA = 10000.0


def _gelu_tanh(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))


class Molmo3Encoder(object):
    """Molmo3 vision tower + patch position embedding + adapter (Transformers Molmo3VisionModel, Molmo3PatchPositionEmbedding,
    Molmo3Adapter), on torch tensors. weights: a dict of tensors in the mmproj layout:
      v.patch_embd.weight [1152, 588] (Linear: patch row, col, channel), v.patch_embd.bias [1152]
      v.position_embd.weight [729, 1152]
      v.blk.N.attn_qkv.weight [3456, 1152] / .bias, v.blk.N.attn_out.weight [1152, 1152] / .bias,
      v.blk.N.ln1.weight / .bias, v.blk.N.ln2.weight / .bias, v.blk.N.ffn_up.weight [4304, 1152] / .bias,
      v.blk.N.ffn_down.weight [1152, 4304] / .bias   (N = 0..24)
      mm.patchpos.proj.weight [2304, 1536] / .bias, mm.pool.q/k/v.weight [1152, 2304] / .bias,
      mm.pool.pos_bias [9, 2304], mm.up.weight [9728, 1152], mm.gate.weight [9728, 1152],
      mm.down.weight [2560, 9728]
    (the mmproj's mm.pool.out and mm.image_patch_add are not used by the Transformers adapter: no output projection,
    no per-patch add.)"""

    def __init__(self, weights, device="cpu", dtype=None):
        import torch
        dtype = torch.float32 if dtype is None else dtype
        self.w = {k: (v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device)) for k, v in weights.items()}
        self.device = device
        inv = 1.0 / (PATCH_POS_THETA ** (torch.arange(0, PATCH_POS_DIM, 2, dtype=torch.float32) / PATCH_POS_DIM))
        self.pos_inv_freq = inv.to(device)

    @staticmethod
    def _linear(x, w, b=None):
        y = torch.matmul(x, w.t())
        return y + b if b is not None else y

    def _layer(self, h, l):
        p = "v.blk.%d." % l
        w = self.w
        x = nn.functional.layer_norm(h, (VISION_HIDDEN,), w[p + "ln1.weight"], w[p + "ln1.bias"], eps=1e-6)
        qkv = self._linear(x, w[p + "attn_qkv.weight"], w[p + "attn_qkv.bias"])
        shape = h.shape[:-1]
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.reshape(*shape, VISION_HEADS, VISION_HEAD_DIM).transpose(-3, -2)
        k = k.reshape(*shape, VISION_HEADS, VISION_HEAD_DIM).transpose(-3, -2)
        v = v.reshape(*shape, VISION_HEADS, VISION_HEAD_DIM).transpose(-3, -2)
        s = torch.matmul(q, k.transpose(-1, -2)) * (VISION_HEAD_DIM ** -0.5)
        o = torch.matmul(torch.softmax(s, dim=-1), v).transpose(-3, -2).reshape(*shape, VISION_HIDDEN)
        h = h + self._linear(o, w[p + "attn_out.weight"], w[p + "attn_out.bias"])
        x = nn.functional.layer_norm(h, (VISION_HIDDEN,), w[p + "ln2.weight"], w[p + "ln2.bias"], eps=1e-6)
        x = self._linear(x, w[p + "ffn_up.weight"], w[p + "ffn_up.bias"])
        x = _gelu_tanh(x)
        h = h + self._linear(x, w[p + "ffn_down.weight"], w[p + "ffn_down.bias"])
        return h

    def patch_position_embedding(self, position_ids):
        """(time, row, column) per patch -> sinusoidal features (3 x 512, sin/cos interleaved) -> Linear 1536 -> 2304"""
        pos = position_ids.clamp(min=0).to(self.device)
        freqs = pos.float()[..., None] * self.pos_inv_freq
        emb = torch.cat([freqs, freqs], dim=-1)
        cos, sin = emb.cos(), emb.sin()
        half = cos.shape[-1] // 2
        e = torch.stack([sin[..., :half], cos[..., :half]], dim=-1).flatten(-2).flatten(-2)
        w = self.w["mm.patchpos.proj.weight"]
        return self._linear(e.to(w.dtype), w, self.w["mm.patchpos.proj.bias"])

    def encode_preprocessed(self, pixel_values, image_position_ids, image_token_pooling):
        """pixel_values [crops, 729, 588], image_position_ids [crops, 729, 3], image_token_pooling [T, 4] ->
        rows [T, text_hidden] for the image placeholder tokens"""
        w = self.w
        dt = w["v.patch_embd.weight"].dtype                      # (fp16 on the card, fp32 on the CPU)
        pv = pixel_values.to(self.device).to(dt)
        h = self._linear(pv, w["v.patch_embd.weight"], w["v.patch_embd.bias"]) + w["v.position_embd.weight"][None]
        taps = {}
        for l in range(VISION_LAYERS):
            h = self._layer(h, l)
            if l in FEATURE_LAYERS:
                taps[l] = h
        feats = torch.cat([taps[l] for l in FEATURE_LAYERS], dim=-1)          # [crops, 729, 2304]
        feats = feats + self.patch_position_embedding(image_position_ids)
        flat = feats.reshape(-1, feats.shape[-1])                              # [crops * 729, 2304]
        idx = image_token_pooling.to(self.device)
        valid = idx >= 0
        slots = flat[idx.clamp(min=0)] * valid.to(flat.dtype)[..., None]       # [T, 4, 2304]
        slots = slots + w["mm.pool.pos_bias"][:slots.shape[-2]].to(slots.dtype)
        nvalid = valid.to(slots.dtype).sum(-1, keepdim=True).clamp(min=1)      # [T, 1]
        query = slots.sum(-2, keepdim=True) / nvalid[:, :, None]              # [T, 1, 2304]
        q = self._linear(query, w["mm.pool.q.weight"], w["mm.pool.q.bias"]).reshape(-1, 1, VISION_HEADS, VISION_HEAD_DIM)
        k = self._linear(slots, w["mm.pool.k.weight"], w["mm.pool.k.bias"]).reshape(-1, slots.shape[-2], VISION_HEADS, VISION_HEAD_DIM)
        v = self._linear(slots, w["mm.pool.v.weight"], w["mm.pool.v.bias"]).reshape(-1, slots.shape[-2], VISION_HEADS, VISION_HEAD_DIM)
        q = q.transpose(1, 2)                                                 # [T, heads, 1, 72]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        s = torch.matmul(q, k.transpose(-1, -2)) * (VISION_HEAD_DIM ** -0.5)  # [T, heads, 1, 4]
        s = s.masked_fill(~valid[:, None, None, :], float("-inf"))
        o = torch.matmul(torch.softmax(s, dim=-1), v).transpose(1, 2).reshape(-1, VISION_HIDDEN)
        g = self._linear(o, w["mm.gate.weight"])
        u = self._linear(o, w["mm.up.weight"])
        out = self._linear(torch.nn.functional.silu(g) * u, w["mm.down.weight"])
        return out[valid.any(-1)].float()                        # (rows fp32 on the device: the prompt's embedding rows)

    def encode(self, image, **kw):
        """image: uint8 tensor [C, H, W] (RGB) -> rows [T, text_hidden]"""
        p = preprocess(image, **kw)
        with torch.no_grad():
            return self.encode_preprocessed(p["pixel_values"], p["image_position_ids"], p["image_token_pooling"])


def load_mmproj(path):
    """the Molmo3Encoder weight dict from a Molmo3 mmproj GGUF (general.architecture clip, clip.projector_type molmo2;
    f16 matrices, f32 biases and norms). 2-D GGUF tensors have ne = [in, out] (Linear layout reversed in C order);
    v.patch_embd.weight [14,14,3,1152] is laid out (channel, row, col) per output row and is permuted to the pixel
    vector's (row, col, channel). mm.pool.out and mm.image_patch_add are not part of the Transformers adapter."""
    import mmap

    import numpy as np

    from kindi.gguf import GGUF
    g = GGUF(path)
    kv = g.kv
    if kv.get("general.architecture") != "clip" or kv.get("clip.projector_type") != "molmo2":
        raise ValueError("not a Molmo3 mmproj (architecture %r, projector %r)" % (
            kv.get("general.architecture"), kv.get("clip.projector_type")))
    fh = open(path, "rb")
    mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    fh.close()
    raw = {}
    for name, ne, ty, off in g.tensors:
        n = 1
        for x in ne:
            n *= int(x)
        b0 = g.data_start + off
        if ty == 1:
            a = np.frombuffer(mm, np.float16, n, b0).astype(np.float32)
        elif ty == 0:
            a = np.frombuffer(mm, np.float32, n, b0).astype(np.float32)
        else:
            raise ValueError("%s: tensor type %d is not F16/F32" % (name, ty))
        raw[name] = a.reshape(list(reversed([int(x) for x in ne]))).copy()
    w = {}
    pe = raw["v.patch_embd.weight"]                                  # [1152, 3, 14, 14] -> [1152, 588]
    w["v.patch_embd.weight"] = torch.from_numpy(pe.transpose(0, 2, 3, 1).reshape(pe.shape[0], -1).copy())
    for name, a in raw.items():
        if name == "v.patch_embd.weight" or name in ("mm.pool.out.weight", "mm.pool.out.bias", "mm.image_patch_add"):
            continue
        w[name] = torch.from_numpy(a)
    return w


# ---------------------------------------------------------------------------------------------- prompt layout
IMAGE_TOKEN = 151941            # <|image|>: the Molmo3 chat template's placeholder in the rendered prompt
LOW_RES_START = 151940          # <low_res_im_start>
IMAGE_LOW_RES = 151942          # <im_low>
IMAGE_START = 151936            # <im_start>
IMAGE_PATCH = 151938            # <im_patch>
IMAGE_COL = 151939              # <im_col>
IMAGE_END = 151937              # <im_end>


class ImageEncoded(object):
    """one encoded image: rows [N, text_hidden] (torch), the low-res pooled grid, the high-res pooled grid, a digest"""
    def __init__(self, rows, low, high, digest):
        self.rows, self.low, self.high, self.digest = rows, tuple(low), tuple(high), digest

    @property
    def n(self):
        return self.low[0] * self.low[1] + self.high[0] * self.high[1]


def layout(low, high):
    """the token ids of one image (transformers Molmo3Processor.replace_image_token): the low-res view
    (<low_res_im_start> <im_low> x rows*cols <im_end>), then the high-res crops (<im_start>
    (<im_patch> x cols <im_col>) x rows <im_end>)"""
    lr, lc = low
    hr, hc = high
    return ([LOW_RES_START] + [IMAGE_LOW_RES] * (lr * lc) + [IMAGE_END]
            + [IMAGE_START] + ([IMAGE_PATCH] * hc + [IMAGE_COL]) * hr + [IMAGE_END])


def expand_prompt(ids, images):
    """ids: the rendered, tokenized prompt with one <|image|> (151941) per image; images: [ImageEncoded] in order ->
    (new ids, embeds [(positions, rows)]): each <|image|> is replaced by that image's layout tokens, and embeds gives
    the positions of its <im_low> / <im_patch> tokens (the low-res pooled grid row-major, then the high-res pooled
    grid row-major: the tokens whose embeddings are the adapter's rows)."""
    ids = list(ids)
    where = [i for i, t in enumerate(ids) if int(t) == IMAGE_TOKEN]
    if len(where) != len(images):
        raise ValueError("the prompt has %d image placeholders for %d images" % (len(where), len(images)))
    out, embeds, last = [], [], 0
    for w, im in zip(where, images):
        out += ids[last:w]
        lr, lc = im.low
        hr, hc = im.high
        start = len(out)
        toks = layout(im.low, im.high)
        pos = [start + 1 + i for i in range(lr * lc)]
        hi0 = start + 1 + lr * lc + 2                       # first <im_patch> of the high-res view
        pos += [hi0 + r * (hc + 1) + c for r in range(hr) for c in range(hc)]
        if len(pos) != im.rows.shape[0]:
            raise ValueError("image rows %d do not match its grids %s %s" % (im.rows.shape[0], im.low, im.high))
        embeds.append((pos, im.rows))
        out += toks
        last = w + 1
    out += ids[last:]
    return out, embeds


class Molmo3Vision(object):
    """Molmo3 image input: the mmproj (clip, projector_type molmo2) loaded into Molmo3Encoder, image encoding and the
    prompt expansion above. Rows are fp32 on the encoder's device."""

    def __init__(self, mmproj_path, device=None, log=print, source=None):
        import torch
        self.path, self.log = mmproj_path, log
        self.w = load_mmproj(mmproj_path)
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if str(device).startswith("cuda") else torch.float32     # (the tower is fp16 on the card)
        self.enc = Molmo3Encoder(self.w, device=device, dtype=dtype)
        self.device = self.enc.device
        self.dtype = dtype
        self.cache = {}
        log("vision: Molmo3 tower loaded from %s (%s): 25 blocks, hidden 1152 on %s (%s), %d tensors" % (
            mmproj_path, source or "given", self.device, str(dtype).replace("torch.", ""), len(self.w)))

    def _open(self, ref):
        """PIL image from a vision.parts.ImageRef (its bytes), a PIL image or an array-like RGB image"""
        import io

        import numpy as np
        from PIL import Image
        if isinstance(ref, (bytes, bytearray)):
            return Image.open(io.BytesIO(bytes(ref)))
        if not isinstance(ref, Image.Image) and isinstance(getattr(ref, "data", None), (bytes, bytearray)):
            return Image.open(io.BytesIO(bytes(ref.data)))          # (vision.parts.ImageRef: the raw image bytes)
        if not isinstance(ref, Image.Image):
            return Image.fromarray(np.asarray(ref, dtype=np.uint8))
        return ref

    @staticmethod
    def max_crops_for(detail):
        """the OpenAI detail parameter -> the high-res crops: "low" is one crop of the whole view, else the most (8)"""
        return 1 if str(detail or "auto").lower() == "low" else MAX_CROPS

    def count(self, ref):
        """the tokens of one image's layout (a prompt check: the tower does not run)"""
        import numpy as np
        import torch
        im = self._open(ref)
        arr = np.ascontiguousarray(np.asarray(im.convert("RGB"), dtype=np.uint8))
        p = preprocess(torch.from_numpy(arr.copy()).permute(2, 0, 1).contiguous(),
                       max_crops=self.max_crops_for(getattr(ref, "detail", None)))
        g = p["image_grids"].tolist()
        return len(layout(g[:2], g[2:]))

    def encode(self, image):
        """image (a vision.parts.ImageRef, a PIL image or array-like RGB) -> ImageEncoded (rows [N, text_hidden] on the
        CPU, pooled grids, digest). The crops follow the image part's detail: "low" one crop of the whole view, else
        the most (8); the cache is keyed by the pixels and the crop count"""
        import hashlib

        import numpy as np
        import torch
        mc = self.max_crops_for(getattr(image, "detail", None))
        image = self._open(image)
        arr = np.ascontiguousarray(np.asarray(image.convert("RGB"), dtype=np.uint8))
        digest = hashlib.sha256(arr.tobytes()).hexdigest()[:16]
        key = "%s:%d" % (digest, mc)
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        p = preprocess(torch.from_numpy(arr.copy()).permute(2, 0, 1).contiguous(), max_crops=mc)
        with torch.no_grad():
            rows = self.enc.encode_preprocessed(p["pixel_values"], p["image_position_ids"], p["image_token_pooling"])
        im = ImageEncoded(rows.float().cpu(), p["image_grids"][:2].tolist(), p["image_grids"][2:].tolist(), digest)
        if len(self.cache) >= 16:
            self.cache.pop(next(iter(self.cache)))
        self.cache[key] = im
        return im
