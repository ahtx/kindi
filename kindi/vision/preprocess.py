"""Image bytes -> the tower's patch rows.

grid(h, w, ...)    the resized size: both sides multiples of 32 (patch 16 x merge 2), area inside [min_px, max_px]
decode(data)       RGB uint8 [H, W, 3] from PNG / JPEG / WebP / GIF (first frame) / BMP bytes (needs Pillow)
patches(img, ...)  normalized patch rows [N, 3*p*p] in merge-window order, and each patch's (row, col)

Merge-window order: the 2 x 2 patches that become one language-model token sit next to each other, windows in
row-major order: window (i, j) holds patches (2i, 2j), (2i, 2j+1), (2i+1, 2j), (2i+1, 2j+1). The tower keeps this
order from the patch product to the merger (attention ignores order; positions travel with each row)."""
import io
import math

import numpy as np

# the processor config of every Qwen3.5 / 3.8 / 4 file read (preprocessor_config.json "size": the names say edge,
# the values are pixel counts: 65,536 = 64 merged tokens, 16,777,216 = 16,384 merged tokens)
MIN_PIXELS = 65536
MAX_PIXELS = 16777216


class ImageError(ValueError):
    pass


def unit(patch=16, merge=2):
    return patch * merge


def tokens_for(h, w, patch=16, merge=2):
    """language-model tokens of an image already on the grid"""
    return (h // (patch * merge)) * (w // (patch * merge))


def grid(h, w, min_px=MIN_PIXELS, max_px=MAX_PIXELS, patch=16, merge=2, rule="reference"):
    """(H, W), both multiples of the unit (patch x merge), keeping the aspect ratio inside [min_px, max_px].

    rule "reference" (default): the reference implementation's grid (transformers' Qwen3.5 image processor, equal on
    all 1,616 sizes and pixel budgets of the 12-24 black-box sweep; the same rule as Dexter's own server): each side
    rounded to the unit (Python round: halves to even); over max_px both sides are scaled by
    sqrt(area / max_px) and rounded down, under min_px scaled by sqrt(min_px / area) and rounded up. The reference
    refuses aspect ratios over 200; Kindi takes them (a side of one unit).
    rule "stepped": the M1 grid (halves up, then one unit at a time until the area is inside the range; close to
    llama.cpp's), kept for comparisons only."""
    if h <= 0 or w <= 0:
        raise ImageError("image has no pixels (%dx%d)" % (w, h))
    u = unit(patch, merge)
    if min_px > max_px:
        raise ImageError("min_px %d > max_px %d" % (min_px, max_px))
    if rule == "stepped":
        return _grid_stepped(h, w, min_px, max_px, u)
    if rule != "reference":
        raise ValueError("grid rule %r: reference or stepped" % (rule,))
    H = int(round(h / u)) * u                   # (0 for a side under half a unit: the area test below scales it up)
    W = int(round(w / u)) * u
    if H * W > max_px:
        b = math.sqrt(h * w / float(max_px))
        H = max(u, int(math.floor(h / b / u)) * u)
        W = max(u, int(math.floor(w / b / u)) * u)
    elif H * W < min_px:
        b = math.sqrt(min_px / float(h * w))
        H = int(math.ceil(h * b / u)) * u
        W = int(math.ceil(w * b / u)) * u
    return max(u, H), max(u, W)


def _grid_stepped(h, w, min_px, max_px, u):
    if h % u == 0 and w % u == 0 and min_px <= h * w <= max_px:
        return h, w
    s = 1.0
    if h * w > max_px:
        s = math.sqrt(max_px / float(h * w))
    elif h * w < min_px:
        s = math.sqrt(min_px / float(h * w))
    H = max(u, int(math.floor(h * s / u + 0.5)) * u)       # halves up
    W = max(u, int(math.floor(w * s / u + 0.5)) * u)
    while H * W > max_px and (H > u or W > u):
        if (H >= W and H > u) or W <= u:
            H -= u
        else:
            W -= u
    while H * W < min_px:                       # the cap wins when the range is too narrow for the aspect ratio
        h2, w2 = (H + u, W) if H <= W else (H, W + u)
        if h2 * w2 > max_px:
            break
        H, W = h2, w2
    return H, W


def budget_pixels(max_tokens, patch=16, merge=2):
    """the pixel cap for a cap on language-model tokens"""
    return int(max_tokens) * unit(patch, merge) ** 2


def _pil():
    try:
        from PIL import Image
    except ImportError:
        raise ImageError("image input needs Pillow (pip install \"Pillow>=12.1\"); see docs/IMAGES.md")
    return Image


def decode(data):
    """RGB uint8 [H, W, 3]; transparency is composited over white"""
    Image = _pil()
    try:
        im = Image.open(io.BytesIO(data))
        im.seek(0)
        im.load()
    except Exception as e:                      # Pillow raises many types for bad data
        raise ImageError("cannot decode the image: %s" % e)
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    return np.asarray(im.convert("RGB"), dtype=np.uint8)


def resize(img, H, W):
    """bicubic with antialiasing (Pillow); the identity when the size already matches"""
    if img.shape[0] == H and img.shape[1] == W:
        return img
    Image = _pil()
    return np.asarray(Image.fromarray(img).resize((W, H), Image.BICUBIC), dtype=np.uint8)


def prepare(img, min_px=MIN_PIXELS, max_px=MAX_PIXELS, patch=16, merge=2):
    """resize an RGB uint8 image onto the grid"""
    H, W = grid(img.shape[0], img.shape[1], min_px, max_px, patch, merge)
    return resize(img, H, W)


def patches(img, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), patch=16, merge=2):
    """img: RGB uint8 [H, W, 3] on the grid -> (rows float32 [N, 3*p*p], pos int64 [N, 2] (patch row, col),
    (gh, gw) in patches). Each row is (channel, y, x) in the patch, the order of the patch kernel's columns."""
    H, W = img.shape[:2]
    u = patch * merge
    if H % u or W % u:
        raise ImageError("image %dx%d is not on the %d-px grid" % (W, H, u))
    x = img.astype(np.float32) / 255.0
    x = (x - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    gh, gw = H // patch, W // patch
    # [gh/m, m, p, gw/m, m, p, 3] -> [gh/m, gw/m, m(dy), m(dx), 3, p(y), p(x)]
    a = x.reshape(gh // merge, merge, patch, gw // merge, merge, patch, 3)
    a = a.transpose(0, 3, 1, 4, 6, 2, 5)
    rows = np.ascontiguousarray(a.reshape(gh * gw, 3 * patch * patch))
    wi, wj, di, dj = np.meshgrid(np.arange(gh // merge), np.arange(gw // merge), np.arange(merge), np.arange(merge),
                                 indexing="ij")
    pos = np.stack([(wi * merge + di).ravel(), (wj * merge + dj).ravel()], 1).astype(np.int64)
    return rows, pos, (gh, gw)
