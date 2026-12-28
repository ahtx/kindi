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
    scales = [min(th * patch_size / height, tw * patch_size / width) for th, tw in tilings]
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
