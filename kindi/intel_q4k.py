# SPDX-License-Identifier: AGPL-3.0-only
"""Q4_K dequantizing GEMV on an Intel GPU through OpenCL.

The Qwen4-35B-A3B Unsloth file keeps the experts of its middle layers in Q4_K (144-byte
blocks), next to IQ4_XS and Q5_K.  This module is the Q4_K member of the same family as
``kindi.intel_q5k``/``kindi.intel_q6k``: the weights stay in their GGUF blocks on the card
and are dequantized inside the dot product, so no float32 copy is materialized.

A Q4_K block stores 256 values in 144 bytes: one fp16 ``d``, one fp16 ``dmin``, twelve
scale/min bytes and 128 bytes of low nibbles.  Each 32-value run ``j`` uses scale/min group
``j`` and takes the low nibble of ``qs[(j >> 1) * 32 + k]`` (the high nibble for odd ``j``).

    from kindi.intel_q4k import Q4KMatVec
    with Q4KMatVec(device_name="Arc") as q4:
        q4.add("blk.0.ffn_gate_exps", raw_bytes, rows=512, cols=2048)
        y = q4.matmul("blk.0.ffn_gate_exps", x)       # x (T, 2048) -> y (T, 512)

The host reference is :func:`reference_gemv`; it decodes the same bytes with the repo's
verified Q4_K decoder and does the matmul in NumPy.
"""
import numpy as np

from .intel_q5k import BLOCK_VALUES, LANES, Q5KMatVec
from .qwen4exp_quant import Q4_K
from .qwen4exp_quant import decode as kquant_decode

BLOCK_BYTES = 144

SOURCE = r"""
#define Q4K_LANES 256

/* Exact fp16 -> fp32 for the two block scales.  The device may expose cl_khr_fp16, but
   integer decoding keeps the kernel buildable without it and matches NumPy on subnormals. */
static float q4k_half(ushort h) {
    uint sign = (uint)(h & 0x8000u) << 16;
    uint e = (h >> 10) & 31u;
    uint m = h & 1023u;
    uint bits;
    if (e == 0u) {
        if (m == 0u) {
            bits = sign;
        } else {
            uint shift = 0u;
            while ((m & 0x400u) == 0u) { m <<= 1; shift++; }
            bits = sign | ((113u - shift) << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (e == 31u) {
        bits = sign | 0x7f800000u | (m << 13);
    } else {
        bits = sign | ((e + 112u) << 23) | (m << 13);
    }
    return as_float(bits);
}

/* The 6-bit scale and min of one of the eight 32-value groups, from the 12 scale bytes. */
static void q4k_group(const __global uchar *blk, uint j, uint *dcode, uint *mcode) {
    uint k = j & 3u, u = j >> 2, sh = 2u * u;
    uint x = blk[4 + k], y = blk[8 + k], z = blk[12 + k];
    *dcode = ((u ? z : x) & 15u) | ((x >> sh) & 48u);
    *mcode = ((u ? (z >> 4) : y) & 15u) | ((y >> sh) & 48u);
}

/* One work-group per (row, token): lane = j*32 + k is the value's position in the block. */
__kernel __attribute__((reqd_work_group_size(Q4K_LANES, 1, 1)))
void q4k_gemv(__global const uchar *w, __global const float *x, __global float *y,
              uint rows, uint cols) {
    uint row = get_global_id(0) / Q4K_LANES;
    uint tok = get_global_id(1);
    uint lane = get_local_id(0);
    uint j = lane >> 5, k = lane & 31u;
    uint nblocks = cols >> 8;
    float acc = 0.0f;

    for (uint b = 0; b < nblocks; ++b) {
        const __global uchar *blk = w + ((size_t)row * nblocks + b) * 144u;
        uint dcode, mcode;
        q4k_group(blk, j, &dcode, &mcode);
        float d = q4k_half((ushort)(blk[0] | ((uint)blk[1] << 8)));
        float dm = q4k_half((ushort)(blk[2] | ((uint)blk[3] << 8)));
        uint q = (blk[16 + (j >> 1) * 32 + k] >> (4u * (j & 1u))) & 15u;
        float scale = d * (float)dcode;
        float mn = dm * (float)mcode;
        acc += (scale * (float)q - mn) * x[tok * cols + b * Q4K_LANES + lane];
    }

    __local float part[Q4K_LANES];
    part[lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint stride = Q4K_LANES >> 1; stride > 0; stride >>= 1) {
        if (lane < stride) {
            part[lane] += part[lane + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0) {
        y[tok * rows + row] = part[0];
    }
}
"""


def reference_gemv(raw, rows, cols, x):
    """CPU reference: decode the Q4_K bytes exactly, then ``x @ w.T`` in NumPy.

    ``raw`` is the tensor's stored bytes (row-major blocks), ``x`` is ``(T, cols)`` or ``(cols,)``.
    """
    rows, cols = int(rows), int(cols)
    if rows <= 0 or cols <= 0 or cols % BLOCK_VALUES:
        raise ValueError("q4k reference: cols must be a positive multiple of %d, got %d"
                         % (BLOCK_VALUES, cols))
    want = rows * (cols // BLOCK_VALUES) * BLOCK_BYTES
    raw = bytes(raw)
    if len(raw) != want:
        raise ValueError("q4k reference: %d bytes for %dx%d, expected %d"
                         % (len(raw), rows, cols, want))
    w = kquant_decode(Q4_K, raw, rows * cols).reshape(rows, cols)
    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim != 2 or x.shape[1] != cols:
        raise ValueError("q4k reference: x must be (T, %d), got %s" % (cols, x.shape))
    return (x @ w.T).astype(np.float32, copy=False)


class Q4KMatVec(Q5KMatVec):
    """Q4_K matrices resident on one Intel GPU, multiplied by float32 vectors."""

    NAME = "q4k"
    BLOCK_BYTES = BLOCK_BYTES
    KERNEL = b"q4k_gemv"
    SOURCE = SOURCE


__all__ = ["SOURCE", "BLOCK_VALUES", "BLOCK_BYTES", "LANES", "reference_gemv", "Q4KMatVec"]
