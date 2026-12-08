# SPDX-License-Identifier: AGPL-3.0-only
"""IQ4_XS dequantizing GEMV on an Intel GPU through OpenCL.

The Unsloth Qwen4-35B-A3B file keeps the routed experts of its first layers in IQ4_XS
(136-byte blocks).  This module is the IQ4_XS member of the ``kindi.intel_q5k`` family:
the GGUF blocks stay on the card and are decoded inside the dot product.

An IQ4_XS block stores 256 values in 136 bytes: one fp16 ``d``, one little-endian
``uint16`` of two-bit scale highs, four bytes of low-nibble scales, then eight 16-byte
runs.  Run ``ib`` has scale ``((sl[ib // 2] >> (4 * (ib % 2))) & 15) |
(((sh >> (2 * ib)) & 3) << 4)``, so its multiplier is ``d * (scale - 32)``; its 32 values
are the 16 low nibbles followed by the 16 high nibbles of ``qs[ib * 16 : ib * 16 + 16]``,
each through the non-uniform 4-bit table.

    from kindi.intel_iq4xs import IQ4XSMatVec
    with IQ4XSMatVec(device_name="Arc") as iq:
        iq.add("blk.0.ffn_gate_exps", raw_bytes, rows=512, cols=2048)
        y = iq.matmul("blk.0.ffn_gate_exps", x)

The host reference is :func:`reference_gemv`; it decodes the same bytes with the repo's
verified IQ4_XS decoder and does the matmul in NumPy.
"""
import numpy as np

from .intel_q5k import BLOCK_VALUES, LANES, Q5KMatVec
from .qwen4exp_quant import IQ4_XS
from .qwen4exp_quant import decode as kquant_decode

BLOCK_BYTES = 136

SOURCE = r"""
#define IQ4XS_LANES 256

/* Exact fp16 -> fp32 for the block scale.  Integer decoding keeps the kernel buildable
   without cl_khr_fp16 and matches NumPy on subnormals. */
static float iq4xs_half(ushort h) {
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

/* The 16 levels of IQ4_NL / IQ4_XS. */
static float iq4xs_level(uint q) {
    switch (q) {
    case 0u: return -127.0f;
    case 1u: return -104.0f;
    case 2u: return -83.0f;
    case 3u: return -65.0f;
    case 4u: return -49.0f;
    case 5u: return -35.0f;
    case 6u: return -22.0f;
    case 7u: return -10.0f;
    case 8u: return 1.0f;
    case 9u: return 13.0f;
    case 10u: return 25.0f;
    case 11u: return 38.0f;
    case 12u: return 53.0f;
    case 13u: return 69.0f;
    case 14u: return 89.0f;
    default: return 113.0f;
    }
}

/* One work-group per (row, token): lane = ib*32 + k is the value's position in the block. */
__kernel __attribute__((reqd_work_group_size(IQ4XS_LANES, 1, 1)))
void iq4xs_gemv(__global const uchar *w, __global const float *x, __global float *y,
                uint rows, uint cols) {
    uint row = get_global_id(0) / IQ4XS_LANES;
    uint tok = get_global_id(1);
    uint lane = get_local_id(0);
    uint ib = lane >> 5, k = lane & 31u;
    uint nblocks = cols >> 8;
    float acc = 0.0f;

    for (uint b = 0; b < nblocks; ++b) {
        const __global uchar *blk = w + ((size_t)row * nblocks + b) * 136u;
        float d = iq4xs_half((ushort)(blk[0] | ((uint)blk[1] << 8)));
        uint sh = (uint)blk[2] | ((uint)blk[3] << 8);
        uint sl = blk[4 + (ib >> 1)];
        uint ls = ((sl >> (4u * (ib & 1u))) & 15u) | (((sh >> (2u * ib)) & 3u) << 4);
        uchar packed = blk[8 + ib * 16 + (k & 15u)];
        uint q = (k < 16u) ? (uint)(packed & 15u) : (uint)(packed >> 4u);
        float dl = d * ((float)ls - 32.0f);
        acc += dl * iq4xs_level(q) * x[tok * cols + b * IQ4XS_LANES + lane];
    }

    __local float part[IQ4XS_LANES];
    part[lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint stride = IQ4XS_LANES >> 1; stride > 0; stride >>= 1) {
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
    """CPU reference: decode the IQ4_XS bytes exactly, then ``x @ w.T`` in NumPy.

    ``raw`` is the tensor's stored bytes (row-major blocks), ``x`` is ``(T, cols)`` or ``(cols,)``.
    """
    rows, cols = int(rows), int(cols)
    if rows <= 0 or cols <= 0 or cols % BLOCK_VALUES:
        raise ValueError("iq4xs reference: cols must be a positive multiple of %d, got %d"
                         % (BLOCK_VALUES, cols))
    want = rows * (cols // BLOCK_VALUES) * BLOCK_BYTES
    raw = bytes(raw)
    if len(raw) != want:
        raise ValueError("iq4xs reference: %d bytes for %dx%d, expected %d"
                         % (len(raw), rows, cols, want))
    w = kquant_decode(IQ4_XS, raw, rows * cols).reshape(rows, cols)
    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim != 2 or x.shape[1] != cols:
        raise ValueError("iq4xs reference: x must be (T, %d), got %s" % (cols, x.shape))
    return (x @ w.T).astype(np.float32, copy=False)


class IQ4XSMatVec(Q5KMatVec):
    """IQ4_XS matrices resident on one Intel GPU, multiplied by float32 vectors."""

    NAME = "iq4xs"
    BLOCK_BYTES = BLOCK_BYTES
    KERNEL = b"iq4xs_gemv"
    SOURCE = SOURCE


__all__ = ["SOURCE", "BLOCK_VALUES", "BLOCK_BYTES", "LANES", "reference_gemv", "IQ4XSMatVec"]
