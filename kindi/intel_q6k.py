# SPDX-License-Identifier: AGPL-3.0-only
"""Q6_K dequantizing GEMV on an Intel GPU through OpenCL.

The released Dory Q5_K_M file keeps its 18 ``ffn_down`` matrices and 18 attention-V matrices in
Q6_K (210-byte blocks).  The Q5_K kernel in :mod:`kindi.intel_q5k` handles the other 252
projections; this module adds the second block layout without materializing either one as float32.

A Q6_K block stores 256 values in 210 bytes: 128 bytes of low nibbles, 64 bytes of two-bit high
parts, 16 signed 8-bit scales (one per 16 values) and one fp16 block scale at the end.  The first
128 values use the first 64 low-nibble bytes, the first 32 high-part bytes and the first 8 scales;
the second half uses the next slices.  Within a half, the four 32-value parts take their high bits
from bits 0, 2, 4 and 6 of ``qh`` and their low nibbles from the low/high nibble of the same 64
bytes.  This is the layout ``kindi.qwen4exp_quant`` already decodes.

    from kindi.intel_q6k import Q6KMatVec
    with Q6KMatVec(device_name="Arc") as q6:
        q6.add("blk.1.ffn_down", raw_bytes, rows=7168, cols=2560)
        y = q6.matmul("blk.1.ffn_down", x)       # x (T, 2560) -> y (T, 7168)

The host reference used by the tests is :func:`reference_gemv`; it decodes the same bytes with the
repo's verified Q6_K decoder and does the matmul in NumPy.
"""
import numpy as np

from .intel_q5k import BLOCK_VALUES, LANES, Q5KMatVec
from .qwen4exp_quant import Q6_K
from .qwen4exp_quant import decode as kquant_decode

BLOCK_BYTES = 210

SOURCE = r"""
#define Q6K_LANES 256

/* Exact fp16 -> fp32 for the block scale.  The device may expose cl_khr_fp16, but integer
   decoding keeps the kernel buildable without it and matches NumPy on subnormals. */
static float q6k_half(ushort h) {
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

/* One work-group per (row, token): lane = half*128 + part*32 + k is the value's position. */
__kernel __attribute__((reqd_work_group_size(Q6K_LANES, 1, 1)))
void q6k_gemv(__global const uchar *w, __global const float *x, __global float *y,
              uint rows, uint cols) {
    uint row = get_global_id(0) / Q6K_LANES;
    uint tok = get_global_id(1);
    uint lane = get_local_id(0);
    uint hf = lane >> 7;
    uint r = lane & 127u;
    uint part = r >> 5;
    uint k = r & 31u;
    uint nblocks = cols >> 8;
    float acc = 0.0f;
    float comp = 0.0f;

    for (uint b = 0; b < nblocks; ++b) {
        const __global uchar *blk = w + ((size_t)row * nblocks + b) * 210u;
        uchar ql = blk[64u * hf + (part & 1u) * 32u + k];
        uint low = (part < 2u) ? (uint)(ql & 15u) : (uint)(ql >> 4u);
        uint qh = (uint)blk[128u + 32u * hf + k];
        uint high = (qh >> (2u * part)) & 3u;
        int sc = (int)blk[192u + 8u * hf + (r >> 4u)];
        if (sc > 127) sc -= 256;
        float d = q6k_half((ushort)((uint)blk[208] | ((uint)blk[209] << 8)));
        int q = (int)(low | (high << 4)) - 32;
        float term = (d * (float)sc * (float)q) * x[tok * cols + b * Q6K_LANES + lane];
        /* Compensated within the lane: each lane owns one term per 256-value block. The
           local-memory tree below is a plain float reduction, so this is not a fully compensated
           dot product; the Dory gate compares tokens, not bit-exact logits. */
        float y = term - comp;
        float t = acc + y;
        comp = (t - acc) - y;
        acc = t;
    }

    __local float part_sum[Q6K_LANES];
    part_sum[lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint stride = Q6K_LANES >> 1; stride > 0; stride >>= 1) {
        if (lane < stride) {
            part_sum[lane] += part_sum[lane + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0) {
        y[tok * rows + row] = part_sum[0];
    }
}
"""


def reference_gemv(raw, rows, cols, x):
    """CPU reference: decode the Q6_K bytes exactly, then ``x @ w.T`` in NumPy.

    ``raw`` is the tensor's stored bytes (row-major blocks), ``x`` is ``(T, cols)`` or ``(cols,)``.
    """
    rows, cols = int(rows), int(cols)
    if rows <= 0 or cols <= 0 or cols % BLOCK_VALUES:
        raise ValueError("q6k reference: cols must be a positive multiple of %d, got %d"
                         % (BLOCK_VALUES, cols))
    want = rows * (cols // BLOCK_VALUES) * BLOCK_BYTES
    raw = bytes(raw)
    if len(raw) != want:
        raise ValueError("q6k reference: %d bytes for %dx%d, expected %d"
                         % (len(raw), rows, cols, want))
    w = kquant_decode(Q6_K, raw, rows * cols).reshape(rows, cols)
    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim != 2 or x.shape[1] != cols:
        raise ValueError("q6k reference: x must be (T, %d), got %s" % (cols, x.shape))
    return (x @ w.T).astype(np.float32, copy=False)


class Q6KMatVec(Q5KMatVec):
    """Q6_K matrices resident on one Intel GPU.

    With ``share=<Q5KMatVec>`` this compiles its own program/kernel on the Q5 object's
    OpenCL context and command queue instead of creating a second device session; the
    Q5 object owns those two handles, so close this object first or close the owner, which
    closes its live shared children before the session.
    """

    NAME = "q6k"
    BLOCK_BYTES = BLOCK_BYTES
    KERNEL = b"q6k_gemv"
    SOURCE = SOURCE


__all__ = ["SOURCE", "BLOCK_VALUES", "BLOCK_BYTES", "LANES", "reference_gemv", "Q6KMatVec"]
