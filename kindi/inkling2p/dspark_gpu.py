"""CuPy execution for the fused Inkling-2-Mini DSpark drafter.

The CPU reference remains :mod:`kindi.inkling2p.dspark`.  This backend keeps real
Q8_0 matrices in their compact GGUF representation and evaluates them with the
engine's ``q8_gemv_wv`` kernel.  F32 vectors/weights and all recurrent state stay
FP32; the Markov embedding stays raw BF16 until the selected row is expanded to
FP32 on device.  No dequantized copy of a Q8_0 matrix is kept on the GPU.

``propose`` performs the base output-head projection in one batch.  Correction
projections remain serial because each recurrent state depends on the preceding
selected token.  Token selection, softcap and confidence run in a deterministic
GPU kernel; the only device-to-host transfer is one packed result copy after the
last draft row.  Returned proposal arrays are therefore NumPy arrays, while KV
caches, snapshots and weights remain on the device.

Numeric parity with the CPU reference is intentionally not bit-exact:
``q8_gemv_wv`` rounds activations to FP16 (the stored Q8_0 values are unchanged),
FP32 GEMM/Einsum reduction order can differ, and GPU libm/sin/cos can differ by
an ulp.  These differences can change a token only when top logits are nearly
tied.  ``finalize_reference`` is the deterministic CPU test seam for the GPU
selection kernel, and supplied synthetic weights exercise the same graph without
Q8 activation rounding.
"""
from __future__ import annotations

import math

import numpy as np

from ..gguf import GGUF
from .dspark import (
    BF16, F32, Q8_0, CONTEXT_HISTORY, DSparkConfig, DSparkDrafter, DraftProposal,
    state_bytes, validate_inventory,
)


# One CUDA block per draft row.  Warp reductions make both the maximum/token
# choice and the softmax mass independent of CuPy's argmax tie behavior.
_DSPARK_GPU_SRC = r"""
#include <cuda_fp16.h>

extern "C" {

__global__ void dspark_bf16_row(const unsigned short* __restrict__ w,
                                const int* __restrict__ token,
                                float* __restrict__ out, int rank) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < rank;
         i += gridDim.x * blockDim.x) {
        const unsigned int bits = ((unsigned int)w[(long long)token[0] * rank + i]) << 16;
        out[i] = __int_as_float(bits);
    }
}

__global__ void dspark_finalize(const float* __restrict__ base,
                                const float* __restrict__ correction,
                                float* __restrict__ confidence,
                                int* __restrict__ token,
                                int* __restrict__ errors,
                                int n, float cap) {
    __shared__ float warp_top[8];
    __shared__ int warp_id[8];
    __shared__ float warp_mass[8];
    __shared__ float row_top;
    __shared__ int row_id;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const long long i0 = (long long)blockIdx.x * n;
    float best = -__int_as_float(0x7f800000);
    int best_id = 0;
    int bad = 0;
    for (int i = tid; i < n; i += blockDim.x) {
        const float raw = base[i0 + i] + correction[i];
        if (!isfinite(raw)) {
            bad = 1;
            continue;
        }
        const float v = cap * tanhf(raw / cap);
        if (v > best || (v == best && i < best_id)) {
            best = v;
            best_id = i;
        }
    }
    if (bad) atomicOr(errors + blockIdx.x, 1);
    #pragma unroll
    for (int offset = 16; offset; offset >>= 1) {
        const float other = __shfl_down_sync(0xffffffffu, best, offset);
        const int other_id = __shfl_down_sync(0xffffffffu, best_id, offset);
        if (other > best || (other == best && other_id < best_id)) {
            best = other;
            best_id = other_id;
        }
    }
    if (lane == 0) {
        warp_top[warp] = best;
        warp_id[warp] = best_id;
    }
    __syncthreads();
    if (tid == 0) {
        float top = warp_top[0];
        int id = warp_id[0];
        for (int w = 1; w < (int)(blockDim.x >> 5); ++w) {
            if (warp_top[w] > top || (warp_top[w] == top && warp_id[w] < id)) {
                top = warp_top[w];
                id = warp_id[w];
            }
        }
        row_top = top;
        row_id = id;
    }
    __syncthreads();
    float mass = 0.f;
    for (int i = tid; i < n; i += blockDim.x) {
        const float raw = base[i0 + i] + correction[i];
        if (isfinite(raw)) mass += expf(cap * tanhf(raw / cap) - row_top);
    }
    #pragma unroll
    for (int offset = 16; offset; offset >>= 1) mass += __shfl_down_sync(0xffffffffu, mass, offset);
    if (lane == 0) warp_mass[warp] = mass;
    __syncthreads();
    if (tid == 0) {
        float total = 0.f;
        for (int w = 0; w < (int)(blockDim.x >> 5); ++w) total += warp_mass[w];
        token[blockIdx.x] = row_id;
        confidence[blockIdx.x] = 1.f / total;
    }
}

}  // extern C
"""


def weight_storage_plan(g, config, supplied=None):
    """Return ``name -> (storage, logical_shape, device_bytes)`` without GPU use.

    ``storage`` is ``q8``, ``bf16`` or ``f32``.  Supplied arrays are the CPU
    reference's logical arrays, so they remain F32 except for the Markov table,
    which is narrowed back to its artifact-mandated BF16 representation.
    """
    shapes = validate_inventory(g, config)
    where = {name: (ne, ty, off) for name, ne, ty, off in g.tensors}
    plan = {}
    for name, shape in shapes.items():
        if supplied is not None:
            a = np.asarray(supplied[name])
            storage = "bf16" if name == "markov_w1.weight" else "f32"
            nbytes = 2 * math.prod(shape) if storage == "bf16" else 4 * math.prod(shape)
        else:
            ty = where[name][1]
            if ty == Q8_0:
                storage, nbytes = "q8", (math.prod(shape) // 32) * 34
            elif ty == BF16 and name == "markov_w1.weight":
                storage, nbytes = "bf16", 2 * math.prod(shape)
            elif ty in (BF16, F32):
                storage, nbytes = "f32", 4 * math.prod(shape)
            else:  # validate_inventory normally catches this first.
                raise ValueError("%s: unsupported DSpark storage type %d" % (name, ty))
        plan[name] = (storage, shape, nbytes)
    return plan


def finalize_reference(base, correction, cap):
    """CPU test seam for ``dspark_finalize``.

    Returns ``(tokens, confidence, errors)``.  The lowest ID wins exact ties and
    any non-finite combined logit marks that row invalid.
    """
    base = np.asarray(base, np.float32)
    correction = np.asarray(correction, np.float32)
    if base.ndim != 2 or base.shape != correction.shape:
        raise ValueError("base and correction must have equal [rows, vocab] shapes")
    logits = base + correction
    errors = ~np.isfinite(logits).all(axis=1)
    logits = np.where(errors[:, None], -np.inf, logits).astype(np.float32, copy=False)
    capped = np.float32(cap) * np.tanh(logits / np.float32(cap))
    top = np.max(capped, axis=1)
    tokens = np.argmax(capped == top[:, None], axis=1).astype(np.int32)
    confidence = (np.float32(1) / np.sum(np.exp(capped - top[:, None]), axis=1)).astype(np.float32)
    return tokens, confidence, errors


def _unpack_result(host, k):
    """Decode the single packed D2H result buffer into caller-owned arrays."""
    raw = np.frombuffer(host, np.uint8)
    if raw.size % 12:
        raise ValueError("invalid packed DSpark result size")
    capacity = raw.size // 12
    if not 1 <= k <= capacity:
        raise ValueError("invalid draft row count")
    tokens = raw[:4 * capacity].view(np.int32)[:k].copy()
    confidence = raw[4 * capacity:8 * capacity].view(np.float32)[:k].copy()
    errors = raw[8 * capacity:12 * capacity].view(np.int32)[:k].copy()
    return tokens, confidence, errors


def result_bytes(config):
    """The block's result buffer: per drafted row its token, its confidence and an error code,
    4 bytes each."""
    return 12 * (config.block_size - 1)


def workspace_bytes(config, max_context, fixed_bytes=0):
    """A full block's working memory, a conservative estimate: the block's activations, the
    attention scores and the K/V read over the widest key range, the head's base logits, and
    ``fixed_bytes`` the drafter keeps besides. Held to the device's own high-water mark for one
    block at the context end by ``SpeculationPlan`` (measured 287.9 MiB at 24,576 against these
    terms: 288.2 + 36.0 + 6.1 + 1.3)."""
    c = config
    # the head reads block_size - 1 rows; the block's activations are block_size rows
    max_k = c.block_size - 1
    rows = c.block_size
    keys = max_context + c.block_size
    # scores are [kv heads, group, block rows, keys]; two are alive at once (each step builds
    # the next array before the previous is released)
    attention_bytes = 2 * c.n_heads * rows * keys * 4
    # K and V are read out of the cache for the block, and the score einsum allocates one more
    # array of K's size (measured at the peak: 191.9 MiB for K and V, 96.0 MiB beside them)
    kv_read_bytes = 3 * keys * c.n_kv_heads * c.head_dim * 4
    activation_bytes = (3 * rows * c.intermediate_size * 4
                        + 4 * rows * c.hidden_size * 4
                        + rows * c.n_heads * c.head_dim * 4
                        + 2 * rows * c.n_kv_heads * c.head_dim * 4)
    return (fixed_bytes + (max_k + 1) * c.unpadded_vocab_size * 4
            + attention_bytes + kv_read_bytes + activation_bytes)


class _GPUWeights:
    def __init__(self, drafter, g, config, supplied):
        self.drafter = drafter
        self.shapes = validate_inventory(g, config)
        self.plan = weight_storage_plan(g, config, supplied)
        from .loader import Loader
        self.loader = None if supplied is not None else Loader(g)
        self.cache = {}
        self.loaded_bytes = 0
        self.quantized_bytes = 0
        self.bf16_embedding_bytes = 0
        try:
            # Eager transfer/compilation keeps propose free of lazy host work.
            for name in self.shapes:
                self.get(name)
        except Exception:
            self.close()
            raise

    def get(self, name):
        if name not in self.cache:
            xp = self.drafter.xp
            storage, shape, _ = self.plan[name]
            if storage == "q8":
                from .engine import q8_repack_rows
                raw, ne, _ty, _n = self.loader.raw(name)
                if int(ne[0]) % 256:
                    raise ValueError("%s: q8_gemv_wv requires input width divisible by 256" % name)
                a = xp.asarray(q8_repack_rows(raw, int(ne[0])), dtype=xp.uint8)
                self.quantized_bytes += int(a.nbytes)
            elif storage == "bf16":
                if self.loader is None:
                    host = np.asarray(self.drafter._supplied_weights[name], np.float32)
                    a = xp.asarray((host.view(np.uint32) >> 16).astype(np.uint16), dtype=xp.uint16)
                else:
                    raw, _ne, _ty, _n = self.loader.raw(name)
                    a = xp.asarray(np.frombuffer(raw, np.uint16).reshape(shape), dtype=xp.uint16)
                self.bf16_embedding_bytes += int(a.nbytes)
            else:
                host = self.loader.dequant(name) if self.loader is not None else self.drafter._supplied_weights[name]
                a = xp.asarray(host, dtype=xp.float32)
            self.cache[name] = a
            self.loaded_bytes += int(a.nbytes)
        return self.cache[name]

    def close(self):
        if self.loader is not None:
            self.loader.close()
            self.loader = None


class DSparkDrafterGPU(DSparkDrafter):
    """Drop-in stateful drafter with CuPy execution and compact Q8_0 weights."""

    @classmethod
    def plan_bytes(cls, path, max_context):
        """What this drafter needs beside the target at ``max_context``, from the GGUF's header
        alone: no weight is read and nothing is put on the device. For the target's VRAM
        planner, which runs before the drafter exists (handoff D7)."""
        g = GGUF(path)
        config = DSparkConfig.from_gguf(g)
        weight = sum(item[2] for item in weight_storage_plan(g, config).values())
        state = state_bytes(config, max_context)
        fixed = result_bytes(config) + 4 * config.hidden_size             # results, embedding norm
        workspace = workspace_bytes(config, max_context, fixed)
        return {"weight_bytes": weight, "state_bytes": state, "workspace_bytes": workspace,
                "total_bytes": weight + state + workspace}

    def __init__(self, path, target, *, xp, max_context=4096, weights=None):
        if xp is np or not hasattr(xp, "RawModule"):
            raise ValueError("DSparkDrafterGPU requires CuPy as xp")
        super().__init__(path, target, xp=xp, max_context=max_context, weights=weights)
        self._supplied_weights = weights
        previous = self.weights
        try:
            self.weights = _GPUWeights(self, self.g, self.config, weights)
        finally:
            previous.close()
        xp = self.xp
        try:
            from .engine import _NVFP4_SRC
            self._q8_kernel = xp.RawModule(code=_NVFP4_SRC).get_function("q8_gemv_wv")
            module = xp.RawModule(code=_DSPARK_GPU_SRC)
            self._bf16_row_kernel = module.get_function("dspark_bf16_row")
            self._finalize_kernel = module.get_function("dspark_finalize")
            self._embedding_norm = xp.asarray(target.embedding_norm, dtype=xp.float32)
            if self._embedding_norm.shape != (self.config.hidden_size,):
                raise ValueError("target embedding_norm has the wrong hidden shape")
            max_k = self.config.block_size - 1
            self._result_bytes = xp.empty(result_bytes(self.config), xp.uint8)
            self._result_tokens = self._result_bytes[:4 * max_k].view(xp.int32)
            self._result_confidence = self._result_bytes[4 * max_k:8 * max_k].view(xp.float32)
            self._result_errors = self._result_bytes[8 * max_k:].view(xp.int32)
        except Exception:
            self.weights.close()
            raise

    def reset(self):
        """Discard all committed and speculative drafter state, keeping weights."""
        for cache in self._caches:
            cache.k.fill(0)
            cache.v.fill(0)
        self._context.fill(0)
        self.position = 0

    def _q8_gemv(self, weight, x, out_n):
        xp = self.xp
        in_n = x.shape[-1]
        rows = x.shape[0]
        x16 = xp.ascontiguousarray(x.reshape(rows, in_n), dtype=xp.float16)
        y = xp.empty((rows, out_n), xp.float32)
        threads = 256
        blocks = max(1, (out_n * 32 + threads - 1) // threads)
        for first in range(0, rows, 8):
            count = min(8, rows - first)
            staged = count * (in_n // 16) * 36 <= 44 * 1024
            self._q8_kernel((blocks,), (threads,),
                            (weight, x16[first:first + count], y[first:first + count],
                             xp.int32(out_n), xp.int32(in_n), xp.int32(count), xp.int32(int(staged))),
                            shared_mem=count * (in_n // 16) * 36 if staged else 0)
        return y

    def _linear(self, name, x):
        """Compact (Q8_0) weights through the kernel; the rest as one FP32 product."""
        weight = self.weights.get(name)
        if weight.dtype == self.xp.uint8:
            return self._q8_gemv(weight, x, self.weights.shapes[name][0])
        return x @ weight.T

    def _mix_batch(self, taps, row, norm):
        xp = self.xp
        fuse = self.weights.get("dspark_fuse.weight")[row]
        top = xp.max(fuse)
        weights = xp.exp(fuse - top)
        weights = weights / xp.sum(weights)
        return self.rms_norm(xp.sum(taps * weights[None, :, None], axis=1), norm)

    def _embed_token(self, prev):
        """The token's embedding row, decoded from BF16 on the device."""
        xp = self.xp
        rank = self.config.markov_rank
        out = xp.empty(rank, xp.float32)
        threads = 256
        blocks = max(1, (rank + threads - 1) // threads)
        self._bf16_row_kernel((blocks,), (threads,),
                              (self.weights.get("markov_w1.weight"), prev, out, xp.int32(rank)))
        return out

    def _begin_proposal(self, base):
        """Contiguous base rows, and the error flags of the rows about to be written cleared."""
        self._result_errors[:len(base)] = 0
        return self.xp.ascontiguousarray(base)

    def _finalize_row(self, base, row, correction_logits):
        """One block finalises the row on the device, into the packed result buffer; returns the
        token slice the next step embeds (no copy to the host until ``_proposal``)."""
        xp = self.xp
        self._finalize_kernel((1,), (256,),
                              (base[row], xp.ascontiguousarray(correction_logits),
                               self._result_confidence[row:row + 1],
                               self._result_tokens[row:row + 1], self._result_errors[row:row + 1],
                               xp.int32(self.config.unpadded_vocab_size),
                               xp.float32(self.config.softcap)))
        return self._result_tokens[row:row + 1]

    def _proposal(self, base):
        """One packed device-to-host copy for all the rows."""
        tokens, confidence, errors = _unpack_result(self._result_bytes.get(), len(base))
        if np.any(errors):
            raise ValueError("nonfinite DSpark logits")
        return DraftProposal(tokens, confidence, self.position)

    def ingest(self, taps, position=None):
        """Batched CuPy tap mix/context injection; positions remain contiguous."""
        xp, c = self.xp, self.config
        a, first, positions = self._ingest_rows(taps, position)
        for layer in range(c.n_layers):
            p = "blk.%d." % layer
            context = self._mix_batch(a, layer, self.weights.get(p + "dflare_norm.weight"))
            k = self._linear(p + "attn_k_ctx.weight", context).reshape(len(a), c.n_kv_heads, c.head_dim)
            v = self._linear(p + "attn_v_ctx.weight", context).reshape(len(a), c.n_kv_heads, c.head_dim)
            k = self._rotate(k, positions, self.weights.get(p + "attn_k_ctx_norm.weight"))
            for t, pos in enumerate(positions):
                self._caches[layer].write(pos, k[t], v[t])
        context = self._mix_batch(a, c.n_layers, self.weights.get("dspark_norm.weight"))
        for t, pos in enumerate(positions):
            self._context[pos % CONTEXT_HISTORY] = context[t]
        self.position = first + len(a)
        return self.position

    def _attention(self, layer, q, positions):
        """Non-causal GQA without materializing repeated K/V heads."""
        xp, c = self.xp, self.config
        cache = self._caches[layer]
        last = int(positions[-1])
        lo = 0 if cache.full else max(0, last - (c.sliding_window + len(positions)) + 1)
        ck, cv = cache.read(list(range(lo, last + 1)))
        group = c.n_heads // c.n_kv_heads
        qg = q.reshape(len(positions), c.n_kv_heads, group, c.head_dim)
        scores = xp.einsum("thgd,shd->hgts", qg, ck) / math.sqrt(c.head_dim)
        scores = scores - xp.max(scores, axis=-1, keepdims=True)
        probs = xp.exp(scores)
        probs = probs / xp.sum(probs, axis=-1, keepdims=True)
        return xp.einsum("hgts,shd->thgd", probs, cv).reshape(len(positions), c.n_heads * c.head_dim)

    def _anchor_norm(self):
        """The embedding norm, already on the device (validated at construction)."""
        return self._embedding_norm

    def memory_usage(self):
        """Device weight/state bytes plus a conservative max-block workspace estimate."""
        cache_bytes = sum(int(cache.k.nbytes + cache.v.nbytes) for cache in self._caches)
        context_bytes = int(self._context.nbytes)
        fixed_workspace_bytes = int(self._result_bytes.nbytes + self._embedding_norm.nbytes)
        workspace = workspace_bytes(self.config, self.max_context, fixed_workspace_bytes)
        return {"loaded_weight_bytes": self.weights.loaded_bytes,
                "total_weight_bytes": sum(item[2] for item in self.weights.plan.values()),
                "quantized_weight_bytes": self.weights.quantized_bytes,
                "bf16_embedding_bytes": self.weights.bf16_embedding_bytes,
                "kv_cache_bytes": cache_bytes,
                "recurrent_context_bytes": context_bytes,
                "state_bytes": cache_bytes + context_bytes,
                "fixed_workspace_bytes": fixed_workspace_bytes,
                "estimated_peak_workspace_bytes": workspace,
                "estimated_peak_bytes_excluding_target": self.weights.loaded_bytes + cache_bytes
                    + context_bytes + workspace}
