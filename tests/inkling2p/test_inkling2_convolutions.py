"""The short convolutions are the official Inkling2LoopShortConvolution.

``modeling_inkling2_loop.py`` (:366-391): four taps over the last three inputs and the current
one, then ::

    hidden_states = (hidden_states + residual) / math.sqrt(self.conv_kernel_size + 1)

so the output is (conv(x) + x) / sqrt(5). The dynamic variant of the full-attention visits
(:396-456) adds per-token taps to the static ones and divides by sqrt(2 * kernel + 1); there
"tap index is the backward distance" (:411, :445) for the per-token taps. In this GGUF every
convolution's taps are stored (channels, 4), oldest first (``ninfer/tools/reference/inkling2.py``,
``convolve``: weight i weights the token ``taps - 1 - i`` steps back).

The engine's helpers are checked here with the kernels they call on the GPU replaced by NumPy
matrices; the fused kernels themselves are checked on the P4 (``test_inkling2_small_kernels``).
"""
import unittest
from types import SimpleNamespace

import numpy as np

from kindi.inkling2p.engine import Engine

from tests.inkling2p.test_inkling2_residual_blocks import DIM, EMBED, FFN_CONV, VISITS, ForwardPaths

C = 16                                      # 4 heads of 4


def engine():
    e = object.__new__(Engine)
    e.xp = np
    e.s = SimpleNamespace(l_cache=4)                 # the spec's short-convolution taps
    e.nkv, e.hd = 4, C // 4
    e._gemv = lambda w, x16, out_n: w @ np.asarray(x16, np.float64)
    return e


class StaticShortConvolution(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        self.e = engine()
        self.state = (rng.standard_normal((3, C)) * 0.3).astype(np.float32)
        self.w = (rng.standard_normal((C, 4)) * 0.2).astype(np.float32)       # w[c, j]: j steps back... oldest first
        self.x = (rng.standard_normal(C) * 0.5).astype(np.float32)

    def taps(self, state, x):
        return np.concatenate([state, x[None, :]], 0)                          # oldest first

    def conv(self, state, x):
        return (self.w * self.taps(state, x).T).sum(1)

    def test_adds_the_input_and_scales(self):
        out, _ = self.e._dwconv(self.state.copy(), self.w, self.x)
        want = (self.conv(self.state, self.x) + self.x) / np.sqrt(5)
        np.testing.assert_allclose(out, want, rtol=1e-5, atol=1e-6)
        self.assertFalse(np.allclose(out, self.conv(self.state, self.x), rtol=1e-3, atol=1e-5),
                         "the tap sum alone is not the convolution's output")

    def test_shifts_its_state_in_place(self):
        state = self.state.copy()
        self.e._dwconv(state, self.w, self.x)
        np.testing.assert_array_equal(state, self.taps(self.state, self.x)[1:])


class DynamicShortConvolution(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.e = engine()
        nkv, hd = self.e.nkv, self.e.hd
        self.state = (rng.standard_normal((3, C)) * 0.3).astype(np.float32)
        self.w_static = (rng.standard_normal((C, 4)) * 0.2).astype(np.float32)  # (channels, taps)
        self.w_proj = (rng.standard_normal((nkv * 4, C)) * 0.2).astype(np.float32)
        self.dyn_in = (rng.standard_normal(C) * 0.5).astype(np.float32)
        self.x = (rng.standard_normal((nkv, hd)) * 0.5).astype(np.float32)

    def test_per_token_taps_weight_the_token_their_index_says(self):
        nkv, hd = self.e.nkv, self.e.hd
        static = self.w_static.reshape(nkv, hd, 4)                    # tap j: the token 3 - j steps back
        dyn_in = self.dyn_in.astype(np.float16).astype(np.float32)     # the engine casts its input
        dynamic = (self.w_proj @ dyn_in).reshape(nkv, 4)             # tap lag: the token lag steps back
        back = {3: self.state[0].reshape(nkv, hd), 2: self.state[1].reshape(nkv, hd),
                1: self.state[2].reshape(nkv, hd), 0: self.x}
        out = sum(static[..., j] * back[3 - j] for j in range(4))
        out = out + sum(dynamic[:, None, lag] * back[lag] for lag in range(4))
        want = (out + self.x) / np.sqrt(9)

        out, _ = self.e._dynconv(self.state.copy(), self.w_static, self.w_proj, self.dyn_in, self.x)
        np.testing.assert_allclose(out, want.flatten(), rtol=1e-5, atol=1e-6)


class ConvolutionTaps(ForwardPaths, unittest.TestCase):
    """Each of a layer's convolutions reads its own taps (the tensors exist in every block):
    post_attention_convolution ``attn_post_conv``, post_mlp_convolution ``ffn_post_conv``."""

    def engine(self, slots=1, embeddings=(EMBED,)):
        e = super().engine(slots, embeddings)
        self.taps = []
        buffers = {}
        for name in ("pconv", "mconv"):
            for buf in getattr(e, name):
                buffers[id(buf)] = name
        for name in ("bpconv", "bmconv"):
            for buf in getattr(e, name, []):
                buffers[id(buf)] = name[1:]               # the two-slot graphs' buffers
        single, batch = e._dwconv, e._dwconv_batch

        def dw(state, w, x):
            self.taps.append((buffers[id(state)], float(w[0])))
            return single(state, w, x)

        def dwb(state, w, x, B):
            self.taps.extend((buffers[id(state)], float(w[0]),) for _ in range(B))
            return batch(state, w, x, B)

        e._dwconv, e._dwconv_batch = dw, dwb
        return e

    def check(self, slots):
        after_attn = [t for name, t in self.taps if name == "pconv"]
        after_mlp = [t for name, t in self.taps if name == "mconv"]
        self.assertEqual(len(after_attn), VISITS * slots, "one convolution after attention per slot")
        self.assertEqual(len(after_mlp), VISITS * slots, "one convolution after the MoE per slot")
        self.assertEqual(set(after_attn), {1.0}, "after attention: attn_post_conv")
        self.assertEqual(set(after_mlp), {FFN_CONV}, "after the MoE: ffn_post_conv")

    def test_single_token_graph(self):
        self.single()
        self.check(1)

    def test_eager_decode(self):
        self.eager()
        self.check(1)


    def test_two_slot_graph(self):
        self.two_slot()
        self.check(2)

if __name__ == "__main__":
    unittest.main()
