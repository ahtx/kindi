"""Phase 8 red-green: small fused kernels on the decode path (AC8.1 hotspot 4).

rel_bias_prof: prof[h, e] = rb[e, 0..16) . rel[h, 0..16), fp16 inputs, fp32 out.
Checked against an independent NumPy reference over the model's shapes.
"""

import os
import unittest

from tests.inkling2p import have_cuda

GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"

from tests.inkling2p.test_inkling2_residual_blocks import message_gate  # noqa: E402


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class RelBiasProfile(unittest.TestCase):
    def test_matches_reference(self):
        import numpy as np
        import cupy as cp
        from kindi.inkling2p.engine import _NVFP4_SRC
        rng = np.random.default_rng(3)
        krn = cp.RawModule(code=_NVFP4_SRC).get_function("rel_bias_prof")
        for nh, extent in ((24, 1024), (24, 384), (1, 16), (3, 1000)):     # decode and full-attention extents
            rb = (rng.standard_normal((extent, 16)) * 0.1).astype(np.float16)
            rel = (rng.standard_normal((nh, 16)) * 2.0).astype(np.float16)
            ref = rel.astype(np.float64) @ rb.astype(np.float64).T          # (nh, extent)
            prof = cp.full((nh, extent), np.nan, cp.float32)
            krn((int((nh * extent + 255) // 256),), (256,),
                (cp.asarray(rb), cp.asarray(rel), prof, cp.int32(extent), cp.int32(nh)))
            cp.cuda.Device().synchronize()
            out = cp.asnumpy(prof).astype(np.float64)
            self.assertFalse(np.isnan(out).any(), "outputs unwritten at nh=%d extent=%d" % (nh, extent))
            err = np.abs(out - ref).max() / np.abs(ref).max()
            self.assertLess(err, 1e-5, "rel error %.3e at nh=%d extent=%d" % (err, nh, extent))


@unittest.skipUnless(have_cuda(), "needs a CUDA device")
class GateMerge(unittest.TestCase):
    """gate_merge reproduces the NumPy composition of _gate_merge: the official
    Inkling2LoopMessageGate, tanh on both gates (fp16 casts where the kernel rounds)."""

    def test_matches_reference_and_is_deterministic(self):
        import numpy as np
        import cupy as cp
        from kindi.inkling2p.engine import _NVFP4_SRC
        rng = np.random.default_rng(9)
        mod = cp.RawModule(code=_NVFP4_SRC)
        kgh = mod.get_function("gate_gh")
        kga = mod.get_function("gate_apply")
        d, eps = 2304, 1e-6
        h = rng.standard_normal(d).astype(np.float32) * 3.0
        m = rng.standard_normal(d).astype(np.float32) * 0.2
        wd = (rng.standard_normal((64, 2 * d)) * 0.02).astype(np.float16)
        wf = (rng.standard_normal((d, 64)) * 0.1).astype(np.float16)
        wg = (rng.standard_normal((d, 64)) * 0.1).astype(np.float16)
        ref = message_gate({"down": wd, "forget": wf, "gain": wg}, h, m, eps)
        outs = []
        for _ in range(3):
            out = cp.full(d, np.nan, cp.float32)
            gh = cp.empty(64, cp.float16)
            kgh((8,), (256,), (cp.asarray(h), cp.asarray(m), cp.asarray(wd),
                              cp.float32(eps), gh, cp.int32(d)))
            kga(((d + 255) // 256,), (256,),
                (cp.asarray(h), cp.asarray(m), gh, cp.asarray(wf), cp.asarray(wg),
                 out, cp.int32(d)))
            cp.cuda.Device().synchronize()
            outs.append(cp.asnumpy(out))
        self.assertFalse(np.isnan(outs[0]).any(), "kernel left outputs unwritten")
        err = np.abs(outs[0] - ref).max() / np.abs(ref).max()
        self.assertLess(err, 2e-5, "max rel error %.3e" % err)
        self.assertEqual(outs[0].tobytes(), outs[1].tobytes())
        self.assertEqual(outs[0].tobytes(), outs[2].tobytes())


class DwConv(unittest.TestCase):
    """dwconv_fused and dwconv_batch are Inkling2LoopShortConvolution on the GPU:
    (conv(x) + x) / sqrt(kernel_size + 1) over three stored inputs and the current one."""

    @unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
    def test_matches_reference_and_updates_state(self):
        import numpy as np
        import cupy as cp
        from kindi.inkling2p.engine import _NVFP4_SRC
        rng = np.random.default_rng(11)
        krn = cp.RawModule(code=_NVFP4_SRC).get_function("dwconv_fused")
        for C in (16, 1152, 2304):
            state_np = (rng.standard_normal((3, C)) * 0.3).astype(np.float16)
            w32 = (rng.standard_normal((C, 4)) * 0.2).astype(np.float32)
            x = (rng.standard_normal(C) * 0.5).astype(np.float32)
            for w in (w32, w32.astype(np.float16)):               # ffn_post_conv is fp16
                buf = np.concatenate([state_np, x[None, :]], 0).astype(np.float32)
                ref = ((w.astype(np.float32) * buf.T).sum(1) + x) / np.sqrt(5)     # :389
                ref_state = buf[1:].astype(np.float16)
                state = cp.asarray(state_np.copy())
                out = cp.full(C, np.nan, cp.float32)
                krn(((C + 255) // 256,), (256,),
                    (state, cp.asarray(w), cp.asarray(x), out, cp.int32(C),
                     cp.int32(1 if w.dtype == np.float16 else 0)))
                cp.cuda.Device().synchronize()
                got = cp.asnumpy(out)
                self.assertFalse(np.isnan(got).any(), "kernel left outputs unwritten at C=%d" % C)
                err = np.abs(got - ref).max() / max(1e-9, np.abs(ref).max())
                self.assertLess(err, 1e-3, "dwconv rel error %.3e at C=%d" % (err, C))
                self.assertTrue(np.array_equal(cp.asnumpy(state), ref_state),
                                "state shift wrong at C=%d" % C)

    @unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
    def test_batch_matches_single(self):
        import numpy as np
        import cupy as cp
        from kindi.inkling2p.engine import _NVFP4_SRC
        rng = np.random.default_rng(12)
        mod = cp.RawModule(code=_NVFP4_SRC)
        single, batch = mod.get_function("dwconv_fused"), mod.get_function("dwconv_batch")
        B, C = 2, 2304
        states = (rng.standard_normal((B, 3, C)) * 0.3).astype(np.float16)
        w = cp.asarray((rng.standard_normal((C, 4)) * 0.2).astype(np.float32))
        xs = (rng.standard_normal((B, C)) * 0.5).astype(np.float32)
        outs = np.zeros((B, C), np.float32)
        for slot in range(B):
            out = cp.empty(C, cp.float32)
            single(((C + 255) // 256,), (256,), (cp.asarray(states[slot].copy()), w, cp.asarray(xs[slot]),
                                               out, cp.int32(C), cp.int32(0)))
            outs[slot] = cp.asnumpy(out)
        state = cp.asarray(states.copy())
        both = cp.empty((B, C), cp.float32)
        batch(((C + 255) // 256, B), (256,), (state, w, cp.asarray(xs), both, cp.int32(C), cp.int32(0),
                                           cp.int32(B)))
        cp.cuda.Device().synchronize()
        np.testing.assert_allclose(cp.asnumpy(both), outs, rtol=1e-5, atol=1e-6)
        want = np.concatenate([states[:, 1:], xs[:, None, :].astype(np.float16)], 1)
        np.testing.assert_array_equal(cp.asnumpy(state), want)


@unittest.skipUnless(have_cuda(), "needs a CUDA device")
class AttnBiasSoftmax(unittest.TestCase):
    """attn_bias_softmax reproduces the CuPy mask/bias/sink softmax attention_fixed ran."""

    def test_matches_reference(self):
        import numpy as np
        import cupy as cp
        from kindi.inkling2p.engine import _NVFP4_SRC
        rng = np.random.default_rng(13)
        krn = cp.RawModule(code=_NVFP4_SRC).get_function("attn_bias_softmax")
        nh, T = 24, 256
        for extent, window, pos in ((1024, 1024, 170), (1024, 1024, 0), (1024, 1024, 255),
                                    (384, T, 200), (384, T, 5), (64, 16, 100),
                                    (1024, 1024, 1023), (1024, 1024, 1024), (1024, 1024, 2051)):
            att = (rng.standard_normal((nh, T)) * 2.0).astype(np.float32)
            prof = (rng.standard_normal((nh, extent)) * 1.5).astype(np.float32)
            sink = (rng.standard_normal(nh)).astype(np.float32)
            t = np.arange(T)
            dist = (pos - t + T) % T
            logical = pos - dist
            valid = (logical >= 0) & (dist < extent) & (dist < window)
            a = att + np.where(valid, prof[:, np.clip(dist, 0, extent - 1)], 0.0) + np.where(valid, 0.0, -1e30)
            comb = np.concatenate([a, sink[:, None]], 1)
            e = np.exp(comb - comb.max(1, keepdims=True))
            ref = (e / e.sum(1, keepdims=True))[:, :-1]
            p = cp.full((nh, T), np.nan, cp.float32)
            krn((nh,), (256,), (cp.asarray(att), cp.asarray(prof), cp.asarray(np.array([pos], np.int32)),
                               cp.asarray(sink), cp.int32(T), cp.int32(extent), cp.int32(window), p))
            cp.cuda.Device().synchronize()
            out = cp.asnumpy(p).astype(np.float64)
            self.assertFalse(np.isnan(out).any(), "outputs unwritten at extent=%d window=%d pos=%d" % (extent, window, pos))
            self.assertTrue(np.all(out[:, ~valid] == 0.0), "masked positions must be exactly 0")
            err = np.abs(out - ref).max()
            self.assertLess(err, 1e-6, "max abs error %.3e at extent=%d window=%d pos=%d" % (err, extent, window, pos))


if __name__ == "__main__":
    unittest.main()
