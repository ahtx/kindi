"""Clean-room tests for IQ1_S (type 19, 256 values / 50 bytes) in kindi.qwen4exp_quant.

Compares decode() and nbytes() against:
  - hand-computed expected values from the GGUF IQ1_S block layout;
  - the gguf Python package (when installed) on random blocks and real GSQ-RCO tensors.
"""
import os
import unittest
import numpy as np

from kindi import qwen4exp_quant as q
from kindi.gguf import GGUF

GSQ_GGUF = os.environ.get("KINDI_TEST_IQ1S_GGUF", "/mnt/nvme-inking/inking/Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf")

try:
    from gguf import GGMLQuantizationType, quants
except ImportError:
    quants = None


class TestIQ1SDecoder(unittest.TestCase):
    def test_nbytes(self):
        self.assertEqual(q.nbytes(q.IQ1_S, 256), 50)
        self.assertEqual(q.nbytes(q.IQ1_S, 2304), 9 * 50)
        self.assertEqual(q.NAMES[q.IQ1_S], "IQ1_S")

    def test_hand_built_block(self):
        # d = 1.0, qs = all 0, qh = 0 -> idx = 0, scale s = 0 -> dl = 1.0, delta = +0.125
        # qh = 0x9000 -> s = 1 -> dl = 3.0, delta = -0.125
        *_, g1 = q._iq2_tables()
        b = np.zeros((1, 50), dtype=np.uint8)
        b[0, 0:2] = np.array([1.0], dtype=np.float16).view(np.uint8)
        b[0, 34:36] = np.array([0x0000], dtype=np.uint16).view(np.uint8)
        b[0, 36:38] = np.array([0x9000], dtype=np.uint16).view(np.uint8)
        got = q.decode(q.IQ1_S, b.tobytes(), 256)
        self.assertEqual(got.shape, (256,))
        np.testing.assert_array_equal(got[0:8], g1[0].astype(np.float32) + 0.125)
        np.testing.assert_array_equal(got[32:40], 3.0 * (g1[0].astype(np.float32) - 0.125))

    @unittest.skipUnless(quants is not None, "gguf package not installed")
    def test_random_blocks_bit_exact(self):
        rng = np.random.default_rng(19)
        raw = rng.integers(0, 256, size=(64, 50), dtype=np.uint8)
        raw[:, 0:2] = rng.uniform(-2.0, 2.0, size=(64, 1)).astype(np.float16).view(np.uint8)
        got = q.decode(q.IQ1_S, raw.tobytes(), 64 * 256)
        ref = quants.dequantize(raw, GGMLQuantizationType.IQ1_S).reshape(-1).astype(np.float32)
        np.testing.assert_array_equal(got.view(np.uint32), ref.view(np.uint32))

    @unittest.skipUnless(quants is not None and os.path.exists(GSQ_GGUF), "gguf or GSQ file not available")
    def test_real_gsq_tensors_bit_exact(self):
        g = GGUF(GSQ_GGUF)
        mm = np.memmap(GSQ_GGUF, np.uint8, "r")
        checked = 0
        for name, dims, ty, off in g.tensors:
            if ty != q.IQ1_S:
                continue
            raw = np.array(mm[g.data_start + off:g.data_start + off + 32 * 50], copy=True).reshape(32, 50)
            got = q.decode(q.IQ1_S, raw.tobytes(), 32 * 256)
            ref = quants.dequantize(raw, GGMLQuantizationType.IQ1_S).reshape(-1).astype(np.float32)
            np.testing.assert_array_equal(got.view(np.uint32), ref.view(np.uint32), err_msg=name)
            checked += 1
        self.assertGreaterEqual(checked, 1)


if __name__ == "__main__":
    unittest.main()
