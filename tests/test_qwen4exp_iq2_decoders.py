"""Public-interface tests of the IQ2_XXS / IQ2_XS / IQ1_M decoders of kindi.qwen4exp_quant (decode, nbytes).

Hand-built blocks have values computable from the format by hand; random blocks and real GGUF tensors are compared
bit-exactly with the gguf Python package (pip install gguf, the llama.cpp project's own decoders) when it is installed.
KINDI_TEST_IQ_GGUF: a GGUF with experts of all three types (Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS, first shard)."""
import os

import unittest

import numpy as np

from kindi import qwen4exp_quant as q

GGUF = os.environ.get("KINDI_TEST_IQ_GGUF", "")
F16_ONE = np.array([1.0], dtype=np.float16).view(np.uint8)


try:
    from gguf import GGMLQuantizationType, quants
except ImportError:
    quants = None


def ref_decode(ty, raw):
    b = np.frombuffer(raw, np.uint8).reshape(-1, q.BLOCK[ty][1])
    return quants.dequantize(b, GGMLQuantizationType(ty)).astype(np.float32).reshape(-1)


class Iq2Decoders(unittest.TestCase):
    def test_block_sizes(self):
        assert q.nbytes(16, 512) == 132 and q.nbytes(17, 512) == 148 and q.nbytes(29, 512) == 112
        with self.assertRaises(ValueError):
            q.nbytes(16, 100)

    def test_iq2xxs_hand_block(self):
        b = np.zeros(66, np.uint8)
        b[0:2] = F16_ONE
        # run 0: grid entry 0 (all 8 -> magnitude 8), sign index 1 (ksigns -> negate values 0 and 7), scale nibble 0
        b[2 + 4:2 + 8] = np.array([1], np.uint32).view(np.uint8)
        x = q.decode(16, b, 256)
        assert x.shape == (256,)
        assert x[0] == -1.0 and x[7] == -1.0 and (x[1:7] == 1.0).all()      # d * (0.5 + 0) * 0.25 * 8
        assert (x[8:32] == 1.0).all()                                         # sign index 0 = no negation
        b[2 + 8 + 7] = 0x20                                                   # run 1 scale nibble 2: (0.5 + 2) * 0.25 * 8
        assert q.decode(16, b, 256)[32] == 5.0

    def test_iq2xs_hand_block(self):
        b = np.zeros(74, np.uint8)
        b[0:2] = F16_ONE
        b[2:4] = np.array([1 << 9], np.uint16).view(np.uint8)                 # group 0: grid 0, sign index 1
        b[66] = 0x21                                                          # scale nibbles: first 16 values 1, last 16 values 2
        x = q.decode(17, b, 256)
        assert x[0] == -1.5 * 0.25 * 8 and x[7] == x[0] and (x[1:7] == 1.5 * 2.0).all()
        assert (x[8:16] == 3.0).all() and (x[16:32] == 2.5 * 2.0).all()

    def test_iq1m_hand_block(self):
        b = np.zeros(56, np.uint8)
        b[48 + 4:48 + 6] = np.array([0xC000], np.uint16).view(np.uint8)       # f16 1.0 = 0x3C00 spread over the top nibbles
        b[48 + 6:48 + 8] = np.array([0x3000], np.uint16).view(np.uint8)
        x = q.decode(29, b, 256)
        assert (x[:8] == -0.875).all() and np.isfinite(x).all()               # grid entry 0 = all -1, delta +1/8, scale 1
        b[32] = 0x08                                                          # delta of the first group of 8 flips to -1/8
        x = q.decode(29, b, 256)
        assert (x[:8] == -1.125).all() and (x[8:16] == -0.875).all()
        b[48:50] = np.array([2], np.uint16).view(np.uint8)                    # 3-bit scale 2 for the first 16 values: *5
        assert q.decode(29, b, 256)[0] == -1.125 * 5

    def _random(self, ty):
        rng = np.random.default_rng(ty)
        n = 256 * 96
        raw = rng.integers(0, 256, q.nbytes(ty, n), dtype=np.uint8)
        a, r = q.decode(ty, raw, n), ref_decode(ty, raw)
        assert np.array_equal(np.isnan(a), np.isnan(r))
        ok = ~np.isnan(a)
        assert np.array_equal(a[ok], r[ok])

    @unittest.skipUnless(quants, "needs the gguf package")
    def test_random_iq2xxs(self):
        self._random(16)

    @unittest.skipUnless(quants, "needs the gguf package")
    def test_random_iq2xs(self):
        self._random(17)

    @unittest.skipUnless(quants, "needs the gguf package")
    def test_random_iq1m(self):
        self._random(29)

    @unittest.skipUnless(os.path.exists(GGUF), "set KINDI_TEST_IQ_GGUF")
    @unittest.skipUnless(quants, "needs the gguf package")
    def test_real_tensors_match_reference_and_are_plausible(self):
        from kindi.gguf import GGUF as G
        g = G(GGUF)
        seen = set()
        with open(GGUF, "rb") as f:
            for name, ne, ty, off in g.tensors:
                if ty not in (16, 17, 29) or ty in seen:
                    continue
                seen.add(ty)
                n = 256 * 1024
                f.seek(g.data_start + off + q.nbytes(ty, 256 * 4096))
                raw = f.read(q.nbytes(ty, n))
                a = q.decode(ty, raw, n)
                assert np.array_equal(a, ref_decode(ty, raw))
                assert np.isfinite(a).all() and 0.001 < a.std() < 0.2 and np.abs(a).max() < 2.0
        assert seen == {16, 17, 29}


if __name__ == "__main__":
    unittest.main()
