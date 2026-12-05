"""NVFP4 (GGUF type 40): a value is its E2M1 code times its block's E4M3 scale, times the expert's.

A 64-element block is four scale bytes (one per 16 elements) and 32 code bytes; in sub-block
``s`` the first eight elements are the low nibbles of bytes ``8s..8s+7`` and the next eight
their high nibbles. The E2M1 codes are ``0, .5, 1, 1.5, 2, 3, 4, 6`` with the sign in bit 3;
the scale byte is an unsigned E4M3 with bias 7. ggml (``kvalues_mxfp4`` doubled, the scale
halved) and the FP64 reference reach the same numbers; the engine's own decoders are pinned to
the definition here, so that no internal convention can change the weights.
"""
import unittest

import numpy as np

from kindi.inkling2p.loader import dequant_nvfp4

E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)


def e4m3(byte):
    """Unsigned E4M3 with bias 7 (0x00 and 0x7F are zero)."""
    e, m = (byte >> 3) & 15, byte & 7
    if byte in (0, 0x7F):
        return 0.0
    return np.ldexp(m, -9) if e == 0 else np.ldexp(1.0 + m / 8.0, e - 7)


def block(scale_bytes, codes):
    """36 bytes: four scales, then the codes of the 64 elements (16 per sub-block)."""
    b = bytearray(36)
    b[:4] = bytes(scale_bytes)
    for s in range(4):
        for j in range(8):
            b[4 + 8 * s + j] = (codes[16 * s + j + 8] << 4) | codes[16 * s + j]
    return bytes(b)


class Nvfp4(unittest.TestCase):
    def test_value_is_the_code_times_the_block_scale(self):
        scales = (0x38, 0x30, 0x40, 0x7F)                  # 1.0, 0.5, 2.0 and a zero scale
        codes = [c for c in range(16)] * 4                 # every code, four times
        for alpha in (1.0, 0.25):
            got = dequant_nvfp4(block(scales, codes), 64, alpha)
            want = np.concatenate([E2M1 * e4m3(scale) * alpha for scale in scales])
            np.testing.assert_allclose(got, want, rtol=1e-6, atol=0, err_msg="alpha %g" % alpha)
        self.assertEqual(float(got[3] * 4), 1.5, "code 1.5 with scale 1.0 is 1.5, not half of it")

    def test_every_scale_byte_decodes_as_e4m3(self):
        codes = [7] * 64                                    # the largest magnitude, 6
        for byte in range(256):
            got = dequant_nvfp4(block([byte] * 4, codes), 64, 1.0)
            np.testing.assert_allclose(got, 6 * e4m3(byte), err_msg="scale byte 0x%02X" % byte)


if __name__ == "__main__":
    unittest.main()
