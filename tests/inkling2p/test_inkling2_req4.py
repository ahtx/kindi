"""INK2_REQ4_EXPERTS: Q8_0 experts (blocks 20-23) requantized to the NVFP4 block format.

CPU part: the CUDA quantizer == the FP64 reference quantizer, bitwise, and the reference really
minimises the error over its candidate scales. GPU part (INK2_GPU_TESTS=1, P4, ONE class per
process): an engine with the flag has no Q8 experts, a requantized expert's bytes are the same in
the host arena, the device static arena and a decode slot, and the host arena dequantizes (via the
GGUF NVFP4 decoder) to the FP64 reference quantization of the file's Q8 values.
"""
import os
import unittest

import numpy as np

PACK = os.environ.get("INK2_TEST_PACK", os.environ.get("INK2_PACK", os.path.expanduser("~/.kindi/pack")))
GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"


def _q8_blocks(v):
    """float values (n,) -> raw Q8_0 blocks (n/32, 34) and their exact FP64 dequantization"""
    b = v.reshape(-1, 32).astype(np.float32)
    d = (np.abs(b).max(1) / 127).astype(np.float16)
    dd = np.maximum(d.astype(np.float32), 1e-30)
    q = np.clip(np.round(b / dd[:, None]), -127, 127).astype(np.int8)
    raw = np.concatenate([d.view(np.uint8).reshape(-1, 2), q.view(np.uint8)], 1)
    return raw, (q.astype(np.float64) * d.astype(np.float64)[:, None]).reshape(-1)


class Req4Quantizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import cupy as cp
            cp.cuda.runtime.getDeviceCount()
        except Exception:
            cp = None
        cls.cp = cp
        rng = np.random.default_rng(7)
        v = rng.standard_normal(64 * 64) * 0.05
        v[:16] = 0.0                                  # all-zero sub-block
        v[16:32] *= 1e-5                              # subnormal-scale sub-block
        v[100] = 4.0                                  # outlier
        v[200:216] = np.tile([1.0, -1.0], 8)          # exact grid values
        cls.raw, cls.vals = _q8_blocks(v)

    def test_cuda_quantizer_is_bitwise_the_fp64_reference(self):
        if self.cp is None or os.environ.get("INK2_GPU_TESTS") != "1":
            self.skipTest("GPU-gated")
        from kindi.inkling2p import req4 as r
        self.assertTrue(np.array_equal(r.quantize_ref(self.vals),
                                       r.quantize_q8_gpu(self.raw.tobytes(), self.cp)))

    def test_reference_roundtrip_and_scale_search_beat_the_plain_scale(self):
        from kindi.inkling2p import req4 as r
        from kindi.inkling2p.loader import dequant_nvfp4
        q = r.quantize_ref(self.vals)
        dq = dequant_nvfp4(q.tobytes(), self.vals.size).astype(np.float64)
        err = ((dq - self.vals) ** 2).reshape(-1, 16).sum(1)
        for i in range(err.size):
            x = self.vals[i * 16:(i + 1) * 16]
            amax = np.abs(x).max()
            if amax == 0:
                self.assertEqual(err[i], 0.0)
                continue
            # plain amax/6 rounded UP to a code, nearest-grid rounding
            c0 = next((c for c in range(1, 0x7F) if r.UE4M3_FULL[c] >= amax / 6), 0x7E)
            s = r.UE4M3_FULL[c0]
            k = (np.abs(x)[:, None] / s > r.MID[None]).sum(1)
            plain = ((np.abs(x) - r.GRID[k] * s) ** 2).sum()
            self.assertLessEqual(err[i], plain * (1 + 1e-6) + 1e-30)
        # relative rms of a Gaussian block set is FP4-typical
        self.assertLess(np.sqrt(((dq - self.vals) ** 2).mean() / (self.vals ** 2).mean()), 0.12)

    def test_mutation_probe_sign_and_order(self):
        """a wrong nibble order or sign would show here: dequantizing the packed blocks reproduces signs"""
        from kindi.inkling2p import req4 as r
        from kindi.inkling2p.loader import dequant_nvfp4
        x = np.array([1, -2, 3, -4, 6, -6, .5, -.5, 0, 1.5, -1.5, 2, -3, 4, 1, -1] * 4, np.float64) * 0.01
        dq = dequant_nvfp4(r.quantize_ref(x).tobytes(), 64)
        self.assertTrue(np.array_equal(np.sign(dq), np.sign(x)))
        self.assertLess(np.abs(dq - x).max(), 0.002)


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class Req4Engine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["INK2_REQ4_EXPERTS"] = "1"
        from kindi.server import Kindi
        cls.K = Kindi({"inkling_engine": "p4", "pack": PACK, "ctx": 256}, log=lambda *a, **kw: None)
        cls.eng = cls.K.nanbeige.eng

    @classmethod
    def tearDownClass(cls):
        import gc
        cls.K = cls.eng = None
        gc.collect()

    def test_no_q8_experts_and_bytes_agree_across_host_device_and_slot(self):
        import cupy as cp
        from kindi.inkling2p import req4 as r
        eng = self.eng
        self.assertEqual([ib for ib in range(eng.s.loop.n_stored) if eng.experts[ib].ty == 8], [])
        self.assertEqual(sorted(eng.slot_pools), [40])
        host = np.frombuffer(eng.L.mm_rw, np.uint8)
        pg, pd = eng.per_exp_gu_bytes, eng.per_exp_dn_bytes
        # a Q8-origin expert: host arena bytes (plane layout) == planes of the CUDA quantization of the
        # file's Q8 blocks, whose sample rows are the FP64 reference quantization
        ib, e = 21, 5
        per_q8 = (2 * 1152 * 2304 // 32) * 34
        gg = eng.g
        _n, ne, _ty, off = [t for t in gg.tensors if t[0] == "blk.%d.ffn_gate_up_exps.weight" % ib][0]
        src = bytes(eng.L.mm[gg.data_start + off + e * per_q8: gg.data_start + off + (e + 1) * per_q8])
        cur = r.quantize_q8_gpu(src, cp).reshape(-1)
        want = eng._repack_row(cur.tobytes(), 2304 // 64, 2304)
        rows_ref = self._ref_rows(src, 3)
        self.assertTrue(np.array_equal(cur.reshape(2304, -1)[:3], rows_ref))
        o = eng.expo[ib][0] + e * pg
        self.assertEqual(bytes(host[o:o + pg]), want)
        # device static arena or a decode slot copy of the same expert
        tg = cp.asnumpy(eng.off_tbl_gu0)
        if tg[ib, e] >= 0:
            p = eng.slot_pools[40]
            dev = cp.asnumpy(p["arena"][0][int(tg[ib, e]):int(tg[ib, e]) + pg])
            self.assertEqual(bytes(dev), want)

    @staticmethod
    def _ref_rows(q8bytes, nrows):
        from kindi.inkling2p import req4 as r
        q = np.frombuffer(q8bytes, np.uint8).reshape(2304, -1, 34)[:nrows].reshape(-1, 34)
        d = q[:, :2].copy().view(np.float16).astype(np.float64)
        v = (q[:, 2:].view(np.int8).astype(np.float64) * d).reshape(-1)
        return r.quantize_ref(v).reshape(nrows, -1)

    def test_logits_identical_slots_off_vs_on_and_under_eviction(self):
        import cupy as cp
        eng = self.eng
        ids = [int(t) for t in self.K.nanbeige.tok.encode("Continue: The quick brown fox jumps")][:10]

        def run(**kw):
            eng.slot_configure(**kw)
            eng.slot_reset()
            eng.reset()
            return np.stack([cp.asnumpy(eng.replay(t)).copy() for t in ids])
        off = run(enabled=False)
        on = run(enabled=True, n4=eng.slot_pools[40]["n"])
        tiny = run(enabled=True, n4=3)
        self.assertEqual(off.tobytes(), on.tobytes())
        self.assertEqual(off.tobytes(), tiny.tobytes())
        self.assertGreater(eng.slot_stats()[40][2], 0, "tiny pool must evict")
        # staged slot bytes of requantized (Q8-origin) experts == their host arena bytes
        run(enabled=True, n4=eng.slot_pools[40]["n"])
        p = eng.slot_pools[40]
        live = [cp.asnumpy(t) for t in p["tbl"]]
        host = np.frombuffer(eng.L.mm_rw, np.uint8)
        n = 0
        for ib in eng.req4_blocks:
            for e in range(128):
                for w, per in ((0, p["per"][0]), (1, p["per"][1])):
                    o = int(live[w][ib, e])
                    if o >= p["base"][w]:
                        dev = cp.asnumpy(p["arena"][w][o:o + per])
                        h0 = int(eng.expo[ib][w]) + e * per
                        self.assertTrue(np.array_equal(dev, host[h0:h0 + per]))
                        n += 1
        self.assertGreater(n, 0, "no requantized expert was staged")


if __name__ == "__main__":
    unittest.main()
