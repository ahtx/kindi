"""Phase 8 red-green: device-efficient NVFP4 expert GEMV (AC8.1 hotspot 2).

w4_gemv_tbl4 is the decode-path expert GEMV. Contract, checked against an
independent NumPy dequantize-and-multiply reference (no second kernel):
  * exact products: E2M1 weight x fp16 input accumulated in fp32 per scale
    group, times the per-expert alpha;
  * both arenas: card-resident rows (offset >= 0) and rows read through a
    host-registered arena (offset < 0);
  * gate/up (2304 cols) and down (1152 cols) shapes, k experts per call, k = 1,
    row counts that are not a multiple of a block's warps, several block sizes.

Run on the P4:  INK2_GPU_TESTS=1 python3 -m unittest tests.test_inkling2_w4_gemv
"""

import os
import unittest

GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"
KV = [0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.]   # E2M1 code values


def dequant_reference(plane, nblk_row, rows, alpha, ue):
    """one expert in the arena's plane layout -> float64 (rows, nblk_row*64)

    row = 9 planes x nblk_row words (plane-major). Plane 0 holds the 4 UE4M3
    scale bytes of each 64-weight block; planes 1..8 the weight bytes (byte c
    of plane wq+1: low nibble = weight j = wq*4 + c, high nibble = weight j+32)."""
    import numpy as np
    w = np.frombuffer(plane, np.uint8).reshape(rows, 9, nblk_row, 4)
    sc = np.stack([ue[w[:, 0, :, b].astype(np.int32)] * np.float64(alpha) for b in range(4)], -1)
    kv = np.array(KV)
    lo = kv[(w[:, 1:, :, :] & 15).astype(np.int32)]                     # (rows, 8 words, nblk, 4)
    hi = kv[(w[:, 1:, :, :] >> 4).astype(np.int32)]
    out = np.zeros((rows, nblk_row, 64), np.float64)
    for word in range(8):
        for c in range(4):
            j = word * 4 + c
            s2, r = j >> 3, j & 7
            out[:, :, s2 * 16 + r] += lo[:, word, :, c] * sc[:, :, s2]
            out[:, :, s2 * 16 + 8 + r] += hi[:, word, :, c] * sc[:, :, s2]
    return out.reshape(rows, nblk_row * 64)


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class W4GemvTbl4(unittest.TestCase):
    def setUp(self):
        import numpy as np
        import cupy as cp
        from kindi.inkling2p.loader import _UE4M3
        from kindi.inkling2p.engine import _NVFP4_SRC
        self.np, self.cp = np, cp
        # A value is its E2M1 code times its unsigned E4M3 scale. The engine's table is the
        # scale halved, for its doubled codes; this reference uses the true codes, so the full scale.
        self.ue = np.asarray(_UE4M3, np.float64) * 2.0
        self.ue_dev = cp.asarray(np.asarray(_UE4M3, np.float32))
        self.krn = cp.RawModule(code=_NVFP4_SRC).get_function("w4_gemv_tbl4")
        self.rng = np.random.default_rng(7)

    def build(self, k, rows, cols, n_host=0):
        """k random valid experts of block 0; the last n_host sit in a host-registered
        arena reached through negative offsets. Returns (kernel args, reference y)."""
        np, cp = self.np, self.cp
        nblk = cols // 64
        per = rows * nblk * 36
        pl = self.rng.integers(0, 256, size=(k, rows, 9, nblk, 4), dtype=np.uint8)   # plane-major
        pl[:, :, 0] = self.rng.integers(0, 118, size=(k, rows, nblk, 4))           # normal UE4M3 codes
        n_dev = k - n_host
        dev = cp.asarray(np.ascontiguousarray(pl[:n_dev]).reshape(-1))
        base = 0
        if n_host:
            host = np.ascontiguousarray(pl[n_dev:].reshape(-1))
            cp.cuda.runtime.hostRegister(host.ctypes.data, host.nbytes, 0)
            self.addCleanup(cp.cuda.runtime.hostUnregister, host.ctypes.data)
            base = host.ctypes.data
        tbl = np.zeros((1, 128), np.int64)
        for e in range(k):
            # offsets are relative to their arena: >= 0 device, < 0 host (encoded as -o-1)
            tbl[0, e] = e * per if e < n_dev else -((e - n_dev) * per) - 1
        alpha = self.rng.uniform(0.5, 2.0, size=128).astype(np.float32)
        x = (self.rng.standard_normal((k, cols)) * 0.8).astype(np.float16)
        args = (dev, base, cp.asarray(tbl), cp.asarray(alpha), self.ue_dev,
                cp.asarray(np.arange(k), np.int64), cp.asarray(x),
                cp.full((k, rows), np.nan, cp.float32),
                cp.int32(cols), cp.int32(rows), cp.int32(nblk), cp.int32(k), cp.int32(0))
        ref = np.stack([dequant_reference(pl[e].tobytes(), nblk, rows, alpha[e], self.ue)
                        @ x[e].astype(np.float64) for e in range(k)])
        return args, ref

    def run_kernel(self, args, cols, threads):
        cp = self.cp
        k, rows = int(args[11]), int(args[9])
        blocks = k * ((rows + threads // 32 - 1) // (threads // 32))     # one warp per row
        self.krn((blocks,), (threads,), args, shared_mem=(cols // 64) * 66 * 4)   # padded x row
        cp.cuda.Device().synchronize()
        return cp.asnumpy(args[7])

    def check(self, k, rows, cols, n_host=0, threads=256):
        np = self.np
        args, ref = self.build(k, rows, cols, n_host)
        out = self.run_kernel(args, cols, threads)
        self.assertFalse(np.isnan(out).any(), "kernel left outputs unwritten")
        err = np.abs(out - ref).max()
        self.assertLess(err, 2e-4 * np.abs(ref).max() + 1e-3,
                        "max abs error %.3e against reference scale %.1f" % (err, np.abs(ref).max()))

    def test_gate_up_shape_8_experts(self):
        self.check(8, 2304, 2304)

    def test_down_shape_8_experts(self):
        self.check(8, 2304, 1152)

    def test_single_expert_and_uneven_rows(self):
        self.check(1, 1000, 2304)
        self.check(3, 517, 1152)

    def test_rows_in_both_arenas(self):
        self.check(8, 512, 2304, n_host=3)

    def test_thread_block_sizes(self):
        self.check(4, 640, 2304, threads=128)
        self.check(4, 640, 1152, threads=512)

    def test_block_count_boundaries(self):
        # 32 = one shuffle chunk, 33-47 = partial second chunk, 48/49/96 = chunk-loop edges
        for cols in (2048, 2112, 3072, 3136, 4096, 6144):
            self.check(2, 40, cols)


if __name__ == "__main__":
    unittest.main()
