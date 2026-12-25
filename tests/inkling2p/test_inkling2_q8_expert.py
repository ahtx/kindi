"""Phase 8 (blocking for AC8.3): Q8 expert GEMV (q8_gemv_tblp) computes every row.

Card-resident Q8 experts live in the plane layout [nblk scales | 32 byte-planes]
per row. The kernel once added the row offset only on the host-arena branch of its
offset select, so every row of a card-resident expert read row 0. Checked against an
independent NumPy dequantize-and-multiply reference, for card-resident rows
(positive offsets) and host-registered rows (negative offsets), gu and dn shapes.
"""

import os
os.environ.setdefault("INK2_REQ4_EXPERTS", "0")    # Q8-expert oracle: blocks 20-23 stay Q8_0 (default requantizes them to NVFP4)
import unittest

GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"
K, ROWS = 8, 2304


def plane_layout(gguf_rows, rows, cols):
    """GGUF Q8_0 bytes (rows, nblk, 34) -> per-row [nblk scales | nblk*32 int8].

    No padding: host file regions cannot grow and the slot cache copies experts
    verbatim; q8_gemv_tblx uses 4-byte loads when nblk*2 is not 16 B aligned.
    """
    import numpy as np
    nblk = cols // 32
    w = np.frombuffer(gguf_rows, np.uint8).reshape(rows, nblk, 34)
    return np.concatenate([w[:, :, :2].reshape(rows, -1),
                           w[:, :, 2:].reshape(rows, -1)], 1)


unpadded_layout = plane_layout


def reference(gguf_rows, rows, cols, x):
    import numpy as np
    nblk = cols // 32
    w = np.frombuffer(gguf_rows, np.uint8).reshape(rows, nblk, 34)
    sc = w[:, :, :2].copy().view(np.float16).astype(np.float64).reshape(rows, nblk, 1)
    W = (w[:, :, 2:].copy().view(np.int8).astype(np.float64) * sc).reshape(rows, cols)
    return x.astype(np.float64) @ W.T


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class Q8ExpertGemv(unittest.TestCase):
    def setUp(self):
        import numpy as np
        import cupy as cp
        from kindi.inkling2p.engine import _NVFP4_SRC
        self.np, self.cp = np, cp
        self.krn = cp.RawModule(code=_NVFP4_SRC).get_function("q8_gemv_tblx")
        self.rng = np.random.default_rng(21)

    def check(self, cols, n_host, force_stage=None):
        np, cp = self.np, self.cp
        nblk = cols // 32
        per_dev = per_host = ROWS * nblk * 34
        gguf = np.stack([self.rng.integers(0, 256, ROWS * nblk * 34, dtype=np.uint8) for _ in range(K)])
        for e in range(K):                                            # sane scales
            w = gguf[e].reshape(ROWS, nblk, 34)
            w[:, :, :2] = self.rng.uniform(0.001, 0.05, size=(ROWS, nblk, 1)).astype(np.float16).view(np.uint8)
        x = (self.rng.standard_normal((K, cols)) * 0.5).astype(np.float16)
        n_dev = K - n_host
        dev = cp.asarray(np.concatenate([plane_layout(gguf[e], ROWS, cols) for e in range(n_dev)])) if n_dev else cp.zeros(1, cp.uint8)
        base = 0
        if n_host:
            host = np.concatenate([unpadded_layout(gguf[e], ROWS, cols) for e in range(n_dev, K)])
            cp.cuda.runtime.hostRegister(host.ctypes.data, host.nbytes, 0)
            self.addCleanup(cp.cuda.runtime.hostUnregister, host.ctypes.data)
            base = host.ctypes.data
        tbl = np.zeros((1, 128), np.int64)
        for e in range(K):
            tbl[0, e] = e * per_dev if e < n_dev else -((e - n_dev) * per_host) - 1
        y = cp.full((K, ROWS), np.nan, cp.float32)
        smem = (cols // 16) * 36 * K
        stage = (1 if smem <= 44 * 1024 else 0) if force_stage is None else force_stage
        self.krn((max(1, min(65535, ROWS * K * 32 // 256)),), (256,),
                 (dev, base, cp.asarray(tbl), cp.arange(K).astype(cp.int64), cp.asarray(x), y,
                  cp.int32(cols), cp.int32(ROWS), cp.int32(K), cp.int32(0), cp.int32(stage)),
                 shared_mem=smem if stage else 0)
        cp.cuda.Device().synchronize()
        out = cp.asnumpy(y)
        self.assertFalse(np.isnan(out).any(), "kernel left outputs unwritten")
        for e in range(K):
            ref = reference(gguf[e].tobytes(), ROWS, cols, x[e])
            bad = np.abs(out[e] - ref) > 1e-5 * np.abs(ref).max() + 1e-3
            self.assertFalse(bad.any(), "expert %d (%s): %d wrong rows, first at row %d"
                             % (e, "card" if e < n_dev else "host", bad.sum(), int(np.nonzero(bad)[0][0]) if bad.any() else -1))

    def test_gate_up_shape_all_card_resident(self):
        self.check(2304, n_host=0)

    def test_down_shape_mixed_arenas(self):
        self.check(1152, n_host=3)

    def test_all_host_resident(self):
        self.check(2304, n_host=K)

    def test_unstaged_x_path(self):
        """A 64-id Q8 call exceeds 48 KB of shared x, so stage=0 reads x from
        global with a contiguous (cols/2) stride, not the padded shared stride."""
        self.check(2304, n_host=0, force_stage=0)
        self.check(1152, n_host=K, force_stage=0)


if __name__ == "__main__":
    unittest.main()
