"""w4_gemv_tbl4_multi: window-shared expert GEMV must equal w4_gemv_tbl4 bitwise per pick.

GPU-gated (INK2_GPU_TESTS=1). Synthetic plane-layout arena of several experts; ids with
repeats (groups larger than one 4-row chunk) and a masked -1; distinct x row per pick.
"""
import os
import unittest

import numpy as np

GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"


def _expert_raw(rng, rows, cols):
    b = rng.integers(0, 256, (rows, cols // 64, 36), dtype=np.uint8)
    b[:, :, :4] = rng.integers(0x28, 0x40, (rows, cols // 64, 4), dtype=np.uint8)
    return b


def _planes(raw):
    rows, nblk, _ = raw.shape
    return np.ascontiguousarray(raw.reshape(rows, nblk, 9, 4).transpose(0, 2, 1, 3)).reshape(-1)


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class W4Multi(unittest.TestCase):
    def _check(self, rows, cols, seed, ids_h=None):
        import cupy as cp
        import kindi.inkling2p.loader as base
        from kindi.inkling2p.engine import _NVFP4_SRC, Engine
        mod = cp.RawModule(code=_NVFP4_SRC)
        ref, multi = mod.get_function("w4_gemv_tbl4"), mod.get_function("w4_gemv_tbl4_multi")
        plank = mod.get_function("multi_plan")
        rng = np.random.default_rng(seed)
        nexp = max([6] + [e + 1 for e in (ids_h or [])])
        pl = [_planes(_expert_raw(rng, rows, cols)) for _ in range(nexp)]
        sz = pl[0].size
        arena = cp.asarray(np.concatenate(pl))
        off = np.zeros(128, np.int64)
        off[:nexp] = np.arange(nexp) * sz
        alpha = np.ones(128, np.float32)
        alpha[:nexp] = rng.uniform(0.5, 1.5, nexp)
        off, alpha = cp.asarray(off), cp.asarray(alpha)
        ue = cp.asarray(base._UE4M3)
        ids_h = ids_h or [0, 1, 2, 0, 3, 0, 1, -1, 4, 0, 5, 2, 0, 0, 1, 3, 0, 4, 5, 2, 1, 0,
                 3, 3, -1, 2, 1, 0, 5, 5, 4, 0]
        k = len(ids_h)
        ids = cp.asarray(ids_h, cp.int64)
        x = cp.asarray(rng.standard_normal((k, cols)).astype(np.float16))
        threads, warps = 512, 16
        bpr = (rows + warps - 1) // warps
        y0 = cp.full((k, rows), cp.nan, cp.float32)
        ref((k * bpr,), (threads,), (arena, arena, off, alpha, ue, ids, x, y0, np.int32(cols),
                                     np.int32(rows), np.int32(cols // 64), np.int32(k), np.int32(0)),
            shared_mem=(cols // 64) * 66 * 4)
        plan = cp.empty(Engine.MULTI_M * k, cp.int32)
        plank((1,), (k,), (ids, plan, np.int32(k)), shared_mem=2 * k * 4)
        y1 = cp.full((k, rows), cp.nan, cp.float32)
        multi((k * bpr,), (threads,), (arena, arena, off, alpha, ue, ids, plan, x, y1,
                                       np.int32(cols), np.int32(rows), np.int32(cols // 64),
                                       np.int32(k), np.int32(0)),
              shared_mem=Engine.MULTI_M * (cols // 64) * 66 * 2)
        a, b = y0.get(), y1.get()
        self.assertTrue(np.isfinite(a).all())
        self.assertTrue(np.array_equal(a, b), f"max abs diff {np.nanmax(np.abs(a - b))}")
        for i, e in enumerate(ids_h):
            if e < 0:
                self.assertTrue((b[i] == 0).all())

    def test_gu_shape(self):
        self._check(2 * 128, 256, 1)

    def test_all_distinct(self):
        self._check(256, 256, 3, list(range(32)))

    def test_all_equal(self):
        self._check(256, 256, 4, [5] * 32)

    def test_dn_shape(self):
        self._check(256, 128, 2)


if __name__ == "__main__":
    unittest.main()
