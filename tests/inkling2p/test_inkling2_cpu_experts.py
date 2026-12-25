"""Phase 6 / AC6.1 red-green: CPU execution of host-tier (stray) NVFP4 experts.

The decode graph serves card-resident picks on the GPU and, up to a per-visit cap,
computes host-tier strays on the CPU in a host-function node that overlaps the GPU's
own expert GEMVs (the alternative is the GPU reading the stray's weights over PCIe
through UVA on every occurrence).

CPU-only tests: the C expert kernel reads the engine's host-arena plane layout
(Engine._repack_host) and must equal the numpy decoder (kindi.inkling2.dequant_nvfp4)
followed by fp64 GEMVs and the engine's softcapped SwiGLU with fp16 activations.
GPU tests (INK2_GPU_TESTS=1): the dispatch kernel assigns exactly the host-tier picks
below the cap, never card-resident or slot-staged picks, and the GEMV skips them.
"""

import os
os.environ.setdefault("INK2_REQ4_EXPERTS", "0")    # Q8-expert oracle: blocks 20-23 stay Q8_0 (default requantizes them to NVFP4)
import unittest

import numpy as np

from kindi.inkling2p.loader import dequant_nvfp4

GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"
E, F = 256, 128                                   # small geometry (multiples of 64)
GCAP, UCAP = 10.0, 8.0


def _expert_raw(rng, rows, cols):
    """raw GGUF NVFP4 bytes (rows, cols/64 blocks of 36) with sane UE4M3 scales"""
    b = rng.integers(0, 256, (rows, cols // 64, 36), dtype=np.uint8)
    b[:, :, :4] = rng.integers(0x28, 0x40, (rows, cols // 64, 4), dtype=np.uint8)
    return b


def _planes(raw):
    """Engine._repack_host per-row layout: (rows, 9, nblk, 4)"""
    rows, nblk, _ = raw.shape
    return np.ascontiguousarray(raw.reshape(rows, nblk, 9, 4).transpose(0, 2, 1, 3)).reshape(-1)


def _reference(raw_gu, raw_dn, a_gu, a_dn, x):
    wg = dequant_nvfp4(raw_gu.tobytes(), raw_gu.size // 36 * 64, a_gu).reshape(2 * F, E)
    wd = dequant_nvfp4(raw_dn.tobytes(), raw_dn.size // 36 * 64, a_dn).reshape(E, F)
    g = wg.astype(np.float64) @ x.astype(np.float64)
    gv, uv = g[:F], g[F:]
    act = GCAP * np.tanh(gv / GCAP) / (1 + np.exp(-gv)) * UCAP * np.tanh(uv / UCAP)
    act = act.astype(np.float16).astype(np.float64)
    return wd.astype(np.float64) @ act


class CpuExpertKernel(unittest.TestCase):
    def setUp(self):
        from kindi.inkling2p.cpu import lib
        self.lib = lib()

    def test_plane_layout_expert_matches_numpy_decoder(self):
        rng = np.random.default_rng(7)
        raw_gu, raw_dn = _expert_raw(rng, 2 * F, E), _expert_raw(rng, E, F)
        x = rng.standard_normal(E).astype(np.float16)
        ref = _reference(raw_gu, raw_dn, 0.75, 1.25, x.astype(np.float32))
        from kindi.inkling2p.cpu import expert
        y = expert(self.lib, _planes(raw_gu), _planes(raw_dn), 0.75, 1.25, x, E, F, GCAP, UCAP, w=1.0)
        err = np.abs(y - ref).max() / np.abs(ref).max()
        self.assertLess(err, 1e-5, "CPU expert != numpy decoder (rel err %.3g)" % err)

    def test_weighted_accumulation_of_several_experts(self):
        rng = np.random.default_rng(8)
        ex = [(_expert_raw(rng, 2 * F, E), _expert_raw(rng, E, F)) for _ in range(3)]
        x = rng.standard_normal(E).astype(np.float16)
        w = [0.5, 0.3, 0.2]
        ref = sum(wi * _reference(g, d, 1.0, 1.0, x.astype(np.float32)) for wi, (g, d) in zip(w, ex))
        from kindi.inkling2p.cpu import experts
        y = experts(self.lib, [(_planes(g), _planes(d), 1.0, 1.0) for g, d in ex], w, x, E, F, GCAP, UCAP)
        self.assertLess(np.abs(y - ref).max() / np.abs(ref).max(), 1e-5)


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class CpuDispatchKernel(unittest.TestCase):
    """cpu_assign: host-tier picks (live table < 0) go to the CPU up to `cap`, in pick
    order; card-resident and slot-staged picks (live table >= 0) never do."""

    def setUp(self):
        import cupy as cp
        from kindi.inkling2p.engine import _NVFP4_SRC
        from kindi.inkling2p.cpu import VisitBuffer
        self.cp = cp
        self.assign = cp.RawModule(code=_NVFP4_SRC).get_function("cpu_assign")
        self.buf = VisitBuffer(E)
        self.tbl = cp.full((2, 128), 4096, cp.int64)                # card-resident
        for e in (3, 5, 9, 11):
            self.tbl[1, e] = -(e * 1000) - 1                         # host tier
        self.tbl[1, 7] = 8192                                       # staged into a slot this call

    def run_assign(self, ids, cap, ib=1):
        cp = self.cp
        ids = cp.asarray(ids, cp.int64)
        wts = cp.asarray(np.linspace(0.3, 0.05, len(ids)), cp.float32)
        h16 = cp.asarray(np.arange(E, dtype=np.float16) / 64)
        ids_gpu = cp.empty_like(ids)
        self.assign((1,), (128,), (ids, wts, h16, self.tbl, ids_gpu, self.buf.dev_ptr,
                                   np.int32(len(ids)), np.int32(ib), np.int32(E), np.int32(cap)))
        cp.cuda.Device().synchronize()
        return ids_gpu.get(), wts.get(), h16.get()

    def test_host_tier_picks_below_cap_go_to_cpu(self):
        ids_gpu, wts, h16 = self.run_assign([1, 3, 7, 5, 2, 9, 11, 4], cap=3)
        self.assertEqual(self.buf.n, 3)
        self.assertEqual(self.buf.keys.tolist(), [128 + 3, 128 + 5, 128 + 9])
        np.testing.assert_array_equal(self.buf.w, wts[[1, 3, 5]])
        # CPU picks are masked out of the GPU GEMV; staged (7) and beyond-cap (11) stay
        self.assertEqual(ids_gpu.tolist(), [1, -1, 7, -1, 2, -1, 11, 4])
        np.testing.assert_array_equal(self.buf.x16, h16)

    def test_cap_zero_and_card_block_dispatch_nothing(self):
        ids = [1, 3, 7, 5, 2, 9, 11, 4]
        ids_gpu, _, _ = self.run_assign(ids, cap=0)
        self.assertEqual((self.buf.n, ids_gpu.tolist()), (0, ids))
        ids_gpu, _, _ = self.run_assign(ids, cap=8, ib=0)            # block 0: all card-resident
        self.assertEqual((self.buf.n, ids_gpu.tolist()), (0, ids))

    def test_gemv_skips_masked_picks(self):
        cp = self.cp
        from kindi.inkling2p.engine import _NVFP4_SRC
        k = cp.RawModule(code=_NVFP4_SRC).get_function("w4_gemv_tbl4")
        rng = np.random.default_rng(3)
        raw = _expert_raw(rng, 2 * F, E)
        arena = cp.asarray(_planes(raw))
        off = cp.zeros(128, cp.int64)
        alpha = cp.ones(128, cp.float32)
        import kindi.inkling2p.loader as base
        ue = cp.asarray(base._UE4M3)
        x = cp.asarray(rng.standard_normal((2, E)).astype(np.float16))
        y = cp.full((2, 2 * F), cp.nan, cp.float32)
        ids = cp.asarray([0, -1], cp.int64)
        k((2 * ((2 * F + 15) // 16),), (512,), (arena, arena, off, alpha, ue, ids, x, y,
                                              np.int32(E), np.int32(2 * F), np.int32(E // 64),
                                              np.int32(2), np.int32(0)),
          shared_mem=(E // 64) * 66 * 4)
        yh = y.get()
        self.assertTrue(np.isfinite(yh[0]).all() and np.abs(yh[0]).max() > 0)
        np.testing.assert_array_equal(yh[1], 0.0)



@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class CopyOverlapKernels(unittest.TestCase):
    """slot_split: picks staged this call (slot >= 0) go to the after-join pass, every
    other pick to the overlapped pass; -1 (CPU) stays masked in both. q8_gemv_tblx skips
    masked picks with exact zeros."""

    def test_split_by_staging(self):
        import cupy as cp
        from kindi.inkling2p.engine import _NVFP4_SRC
        k = cp.RawModule(code=_NVFP4_SRC).get_function("slot_split")
        ids = cp.asarray([4, 9, -1, 7, 2], cp.int64)
        slot = cp.asarray([-1, 3, -1, 0, -1], cp.int32)
        res, miss = cp.empty_like(ids), cp.empty_like(ids)
        k((1,), (32,), (ids, slot, res, miss, np.int32(5)))
        self.assertEqual(res.get().tolist(), [4, -1, -1, -1, 2])
        self.assertEqual(miss.get().tolist(), [-1, 9, -1, 7, -1])

    def test_q8_gemv_skips_masked_picks(self):
        import cupy as cp
        from kindi.inkling2p.engine import _NVFP4_SRC
        k = cp.RawModule(code=_NVFP4_SRC).get_function("q8_gemv_tblx")
        rows, cols = 64, 256
        rng = np.random.default_rng(5)
        nblk = cols // 32
        row = np.concatenate([np.full(nblk, 0.01, np.float16).view(np.uint8),
                              rng.integers(-100, 100, nblk * 32).astype(np.int8).view(np.uint8)])
        pad = (-nblk * 2) & 15
        row = np.concatenate([row[:nblk * 2], np.zeros(pad, np.uint8), row[nblk * 2:]])
        arena = cp.asarray(np.tile(row, rows))
        off = cp.zeros(128, cp.int64)
        x = cp.asarray(rng.standard_normal((2, cols)).astype(np.float16))
        y = cp.full((2, rows), cp.nan, cp.float32)
        ids = cp.asarray([0, -1], cp.int64)
        k((16,), (256,), (arena, arena, off, ids, x, y, np.int32(cols), np.int32(rows),
                          np.int32(2), np.int32(0), np.int32(0)))
        yh = y.get()
        self.assertTrue(np.isfinite(yh[0]).all() and np.abs(yh[0]).max() > 0)
        np.testing.assert_array_equal(yh[1], 0.0)

if __name__ == "__main__":
    unittest.main()
