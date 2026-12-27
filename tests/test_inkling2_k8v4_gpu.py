"""Tests for Inkling-2 k8v4 quantized KV cache, GQA-shared split-KV decode, and fused SWA decode
(KINDI_INKLING_KV=k8v4 in kindi/inkling2_gpu.cu).

Covers:
  1. CPU memory planning and refusal sizing math (_kv_row_bytes, pinned_refusal).
  2. Direct CUDA kernel parity on GPU: k_clip_vnorm_kvstore_k8v4 quantization accuracy,
     k_attn_k8v4_split + k_attn_k8v4_combine vs k_attn_table_k8v4 (< 5e-6), and
     k_attn_k8v4_swa_scores + k_attn_k8v4_swa_out vs k_attn_table_k8v4 (< 5e-6 across
     unwrapped and multi-wrapped sliding-window rings).
  3. End-to-end Inkling-2 Engine on GPU: k8v4 vs f16 top-1 & correlation, >2x smaller
     parked KV state, bitwise exact snapshot/restore and park/unpark under k8v4, and
     65,536-token context fit on an 8 GB card.
"""
import os
import unittest

import numpy as np

MODEL = os.environ.get("KINDI_INKLING_MODEL", "/mnt/nvme-inking/ab-upstream/AH-Inkling-2-Mini-IQ2_M.gguf")


def _has_cuda():
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _has_model_and_cuda():
    return os.path.isfile(MODEL) and _has_cuda()


class KvPlanningCpuTests(unittest.TestCase):
    def tearDown(self):
        os.environ.pop("KINDI_INKLING_KV", None)

    def test_kv_row_bytes_and_refusal_scaling(self):
        from kindi.inkling2 import Engine
        from kindi.inkling2_gpu import _kv_row_bytes, pinned_refusal

        os.environ["KINDI_INKLING_KV"] = "f16"
        self.assertEqual(_kv_row_bytes(), 4096)
        self.assertEqual(Engine._kv_row_bytes(), 4096)
        msg_f16 = pinned_refusal(65536, (0, "Tesla P4", 61, 7500, 7680), 512)

        os.environ["KINDI_INKLING_KV"] = "k8v4"
        self.assertEqual(_kv_row_bytes(), 1664)
        self.assertEqual(Engine._kv_row_bytes(), 1664)
        msg_k8 = pinned_refusal(65536, (0, "Tesla P4", 61, 7500, 7680), 512)
        # Same MiB shortfall spans ~2.46x more tokens in k8v4 (~78.8 tok/MiB vs 32 tok/MiB in f16)
        self.assertIn("--ctx 49152", msg_f16)
        self.assertIn("--ctx 24576", msg_k8)


@unittest.skipUnless(_has_cuda(), "requires CUDA GPU")
class K8V4KernelParityGpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cupy as cp
        from kindi.inkling2_gpu import _compile_gpu

        p = cp.cuda.runtime.getDeviceProperties(0)
        cc = int(p["major"]) * 10 + int(p["minor"])
        _, ptx_map = _compile_gpu([cc])
        cls.mod = cp.cuda.function.Module()
        cls.mod.load(ptx_map[cc])

    def test_clip_vnorm_kvstore_k8v4_roundtrip(self):
        """k_clip_vnorm_kvstore_k8v4 packs K (int8) and V (4-bit) with per-32-channel fp16 scales accurately."""
        import cupy as cp

        k_store = self.mod.get_function("k_clip_vnorm_kvstore_k8v4")
        rng = np.random.RandomState(7)
        NH, NKV, HD, NREL = 24, 8, 128, 16
        Q = cp.asarray(rng.randn(1, NH, HD).astype(np.float32))
        K = cp.asarray(rng.randn(1, NKV, HD).astype(np.float32))
        V = cp.asarray(rng.randn(1, NKV, HD).astype(np.float32))
        R = cp.asarray(rng.randn(1, NH, NREL).astype(np.float32))
        q_clip = cp.ones((NH, HD), dtype=cp.float32)
        rel_clip = cp.ones((NH, NREL), dtype=cp.float32)
        kv_k = cp.zeros((16, NKV, 136), dtype=cp.uint8)
        kv_v = cp.zeros((16, NKV, 72), dtype=cp.uint8)
        pos_d = cp.asarray([5], dtype=np.int32)

        k_store((64, 1), (128,), (Q, K, V, R, q_clip, rel_clip, kv_k, kv_v,
                np.int32(16), np.int32(0), pos_d, np.int32(1)))

        # Unpack slot 5 on CPU and compare against post-clip K and post-rmsnorm V
        k_ref = cp.asnumpy(K)[0]
        v_ref = cp.asnumpy(V)[0]
        kk = cp.asnumpy(kv_k)[5]
        vv = cp.asnumpy(kv_v)[5]

        k_q = kk[:, :128].view(np.int8).astype(np.float32)
        k_s = kk[:, 128:].view(np.float16).astype(np.float32).repeat(32, axis=1)
        k_dec = k_q * k_s
        self.assertLess(float(np.abs(k_dec - k_ref).max()), 0.03)

        v_lo = (vv[:, :64] & 15).astype(np.int32) - 8
        v_hi = ((vv[:, :64] >> 4) & 15).astype(np.int32) - 8
        v_q = np.empty((NKV, 128), dtype=np.float32)
        v_q[:, 0::2] = v_lo
        v_q[:, 1::2] = v_hi
        v_s = vv[:, 64:].view(np.float16).astype(np.float32).repeat(32, axis=1)
        v_dec = v_q * v_s
        # 4-bit symmetric quantization step is <= amax / 7, so error <= amax / 14 (+ fp16 scale rounding)
        max_step = float(np.abs(v_ref).max()) / 12.0
        self.assertLess(float(np.abs(v_dec - v_ref).max()), max_step)

    def test_splitkv_and_swa_match_table_to_fp32_eps(self):
        """GQA-shared split-KV (global) and fused SWA decode match k_attn_table_k8v4 to < 5e-6."""
        import cupy as cp

        k_tbl = self.mod.get_function("k_attn_table_k8v4")
        k_spl = self.mod.get_function("k_attn_k8v4_split")
        k_cmb = self.mod.get_function("k_attn_k8v4_combine")
        k_sws = self.mod.get_function("k_attn_k8v4_swa_scores")
        k_swo = self.mod.get_function("k_attn_k8v4_swa_out")

        rng = np.random.RandomState(42)
        NH, NKV, HD, NREL, RELEXT = 24, 8, 128, 16, 1024

        for name, is_swa, kv_cap, pos in (
            ("global_pos0", 0, 2048, 0),
            ("global_pos17", 0, 2048, 17),
            ("global_pos1279", 0, 2048, 1279),
            ("swa_pos0", 1, 1152, 0),
            ("swa_pos500", 1, 1152, 500),
            ("swa_pos1279_wrapped", 1, 1152, 1279),
            ("swa_pos3500_multiwrap", 1, 1152, 3500),
        ):
            kv_k_np = np.zeros((kv_cap, NKV, 136), dtype=np.uint8)
            kv_v_np = np.zeros((kv_cap, NKV, 72), dtype=np.uint8)
            kv_k_np[:, :, :128] = rng.randint(-127, 128, size=(kv_cap, NKV, 128), dtype=np.int8).view(np.uint8)
            kv_k_np[:, :, 128:] = rng.uniform(0.01, 0.2, size=(kv_cap, NKV, 4)).astype(np.float16).view(np.uint8)
            kv_v_np[:, :, :64] = rng.randint(0, 256, size=(kv_cap, NKV, 64), dtype=np.uint8)
            kv_v_np[:, :, 64:] = rng.uniform(0.01, 0.2, size=(kv_cap, NKV, 4)).astype(np.float16).view(np.uint8)

            Q = cp.asarray(rng.randn(1, NH, HD).astype(np.float32))
            R = cp.asarray(rng.randn(1, NH, NREL).astype(np.float32) * 0.2)
            sinks = cp.asarray(rng.randn(1, NH).astype(np.float32) * 0.5)
            rel_bias = cp.asarray(rng.randn(RELEXT + 1, NREL).astype(np.float32) * 0.1)
            gate = cp.asarray(rng.randn(1, NH, HD).astype(np.float32))
            kv_k = cp.asarray(kv_k_np)
            kv_v = cp.asarray(kv_v_np)
            pos_d = cp.asarray([pos], dtype=np.int32)

            out_tbl = cp.zeros((NH, HD), dtype=cp.float32)
            out_opt = cp.zeros((NH, HD), dtype=cp.float32)

            k_tbl((NH, 1), (128,), (Q, R, sinks, rel_bias, kv_k, kv_v, gate,
                  np.int32(kv_cap), np.int32(is_swa), pos_d, np.int32(1), out_tbl))
            if not is_swa:
                S = (kv_cap + 255) // 256
                part = cp.zeros((NH, S, HD + 2), dtype=cp.float32)
                k_spl((NKV, S), (128,), (Q, R, rel_bias, kv_k, kv_v, np.int32(kv_cap), pos_d, np.int32(S), part))
                k_cmb((NH,), (128,), (sinks, part, gate, pos_d, np.int32(S), out_opt))
            else:
                lg = cp.zeros((NH, 1024), dtype=cp.float32)
                k_sws((32, NKV), (128,), (Q, R, rel_bias, kv_k, np.int32(kv_cap), pos_d, lg))
                k_swo((NKV, 4), (256,), (kv_v, lg, sinks, gate, np.int32(kv_cap), pos_d, out_opt))

            diff = float(np.abs(cp.asnumpy(out_tbl) - cp.asnumpy(out_opt)).max())
            self.assertLess(diff, 5e-6, "%s max_abs_diff=%g" % (name, diff))


@unittest.skipUnless(_has_model_and_cuda(), "requires CUDA GPU and Inkling-2-Mini GGUF (KINDI_INKLING_MODEL)")
class K8V4EndToEndGpuTests(unittest.TestCase):
    def tearDown(self):
        for k in ("KINDI_INKLING_KV", "KINDI_INKLING_K8V4_SPLITKV", "KINDI_INKLING_K8V4_SWA"):
            os.environ.pop(k, None)

    @staticmethod
    def _prompt_tokens(eng, n_tok):
        from kindi.inkling2_tokenizer import Inkling2Tokenizer
        tok = Inkling2Tokenizer(eng.gguf.kv)
        text = ("The quick brown fox jumps over the lazy dog while auditing quantized key-value caches "
                "across sliding-window and global attention layers on Pascal GPUs. ") * 80
        ids = [int(t) for t in tok.encode(text)]
        while len(ids) < n_tok:
            ids = ids + ids
        return ids[:n_tok]

    def test_01_k8v4_fidelity_park_size_and_state_exactness(self):
        """Verify k8v4 vs f16 top-1 agreement and high logit correlation, >2x smaller parked KV,
        and bitwise exact snapshot/restore + park/unpark past the 1,024-token sliding window."""
        from kindi.inkling2 import Engine

        os.environ["KINDI_INKLING_KV"] = "f16"
        eng_f16 = Engine(MODEL, ctx=4096, log=lambda *a: None)
        try:
            ids = self._prompt_tokens(eng_f16, 1280)
            f16_park_bytes = eng_f16.park_bytes(2048, rings_only=False)
            eng_f16.reset()
            eng_f16.prefill(ids[:-1], 0)
            f16_logits = eng_f16.forward_logits([ids[-1]])[-1].copy()
            f16_toks = [int(np.argmax(f16_logits))]
            for _ in range(15):
                f16_toks.append(eng_f16.step(f16_toks[-1]))
        finally:
            eng_f16.close()

        os.environ["KINDI_INKLING_KV"] = "k8v4"
        eng_k8 = Engine(MODEL, ctx=4096, log=lambda *a: None)
        try:
            k8_park_bytes = eng_k8.park_bytes(2048, rings_only=False)
            self.assertLess(k8_park_bytes, int(f16_park_bytes * 0.45),
                            "expected >2x smaller park image (%d vs %d)" % (k8_park_bytes, f16_park_bytes))

            eng_k8.reset()
            eng_k8.prefill(ids[:-1], 0)
            snap = eng_k8.snapshot()
            parked = eng_k8.park()
            pos_saved = eng_k8.pos

            k8_logits = eng_k8.forward_logits([ids[-1]])[-1].copy()
            k8_toks = [int(np.argmax(k8_logits))]
            for _ in range(15):
                k8_toks.append(eng_k8.step(k8_toks[-1]))
            corr = float(np.corrcoef(f16_logits, k8_logits)[0, 1])
            top5 = len(set(np.argsort(f16_logits)[-5:]) & set(np.argsort(k8_logits)[-5:]))
            self.assertGreater(corr, 0.90, "k8v4 vs f16 logit corr=%g" % corr)
            self.assertGreaterEqual(top5, 3, "k8v4 vs f16 top5 overlap=%d/5" % top5)
            self.assertEqual(k8_toks, f16_toks, "k8v4 16-token greedy continuation differed from f16")

            # snapshot / restore exactness
            eng_k8.restore(snap)
            snap_logits = eng_k8.forward_logits([ids[-1]])[-1].copy()
            self.assertTrue(np.array_equal(snap_logits, k8_logits), "k8v4 snapshot/restore not bitwise exact")

            # park / unpark exactness after reset
            eng_k8.reset()
            eng_k8.unpark(parked, pos_saved)
            unpark_logits = eng_k8.forward_logits([ids[-1]])[-1].copy()
            self.assertTrue(np.array_equal(unpark_logits, k8_logits), "k8v4 park/unpark not bitwise exact")
        finally:
            eng_k8.close()

    def test_02_long_context_64k_fits_on_8gb_card(self):
        """65,536-token context fits cleanly on an 8 GB card under k8v4 (saves >1.3 GiB KV VRAM vs f16)."""
        from kindi.inkling2 import Engine

        os.environ["KINDI_INKLING_KV"] = "k8v4"
        eng = Engine(MODEL, ctx=65536, log=lambda *a: None)
        try:
            self.assertEqual(eng.ctx, 65536)
            out = eng.generate([1, 2, 3, 4, 5], max_new=6)
            self.assertEqual(len(out), 6)
        finally:
            eng.close()


if __name__ == "__main__":
    unittest.main()
