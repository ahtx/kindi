"""Loading the GSQ-RCO Q2_K_XL GGUF (architecture inkling2_loop, standard ggml quants) through the
Inkling-2 Spec/Loader/Engine; the Q4_K_XL file is the cross-check for the F32 tensors."""
import os, sys, unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
NEW = os.environ.get("INK2_TEST_GSQ", "")
OLD = os.environ.get("INK2_TEST_Q4XL", "")
HAVE = os.path.exists(NEW) and os.path.exists(OLD)
GPU = os.environ.get("INK2_GPU_TESTS") == "1"


@unittest.skipUnless(HAVE, "needs both GGUFs")
class TestGsqSpecLoader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from kindi.gguf import GGUF
        from kindi.inkling2p.loader import Spec, Loader
        cls.g, cls.ga = GGUF(NEW), GGUF(OLD)
        cls.s, cls.sa = Spec(cls.g), Spec(cls.ga)
        cls.L, cls.La = Loader(cls.g), Loader(cls.ga)

    def test_geometry_matches_q4_file(self):
        for f in ("n_logical", "n_embd", "n_exp", "n_exp_used", "swa", "swa_pattern", "n_head", "n_head_kv"):
            self.assertEqual(getattr(self.s, f), getattr(self.sa, f), f)
        self.assertEqual((self.s.loop.n_stored, self.s.loop.core_start, self.s.loop.core_end, self.s.loop.n_loops),
                         (24, 6, 18, 3))

    def test_loop_gates_alias_and_message_queries_equal_q4_file(self):
        for old, new in (("attn", "q_ctrl"), ("k", "k_ctrl"), ("v", "v_ctrl"), ("mlp", "ffn_ctrl")):
            for part in ("down", "forget", "gain"):
                a = self.La.dequant("blk.9.loop_%s_%s.weight" % (old, part))
                b = self.L.dequant("blk.9.loop_%s_%s.weight" % (old, part))      # alias of loop_<new>_ctrl_*
                self.assertTrue(np.array_equal(a, b))
        q, kv = self.La.dequant("loop_res_query.weight"), self.La.dequant("loop_kv_res_query.weight")
        for ib in range(6, 18):
            i = ib - 6
            want = np.stack([q[2 * i], kv[2 * i], kv[2 * i + 1], q[2 * i + 1]])
            self.assertTrue(np.array_equal(want, self.L.dequant("blk.%d.loop_msg_query.weight" % ib)))

    def test_dense_types_are_native_by_default_and_gated_by_env(self):
        from kindi.inkling2p.loader import Loader
        L = Loader(self.g)
        self.assertIn("output.weight", L.native_dense)
        self.assertIn("blk.0.attn_q.weight", L.native_dense)
        self.assertEqual(L.where["blk.0.attn_q.weight"][2], 12)        # still its ggml type, no transcode
        self.assertEqual(len(L.raw("blk.0.attn_q.weight")[0]), 2304 * 3072 // 256 * 144)
        os.environ["INK2_NATIVE_DENSE"] = "0"
        try:
            self.assertEqual(Loader(self.g).native_dense, [])
        finally:
            del os.environ["INK2_NATIVE_DENSE"]

    def test_standard_quants_are_served_as_q8_0_close_to_reference(self):
        """CPU engines (and INK2_NATIVE_DENSE=0): transcoded to Q8_0"""
        from kindi.inkling2p import ggml as G
        self.L.disable_native_dense()
        for name in ("blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.2.attn_v.weight", "blk.0.attn_gate.weight"):
            self.assertEqual(self.L.where[name][2], 8)
            ty0 = self.L.src_ty[name]
            n = int(np.prod(self.L.where[name][1]))
            off = self.L.where[name][3]
            ref = G.ref_dequant(ty0, self.L.mm[self.g.data_start + off:self.g.data_start + off + G.nbytes(ty0, n)], n)
            got = self.L.dequant(name).reshape(-1)
            rel = np.sqrt(((ref - got) ** 2).mean() / (ref ** 2).mean())
            self.assertLess(rel, 0.01, "%s via %s: Q8_0 requant rel rms %.4f" % (name, G.TYPES[ty0][0], rel))
            self.assertGreater(rel, 0)                               # it really is a transcode, not a no-op


@unittest.skipUnless(HAVE and GPU, "needs INK2_GPU_TESTS=1 (P4)")
class TestGsqEngineDecode(unittest.TestCase):
    def test_greedy_decode_names_paris(self):
        os.environ.setdefault("INK2_ARENA_CACHE_DIR", "/dev/shm/inking-gsq-cache")
        os.makedirs(os.environ["INK2_ARENA_CACHE_DIR"], exist_ok=True)
        import cupy as cp
        from kindi.inkling2p.engine import Engine
        import json
        from kindi.tokenizer import Tok, special_tail_start
        eng = Engine(NEW, xp=cp, max_ctx=512)
        pack = os.path.expanduser("~/.kindi/pack")
        vocab = json.load(open(os.path.join(pack, "vocab.json"), encoding="utf-8"))
        tok = Tok(vocab, os.path.join(pack, "merges.txt"), first_special=special_tail_start(vocab), pre="inkling2")
        ids = tok.encode("The capital of France is")
        eng.reset()
        for t in ids:
            lg = eng.decode(t)
        out = []
        for _ in range(4):
            t = int(np.argmax(np.asarray(lg)))
            out.append(t)
            lg = eng.decode(t)
        self.assertIn("Paris", tok.decode(out))


if __name__ == "__main__":
    unittest.main()
