"""OLMo 3 backend selection (scn-10): dense when the card and memory allow, else the K-quant engine (kindi_kq).

Run: python -m unittest tests.test_ai2_backend
"""
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from kindi import convert, nanbeige_cli  # noqa: E402
from test_ai2_olmo3_convert import FakeGGUF, olmo_kv, olmo_tensors  # noqa: E402

OLMO32 = {"olmo2.embedding_length": 5120, "olmo2.attention.head_count": 40, "olmo2.attention.head_count_kv": 8,
          "olmo2.block_count": 64, "olmo2.feed_forward_length": 27648}


class TestOLMo3BackendChoice(unittest.TestCase):

    def test_is_olmo2_kq_accepts_7b_and_32b(self):
        self.assertTrue(nanbeige_cli.is_olmo2_kq(FakeGGUF(olmo_kv(), olmo_tensors())))
        self.assertTrue(nanbeige_cli.is_olmo2_kq(FakeGGUF(olmo_kv(**OLMO32), olmo_tensors())))

    def test_refuses_tied_head_or_other_pre(self):
        g = FakeGGUF(olmo_kv(), [t for t in olmo_tensors() if t[0] != "output.weight"])
        self.assertFalse(nanbeige_cli.is_olmo2_kq(g))
        g = FakeGGUF(olmo_kv(**{"tokenizer.ggml.pre": "qwen2"}), olmo_tensors())
        self.assertFalse(nanbeige_cli.is_olmo2_kq(g))

    def test_dense_when_card_and_memory_allow(self):
        g = FakeGGUF(olmo_kv(), olmo_tensors())
        with mock.patch.object(convert, "dense_runs_here", return_value=True), \
                mock.patch.object(convert, "dense_fits", return_value=True):
            self.assertEqual(convert.choose_backend(g), "dense")

    def test_nanbeige_on_kepler_or_amd(self):
        g = FakeGGUF(olmo_kv(), olmo_tensors())
        with mock.patch.object(convert, "dense_runs_here", return_value=False), \
                mock.patch.object(convert, "dense_fits", return_value=True):
            self.assertEqual(convert.choose_backend(g), "nanbeige")

    def test_nanbeige_when_too_large_for_one_card(self):
        g = FakeGGUF(olmo_kv(**OLMO32), olmo_tensors())
        with mock.patch.object(convert, "dense_runs_here", return_value=True), \
                mock.patch.object(convert, "dense_fits", return_value=False):
            self.assertEqual(convert.choose_backend(g), "nanbeige")

    def test_force_backend(self):
        g = FakeGGUF(olmo_kv(), olmo_tensors())
        self.assertEqual(convert.choose_backend(g, force="nanbeige"), "nanbeige")

    def test_kq_backend_name_and_model_id(self):
        g = FakeGGUF(olmo_kv(), olmo_tensors())
        self.assertEqual(nanbeige_cli.backend_of(g), "kindi_kq")
        self.assertEqual(nanbeige_cli.model_id(g), "olmo-3-7b-instruct")

    def test_kq_manifest(self):
        g = FakeGGUF(olmo_kv(), olmo_tensors())
        out = tempfile.mkdtemp(prefix="kindi-olmo3-kq-")
        try:
            man = nanbeige_cli.convert(g, "Olmo-3-7B-Instruct-Q4_K_M.gguf", out, "1.3.4", convert.PACK_FORMAT,
                                       lambda p: "ab" * 32, log=lambda m: None)
            with open(os.path.join(out, "kindi_pack.json")) as f:
                disk = json.load(f)
            self.assertEqual(disk["backend"], "kindi_kq")
            self.assertEqual(disk["arch"], "olmo2")
            self.assertEqual(disk["model_id"], "olmo-3-7b-instruct")
            self.assertEqual(disk["context_length"], 65536)
            self.assertEqual(man["backend"], "kindi_kq")
        finally:
            shutil.rmtree(out, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()


class TestOLMo3Sampling(unittest.TestCase):
    """OLMo 3 defaults to its model card's sampling (temperature 0.6, top_p 0.95) when a request omits it"""

    def test_default_sampling_precedence(self):
        from kindi import config, lightning_gen
        d = dict((k, str(v)) for k, v in config.DEFAULTS.items())
        self.assertEqual(lightning_gen.default_sampling(d, "temperature"), 1.0)          # (no override: MODEL_SAMPLING)
        card = {"temperature": 0.6, "top_p": 0.95, "top_k": 0, "min_p": 0.0}
        self.assertEqual(lightning_gen.default_sampling(d, "temperature", card), 0.6)
        self.assertEqual(lightning_gen.default_sampling(dict(d, temperature="0.3"), "temperature", card), "0.3")
