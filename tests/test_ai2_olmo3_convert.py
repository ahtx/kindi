"""Ai2 OLMo 3 / OLMo 3.1 (arch olmo2, pre-tokenizer dbrx): convert recognition (scn-1).

Run: python -m unittest tests.test_ai2_olmo3_convert  (or python tests/test_ai2_olmo3_convert.py)
"""
import json
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from kindi import convert, dense_cli  # noqa: E402


class FakeGGUF(object):
    """the two attributes dense_cli / convert read: kv (metadata) and tensors as (name, dims, type, offset)"""

    def __init__(self, kv, tensors):
        self.kv = kv
        self.tensors = tensors


def olmo_kv(**over):
    kv = {
        "general.architecture": "olmo2",
        "general.name": "Olmo-3-7B-Instruct",
        "general.basename": "Olmo-3-7B-Instruct",
        "general.size_label": "7B",
        "olmo2.block_count": 32,
        "olmo2.context_length": 65536,
        "olmo2.embedding_length": 4096,
        "olmo2.feed_forward_length": 11008,
        "olmo2.attention.head_count": 32,
        "olmo2.attention.head_count_kv": 32,
        "olmo2.attention.sliding_window": 4096,
        "olmo2.rope.freq_base": 500000.0,
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "dbrx",
        "tokenizer.chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}",
    }
    kv.update(over)
    return kv


def olmo_tensors(qtype=12, out_type=14):
    """the tensor names of the Q4_K_M file (Q4_K body, Q6_K head, F32 norms), two layers"""
    per_layer = ["attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_q_norm.weight",
                 "attn_k_norm.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
                 "post_attention_norm.weight", "post_ffw_norm.weight"]
    t = [("token_embd.weight", [4096, 100278], qtype, 0),
         ("output_norm.weight", [4096], 0, 0),
         ("output.weight", [4096, 100278], out_type, 0)]
    for l in range(2):
        for p in per_layer:
            ty = 0 if p.endswith("_norm.weight") else qtype
            t.append(("blk.%d.%s" % (l, p), [4096, 4096], ty, 0))
    return t


class TestConvertOLMo3(unittest.TestCase):
    """scn-1: convert recognises an OLMo 3 GGUF (arch olmo2, pre dbrx) as kindi_dense"""

    def test_is_dense_accepts_olmo2(self):
        g = FakeGGUF(olmo_kv(), olmo_tensors())
        self.assertTrue(dense_cli.is_dense(g), "olmo2 + dbrx + supported types must be accepted by is_dense")

    def test_choose_backend_routes_olmo2_to_dense(self):
        g = FakeGGUF(olmo_kv(), olmo_tensors())
        self.assertEqual(convert.choose_backend(g), "dense")

    def test_model_id(self):
        g = FakeGGUF(olmo_kv(), olmo_tensors())
        self.assertEqual(dense_cli.model_id(g), "olmo-3-7b-instruct")

    def test_unsupported_quant_type_is_refused(self):
        # type 10 = Q2_K: outside the dense engine's TYPES
        g = FakeGGUF(olmo_kv(), olmo_tensors(qtype=10))
        self.assertFalse(dense_cli.is_dense(g))
        with self.assertRaises(SystemExit) as cm:
            convert.choose_backend(g)
        self.assertIn("expected", str(cm.exception))

    def test_olmo2_with_unknown_pre_is_refused(self):
        g = FakeGGUF(olmo_kv(**{"tokenizer.ggml.pre": "pixtral"}), olmo_tensors())
        self.assertFalse(dense_cli.is_dense(g))

    def test_convert_writes_manifest(self):
        g = FakeGGUF(olmo_kv(), olmo_tensors())
        out = tempfile.mkdtemp(prefix="kindi-olmo3-")
        try:
            man = dense_cli.convert(g, "Olmo-3-7B-Instruct-Q4_K_M.gguf", out, "1.3.4", convert.PACK_FORMAT,
                                    lambda p: "ab" * 32, log=lambda m: None)
            with open(os.path.join(out, "kindi_pack.json")) as f:
                disk = json.load(f)
            self.assertEqual(disk["backend"], "kindi_dense")
            self.assertEqual(disk["arch"], "olmo2")
            self.assertEqual(disk["model_id"], "olmo-3-7b-instruct")
            self.assertEqual(disk["context_length"], 65536)
            self.assertEqual(disk["source_file"], "Olmo-3-7B-Instruct-Q4_K_M.gguf")
            self.assertTrue(disk["chat_template"])
            self.assertEqual(man["backend"], "kindi_dense")
        finally:
            shutil.rmtree(out, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
