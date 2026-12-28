"""Molmo3 text backbone (scn-13): the community text GGUF (arch qwen3, pre qwen2, extra grounding.* tensors) converts on
kindi_dense with model id molmo3-4b; the Molmo3 chat template renders through Kindi's jinja environment.

Run: python -m unittest tests.test_ai2_molmo3
"""
import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from kindi import convert, dense_cli  # noqa: E402
from kindi.lightning_chat import render, template_thinks  # noqa: E402
from test_ai2_olmo2_ref import write_gguf  # noqa: E402
from test_ai2_olmo3_convert import FakeGGUF  # noqa: E402

DATA = os.path.join(HERE, "data", "molmo3")


def molmo3_kv(**over):
    kv = {
        "general.architecture": "qwen3",
        "general.name": "Molmo3 4b", "general.basename": "molmo3", "general.size_label": "4B",
        "qwen3.block_count": 36, "qwen3.embedding_length": 2560, "qwen3.feed_forward_length": 9728,
        "qwen3.attention.head_count": 32, "qwen3.attention.head_count_kv": 8, "qwen3.attention.key_length": 128,
        "qwen3.rope.freq_base": 5000000.0, "qwen3.context_length": 16384,
        "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen2",
        "tokenizer.ggml.eos_token_id": 151645,
        "tokenizer.chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}",
    }
    kv.update(over)
    return kv


def molmo3_tensors():
    """the standard qwen3 tensors plus the Molmo3 grounding heads (F16) that the dense engine never reads"""
    t = [("token_embd.weight", [2560, 152064], 12, 0), ("output.weight", [2560, 152064], 14, 0),
         ("output_norm.weight", [2560], 0, 0)]
    for l in range(2):
        p = "blk.%d." % l
        t += [(p + "attn_q.weight", [2560, 4096], 12, 0), (p + "attn_k.weight", [2560, 1024], 12, 0),
              (p + "attn_v.weight", [2560, 1024], 14, 0), (p + "attn_output.weight", [4096, 2560], 12, 0),
              (p + "attn_q_norm.weight", [128], 0, 0), (p + "attn_k_norm.weight", [128], 0, 0),
              (p + "attn_norm.weight", [2560], 0, 0), (p + "ffn_norm.weight", [2560], 0, 0),
              (p + "ffn_gate.weight", [2560, 9728], 12, 0), (p + "ffn_up.weight", [2560, 9728], 12, 0),
              (p + "ffn_down.weight", [9728, 2560], 14, 0)]
    t += [("grounding.mask_q.weight", [2560, 1056], 1, 0), ("grounding.subpatch_hidden.bias", [512], 0, 0)]
    return t


class TestMolmo3Text(unittest.TestCase):

    def test_convert_recognises_molmo3_text(self):
        g = FakeGGUF(molmo3_kv(), molmo3_tensors())
        self.assertTrue(dense_cli.is_dense(g), "qwen3 + qwen2 pre + grounding.* (F16) must be accepted by the dense family")
        self.assertEqual(convert.choose_backend(g), "dense")
        self.assertEqual(dense_cli.model_id(g), "molmo3-4b")
        out = tempfile.mkdtemp(prefix="kindi-molmo3-")
        try:
            dense_cli.convert(g, "molmo3-4b-text-Q4_K_M.gguf", out, "1.3.4", convert.PACK_FORMAT,
                              lambda p: "ab" * 32, log=lambda m: None)
            with open(os.path.join(out, "kindi_pack.json")) as f:
                disk = json.load(f)
            self.assertEqual(disk["backend"], "kindi_dense")
            self.assertEqual(disk["arch"], "qwen3")
            self.assertEqual(disk["model_id"], "molmo3-4b")
            self.assertEqual(disk["context_length"], 16384)
        finally:
            shutil.rmtree(out, ignore_errors=True)

    def _template_gguf(self, tmp):
        tpl = open(os.path.join(DATA, "chat_template.jinja"), encoding="utf-8").read()
        p = os.path.join(tmp, "molmo3.gguf")
        V = 16
        vocab = ["t%d" % i for i in range(V)]
        vocab[5] = "<|im_end|>"
        kv = {"general.architecture": "qwen3", "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen2",
              "tokenizer.ggml.tokens": vocab, "tokenizer.ggml.token_type": [1] * V,
              "tokenizer.ggml.bos_token_id": 5, "tokenizer.ggml.eos_token_id": 5, "tokenizer.chat_template": tpl}
        write_gguf(p, kv, [("x", np.zeros(4, dtype="float32"))])
        return p

    def test_template_multi_turn(self):
        tmp = tempfile.mkdtemp(prefix="kindi-molmo3-tpl-")
        try:
            p = self._template_gguf(tmp)
            self.assertFalse(template_thinks(p))
            out = render(p, [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"},
                             {"role": "user", "content": "Bye"}], tools=None, enable_thinking=False,
                         add_generation_prompt=True, special=True)
            self.assertEqual(out, "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello<|im_end|>\n"
                                  "<|im_start|>user\nBye<|im_end|>\n<|im_start|>assistant\n")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_template_rejects_system_role(self):
        tmp = tempfile.mkdtemp(prefix="kindi-molmo3-tpl-")
        try:
            p = self._template_gguf(tmp)
            with self.assertRaises(ValueError):
                render(p, [{"role": "system", "content": "be nice"}, {"role": "user", "content": "Hi"}],
                       tools=None, enable_thinking=False, add_generation_prompt=True, special=True)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
