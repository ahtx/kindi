"""OLMo 3 / 3.1 chat templates (scn-6, scn-8): Kindi's render must equal Hugging Face apply_chat_template.

Templates: tests/data/olmo3/instruct_template.jinja and think_template.jinja (allenai/Olmo-3-7B-Instruct and
Olmo-3-7B-Think chat_template.jinja, Apache-2.0). The HF comparison runs when transformers is installed; the
exact-string tests run without it.

Run: python -m unittest tests.test_ai2_chat_template
"""
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from kindi.lightning_chat import render, template_thinks  # noqa: E402
from test_ai2_olmo2_ref import write_gguf  # noqa: E402

DATA = os.path.join(HERE, "data", "olmo3")
V = 16
VOCAB = ["t%d" % i for i in range(V)]
VOCAB[5] = "<|endoftext|>"
EOS = 5

TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]

CASES = {
    "plain": ([{"role": "user", "content": "Say hello."}], None),
    "system": ([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}], None),
    "tools": ([{"role": "user", "content": "Weather in Paris?"}], TOOLS),
    "tool_round": ([{"role": "user", "content": "Weather in Paris?"},
                    {"role": "assistant", "content": None, "tool_calls": [
                        {"type": "function", "id": "c1", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
                    {"role": "tool", "tool_call_id": "c1", "content": "sunny 21C"}], TOOLS),
    "multi": ([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"},
               {"role": "user", "content": "2+2?"}], None),
}

THINK_OPEN = chr(60) + "think" + chr(62)

EXPECT_PLAIN = {
    "instruct": "<|im_start|>system\nYou are a helpful function-calling AI assistant. You do not currently have "
                "access to any functions. <functions></functions><|im_end|>\n<|im_start|>user\nSay hello.<|im_end|>\n"
                "<|im_start|>assistant\n",
    "think": "<|im_start|>system\nYou are OLMo, a helpful function-calling AI assistant built by Ai2. Your date "
             "cutoff is November 2024, and your model weights are available at https://huggingface.co/allenai. You "
             "do not currently have access to any functions. <functions></functions><|im_end|>\n"
             "<|im_start|>user\nSay hello.<|im_end|>\n<|im_start|>assistant\n" + THINK_OPEN,
}


def make_template_gguf(tmp, name):
    tpl = open(os.path.join(DATA, "%s_template.jinja" % name), encoding="utf-8").read()
    p = os.path.join(tmp, name + ".gguf")
    kv = {"general.architecture": "olmo2", "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "dbrx",
          "tokenizer.ggml.tokens": VOCAB, "tokenizer.ggml.token_type": [1] * V,
          "tokenizer.ggml.bos_token_id": EOS, "tokenizer.ggml.eos_token_id": EOS,
          "tokenizer.chat_template": tpl}
    write_gguf(p, kv, [("x", np.zeros(4, dtype="float32"))])
    return p


class TestOLMo3ChatTemplate(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="kindi-olmo3-tpl-")
        cls.paths = {n: make_template_gguf(cls.tmp, n) for n in ("instruct", "think")}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _render(self, name, msgs, tools, **kw):
        return render(self.paths[name], msgs, tools=tools, enable_thinking=False, add_generation_prompt=True,
                      special=True, **kw)

    def test_plain_render_exact(self):
        for name in ("instruct", "think"):
            got = self._render(name, [{"role": "user", "content": "Say hello."}], None)
            self.assertEqual(got, EXPECT_PLAIN[name])

    def test_no_tools_is_defined_none(self):
        # regression: an undefined `tools` took OLMo's `tools is none` else branch and failed on `tools | tojson`
        got = self._render("instruct", [{"role": "user", "content": "hi"}], None)
        self.assertIn("<functions></functions>", got)
        got = self._render("instruct", [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}], None)
        self.assertTrue(got.startswith("<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>"))

    def test_template_thinks(self):
        self.assertFalse(template_thinks(self.paths["instruct"]))
        self.assertTrue(template_thinks(self.paths["think"]))

    def test_tool_call_and_tool_result_render(self):
        msgs, tools = CASES["tool_round"]
        got = self._render("instruct", msgs, tools)
        self.assertIn('<function_calls>get_weather(city="Paris")</function_calls>', got)
        self.assertIn("<|im_start|>environment\nsunny 21C<|im_end|>", got)
        self.assertIn('{"type": "function", "function": {"name": "get_weather"', got)

    @unittest.skipUnless(os.environ.get("KINDI_HF_TEMPLATE_TEST", "1") != "0", "HF comparison disabled")
    def test_matches_hf_apply_chat_template(self):
        try:
            from transformers import AutoTokenizer
        except ImportError:
            self.skipTest("transformers not installed")
        tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Instruct")
        for name in ("instruct", "think"):
            tpl = open(os.path.join(DATA, "%s_template.jinja" % name), encoding="utf-8").read()
            for cname, (msgs, tools) in CASES.items():
                hf = tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=False,
                                             chat_template=tpl)
                got = self._render(name, msgs, tools)
                self.assertEqual(got, hf, "%s / %s differs from HF apply_chat_template" % (name, cname))


if __name__ == "__main__":
    unittest.main()
