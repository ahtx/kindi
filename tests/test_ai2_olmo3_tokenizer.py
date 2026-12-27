"""Ai2 OLMo 3 pre-tokenizer dbrx (scn-2): accepted, splits like the OLMo 3 tokenizer.json regex, special tokens.

Run: python -m unittest tests.test_ai2_olmo3_tokenizer  (or python tests/test_ai2_olmo3_tokenizer.py)
"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from kindi import bpe_tok  # noqa: E402


def fake_dbrx_tokenizer():
    """a tiny byte-level BPE: the 256 byte tokens, single capitals A..Z, and OLMo's special tokens"""
    from kindi.tokenizer import _B2U
    vocab = [v for _, v in sorted(_B2U.items(), key=lambda kv: kv[1])]   # id = byte value (0..255)
    vocab += [chr(c) for c in range(65, 91)]                             # capitals as their own tokens (256..281)
    types = [1] * len(vocab)
    merges = []
    vocab.append("<|im_end|>")
    types.append(3)
    vocab.append("<|endoftext|>")
    types.append(3)
    return {
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "dbrx",
        "tokenizer.ggml.tokens": vocab,
        "tokenizer.ggml.token_type": types,
        "tokenizer.ggml.merges": merges,
        "tokenizer.ggml.eos_token_id": len(vocab) - 1,
    }


class TestDbrxTokenizer(unittest.TestCase):
    """scn-2: the dbrx pre-tokenizer is accepted and splits like the OLMo 3 tokenizer.json regex"""

    def test_dbrx_is_accepted(self):
        tok = bpe_tok.BPETokenizer(fake_dbrx_tokenizer())
        self.assertEqual(tok.pre, "dbrx")
        self.assertFalse(tok.ignore_merges, "OLMo 3 tokenizer.json has no ignore_merges flag")

    def test_unknown_pre_still_refused(self):
        kv = fake_dbrx_tokenizer()
        kv["tokenizer.ggml.pre"] = "not-a-pre"
        with self.assertRaises(ValueError):
            bpe_tok.BPETokenizer(kv)

    def test_digits_split_in_threes(self):
        tok = bpe_tok.BPETokenizer(fake_dbrx_tokenizer())
        self.assertEqual(tok.pieces("abc12345"), ["abc", "123", "45"])

    def test_contractions_and_leading_space(self):
        tok = bpe_tok.BPETokenizer(fake_dbrx_tokenizer())
        pieces = tok.pieces("it's  1234 don't")
        self.assertEqual(pieces[:3], ["it", "'s", " "])
        self.assertIn("123", pieces)

    def test_special_tokens_are_single_ids(self):
        tok = bpe_tok.BPETokenizer(fake_dbrx_tokenizer())
        ids = tok.encode("hi<|im_end|>there", special=True)
        im_end = tok.sid["<|im_end|>"]
        self.assertIn(im_end, ids)
        self.assertEqual(ids.count(im_end), 1)
        plain = tok.encode("hi<|im_end|>there", special=False)
        self.assertNotIn(im_end, plain)

    def test_decode_roundtrip(self):
        tok = bpe_tok.BPETokenizer(fake_dbrx_tokenizer())
        text = "Hello, world! 123"
        ids = tok.encode(text, special=True)
        self.assertEqual(tok.decode(ids), text)


if __name__ == "__main__":
    unittest.main()
