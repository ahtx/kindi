"""The tokenizer's special tokens: where a vocabulary says they begin.

``Tok`` was written for the Qwen3.5 vocabulary, whose special tokens begin at a fixed id. The
Inkling-2-Mini backend reused it with a 200,058-entry vocabulary, the scan started past the end,
and the model's special tokens (``<|message_system|>``, ``<|endoftext|>``, ...) were spelled out
as ordinary text: a short rendered chat prompt came out at 173 ids instead of about 35, and the
model read its chat template as text. The backend's wiring is held by
``test_inkling2_generation.GenerateBehavioral.test_the_chat_templates_tokens_are_single_ids``.
"""
import os
import tempfile
import unittest

from kindi.tokenizer import Tok, gpt2_bytes, special_tail_start

A, B = gpt2_bytes("a"), gpt2_bytes("b")


class SpecialTail(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.merges = os.path.join(self.tmp.name, "merges.txt")
        with open(self.merges, "w", encoding="utf-8") as f:
            f.write("")                       # no merges: every byte is its own token

    def tearDown(self):
        self.tmp.cleanup()

    def test_the_trailing_run_of_special_tokens_is_found(self):
        vocab = [A, B, "<|a|>", "<|b|>"]
        self.assertEqual(special_tail_start(vocab), 2)
        self.assertEqual(special_tail_start([[A], [B], ["<|a|>"]]), 2, "entries given as lists")
        self.assertIsNone(special_tail_start([A, B]), "no special token")
        self.assertIsNone(special_tail_start([]), "empty vocabulary")
        self.assertIsNone(special_tail_start([A, "<|a|>", B]), "the run does not reach the end")
        self.assertEqual(special_tail_start(["<|a|>", "<|b|>"]), 0, "a run that is the whole vocabulary")

    def test_with_the_start_given_each_special_token_is_one_id(self):
        vocab = [A, B, "<|a|>", "<|b|>"]
        tok = Tok(vocab, self.merges, first_special=special_tail_start(vocab))
        self.assertEqual(tok.encode("<|a|>"), [2])
        self.assertEqual(tok.encode("<|b|>"), [3])
        self.assertEqual(tok.encode("<|a|><|b|>"), [2, 3], "adjacent specials, nothing between")
        self.assertEqual(tok.encode("b<|b|>a"), [1, 3, 0], "a special inside plain text")
        self.assertEqual(tok.encode("ba"), [1, 0], "plain text is unchanged")

    def test_a_special_that_is_not_special_to_the_model_stays_text(self):
        """Only the trailing run is special: an entry that merely looks like one, below the run,
        is ordinary vocabulary (Qwen3.5's base vocabulary holds ``<br>`` and the like)."""
        vocab = [A, B, "<|a|>x", "<|a|>", "<|b|>"]
        tok = Tok(vocab, self.merges, first_special=special_tail_start(vocab))
        self.assertEqual(tok.added, ["<|a|>", "<|b|>"])


class PreTokenizer(unittest.TestCase):
    """Inkling-2-Mini's tokenizer.json splits digits \\p{N}{1,3} and glues a contraction to the word before it;
    Qwen3.5's pattern (the default) has one digit per piece. llama.cpp (pre "inkling2") agrees with the former:
    "call_01" is ``call _ 01`` there (checked on the eval texts with llama-tokenize)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.merges = os.path.join(self.tmp.name, "merges.txt")
        with open(self.merges, "w", encoding="utf-8") as f:
            for a, b in (("0", "1"), ("01", "2"), ("d", "o"), ("do", "n"), ("don", "'"), ("don'", "t")):
                f.write("%s %s\n" % (a, b))
        self.vocab = [c for c in "0123456789don't_ "] + ["01", "012", "do", "don", "don'", "don't", "<|s|>"]

    def tearDown(self):
        self.tmp.cleanup()

    def tok(self, **kw):
        return Tok(self.vocab, self.merges, first_special=len(self.vocab) - 1, **kw)

    def ids(self, tok, text):
        return [self.vocab[i] for i in tok.encode(text)]

    def test_inkling2_groups_up_to_three_digits(self):
        t = self.tok(pre="inkling2")
        self.assertEqual(self.ids(t, "012"), ["012"])
        self.assertEqual(self.ids(t, "0123"), ["012", "3"])
        self.assertEqual(self.ids(t, "01_01"), ["01", "_", "01"])

    def test_inkling2_glues_a_contraction_to_its_word(self):
        self.assertEqual(self.ids(self.tok(pre="inkling2"), "don't"), ["don't"])

    def test_the_default_is_still_qwen35(self):
        t = self.tok()
        self.assertEqual(self.ids(t, "012"), ["0", "1", "2"], "one digit per piece")
        self.assertEqual(self.ids(t, "don't"), ["don", "'", "t"])

    def test_an_unknown_pre_is_refused(self):
        with self.assertRaises(ValueError):
            self.tok(pre="nope")


class LongTextKeepsThePreTokenizer(unittest.TestCase):
    """Long texts go through Kindi's native encoder (kindi.fasttok); it must split as the model's pattern does.
    It was built with the Qwen3.5 rules whatever ``pre`` said: "512" became "5", "1", "2" (13% more tokens)."""

    def encode(self, pre, text):
        with tempfile.TemporaryDirectory() as d:
            m = os.path.join(d, "merges.txt")
            with open(m, "w", encoding="utf-8") as f:
                f.write("5 1\n51 2\n")
            vocab = [gpt2_bytes(chr(c)) for c in range(32, 127)] + ["51", "512", "<|a|>"]
            tok = Tok(vocab, m, first_special=len(vocab) - 1, pre=pre)
            return [vocab[i] for i in tok.encode(text)]

    def test_digits_group_by_three_at_every_length(self):
        for n in (1, 20000):
            got = self.encode("inkling2", "512 " * n)
            self.assertEqual(got[:3], ["512", gpt2_bytes(" "), "512"][:len(got)][:3])
            self.assertEqual(got.count("512"), n)

    def test_qwen_still_splits_digits(self):
        self.assertNotIn("512", self.encode("qwen35", "512 " * 20000))


if __name__ == "__main__":
    unittest.main()
