"""Molmo3 image input on the dense backend (scn-15): image rows over the token embeddings, the system-message fold,
the template's image parts.

Run: python -m unittest tests.test_ai2_molmo3_dense
"""
import os
import sys
import tempfile
import unittest

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from kindi import dense_ref, dense_gen  # noqa: E402
from kindi.vision import molmo3 as M  # noqa: E402


class TestMolmo3Embeds(unittest.TestCase):
    """the engine's prompt read takes the image rows at their positions instead of the token embeddings"""

    @classmethod
    def setUpClass(cls):
        from test_ai2_olmo2_ref import make_olmo2
        cls.tmp = tempfile.mkdtemp(prefix="kindi-molmo3-emb-")
        cls.path, cls.W, cls.c = make_olmo2(cls.tmp)
        cls.m = dense_ref.DenseRef(cls.path, device="cpu")

    @classmethod
    def tearDownClass(cls):
        import shutil
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_embed_rows_equal_a_token_substitution(self):
        ids = [3, 9, 1, 7]
        other = 5
        rows = self.W["token_embd.weight"][other:other + 1]
        got = self.m.logits(ids, last_only=False, embeds=(rows, {2: 0}))
        ref = self.m.logits([3, 9, other, 7], last_only=False)
        self.assertLess(float((got - ref).abs().max()), 1e-5)

    def test_no_override_is_unchanged(self):
        ids = [3, 9, 1]
        a = self.m.logits(ids, last_only=False)
        b = self.m.logits(ids, last_only=False, embeds=None)
        self.assertTrue(torch.equal(a, b))


class TestMolmo3Messages(unittest.TestCase):
    """what reaches the Molmo3 template: system text folded, image parts as {"type": "image"}"""

    def test_system_folded_into_first_user(self):
        msgs = [{"role": "system", "content": "Be brief."},
                {"role": "user", "content": "What is this?"},
                {"role": "assistant", "content": "A cat."},
                {"role": "user", "content": "And this?"}]
        out = dense_gen._fold_system(msgs)
        self.assertEqual([m["role"] for m in out], ["user", "assistant", "user"])
        self.assertEqual(out[0]["content"], "Be brief.\n\nWhat is this?")
        self.assertEqual(out[2]["content"], "And this?")

    def test_system_folded_into_content_list(self):
        msgs = [{"role": "system", "content": "Be brief."},
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                                              {"type": "text", "text": "What is this?"}]}]
        out = dense_gen._fold_system(msgs)
        self.assertEqual(out[0]["content"][0], {"type": "text", "text": "Be brief."})
        self.assertEqual(len(out[0]["content"]), 3)

    def test_no_system_is_unchanged(self):
        msgs = [{"role": "user", "content": "hi"}]
        self.assertIs(dense_gen._fold_system(msgs), msgs)

    def test_image_parts_normalized(self):
        msgs = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
            {"type": "text", "text": "what is this?"}]},
            {"role": "assistant", "content": "a cat"}]
        out = dense_gen._image_parts(msgs)
        self.assertEqual(out[0]["content"], [{"type": "image"}, {"type": "text", "text": "what is this?"}])
        self.assertEqual(out[1]["content"], "a cat")
        self.assertIs(out[1], msgs[1])


class TestMolmo3Count(unittest.TestCase):
    MMPROJ = os.environ.get("KINDI_MOLMO3_MMPROJ",
                            r"C:\development\Code-Work\.models\molmo3\molmo3-4b-mmproj-f16.gguf")

    def test_count_is_the_layout_length(self):
        if not os.path.exists(self.MMPROJ):
            self.skipTest("Molmo3 mmproj file not present")
        from PIL import Image
        v = M.Molmo3Vision(self.MMPROJ, device="cpu", log=lambda m: None)
        img = Image.new("RGB", (300, 420), (90, 120, 150))
        p = M.preprocess(torch.from_numpy(__import__("numpy").asarray(img)).permute(2, 0, 1).contiguous())
        g = p["image_grids"].tolist()
        self.assertEqual(v.count(img), len(M.layout(g[:2], g[2:])))


if __name__ == "__main__":
    unittest.main()
