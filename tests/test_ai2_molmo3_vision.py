"""Molmo3 image preprocessing (scn-14): parity with transformers' Molmo2ImageProcessor / Molmo3 position ids.

Run: python -m unittest tests.test_ai2_molmo3_vision
"""
import os
import sys
import unittest

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from kindi.vision import molmo3 as M  # noqa: E402


def _hf_processor():
    try:
        from transformers.models.molmo2.image_processing_molmo2 import Molmo2ImageProcessor
    except ImportError:
        return None
    return Molmo2ImageProcessor(size={"height": 378, "width": 378}, patch_size=14, pooling_size=[2, 2], max_crops=8,
                                overlap_margins=[4, 4], resample=2, rescale_factor=1.0 / 255, image_mean=[0.5] * 3,
                                image_std=[0.5] * 3, do_resize=True, do_rescale=True, do_normalize=True,
                                do_convert_rgb=True)


class TestMolmo3Preprocess(unittest.TestCase):

    def test_shapes_and_layout(self):
        for (h, w), crops in (((200, 150), 2), ((300, 420), 3), ((500, 500), 5), ((1080, 1920), 9)):
            img = torch.randint(0, 256, (3, h, w), generator=torch.Generator().manual_seed(h), dtype=torch.uint8)
            out = M.preprocess(img)
            self.assertEqual(out["image_num_crops"], crops, (h, w))
            self.assertEqual(tuple(out["pixel_values"].shape), (crops, 27 * 27, 14 * 14 * 3))
            g = out["image_grids"].tolist()
            self.assertEqual(g[:2], [14, 14])                     # the low-res 378x378 view, pooled 2x2
            self.assertEqual(out["image_token_pooling"].shape, (g[0] * g[1] + g[2] * g[3], 4))
            self.assertEqual(tuple(out["image_position_ids"].shape), (crops, 729, 3))
            lo = out["image_position_ids"][0]                     # the low-res crop: time 0, 27x27 grid
            self.assertTrue(bool((lo[:, 0] == 0).all()))
            self.assertEqual(int(lo[:, 1].max()), 26)
            self.assertEqual(int(lo[:, 2].max()), 26)
            hi = out["image_position_ids"][1:, :, 0]             # crops: time 1 on pooled patches, 0 on the overlap margins
            self.assertTrue(bool((hi >= 1).any()) and bool((hi <= 1).all()))

    def test_matches_transformers_processor(self):
        proc = _hf_processor()
        if proc is None:
            self.skipTest("transformers Molmo2ImageProcessor not available")
        try:
            from transformers.models.molmo3.processing_molmo3 import get_image_position_ids
        except ImportError:
            self.skipTest("transformers Molmo3 not available")
        for (h, w) in ((300, 420), (500, 500), (1080, 1920), (200, 150)):
            img = torch.randint(0, 256, (3, h, w), generator=torch.Generator().manual_seed(h * 1000 + w),
                                dtype=torch.uint8)
            hf = proc(images=[img], return_tensors="pt")
            ours = M.preprocess(img)
            self.assertLess(float((hf["pixel_values"] - ours["pixel_values"]).abs().max()), 1e-5, (h, w))
            self.assertTrue(torch.equal(hf["image_token_pooling"].to(torch.int64), ours["image_token_pooling"]))
            self.assertTrue(torch.equal(hf["image_grids"][0], ours["image_grids"]))
            self.assertEqual(int(hf["image_num_crops"][0]), ours["image_num_crops"])
            pos = get_image_position_ids(hf["image_token_pooling"], hf["image_grids"], hf["image_num_crops"],
                                         [2, 2], 729)
            self.assertTrue(torch.equal(pos, ours["image_position_ids"]))


if __name__ == "__main__":
    unittest.main()
