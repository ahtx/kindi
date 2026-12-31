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
        for (h, w), crops in (((200, 150), 2), ((300, 420), 3), ((500, 500), 5), ((1080, 1920), 9), ((112, 112), 2)):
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
        for (h, w) in ((300, 420), (500, 500), (1080, 1920), (200, 150), (112, 112), (60, 90)):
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


class TestMolmo3Encoder(unittest.TestCase):

    def test_encoder_matches_transformers(self):
        try:
            from transformers.models.molmo3.configuration_molmo3 import Molmo3Config
            from transformers.models.molmo3.modeling_molmo3 import Molmo3VisionModel, Molmo3Adapter, \
                Molmo3PatchPositionEmbedding
            cfg = Molmo3Config.from_pretrained("allenai/Molmo3-4B")
        except Exception as e:                           # noqa: BLE001 - no transformers / no cached config
            self.skipTest("transformers Molmo3 not available: %s" % e)
        torch.manual_seed(0)
        vision = Molmo3VisionModel(cfg.vision_config).eval()
        adapter = Molmo3Adapter(cfg.adapter_config).eval()
        patchpos = Molmo3PatchPositionEmbedding(cfg).eval()
        sv = vision.state_dict()
        w = {"v.patch_embd.weight": sv["patch_embedding.weight"], "v.patch_embd.bias": sv["patch_embedding.bias"],
             "v.position_embd.weight": sv["positional_embedding"]}
        for i in range(25):
            a, b = "layers.%d." % i, "v.blk.%d." % i
            w[b + "ln1.weight"], w[b + "ln1.bias"] = sv[a + "layer_norm1.weight"], sv[a + "layer_norm1.bias"]
            w[b + "ln2.weight"], w[b + "ln2.bias"] = sv[a + "layer_norm2.weight"], sv[a + "layer_norm2.bias"]
            for nm in ("weight", "bias"):
                w[b + "attn_qkv." + nm] = torch.cat([sv[a + "self_attn." + x + "_proj." + nm] for x in "qkv"], 0)
                w[b + "attn_out." + nm] = sv[a + "self_attn.o_proj." + nm]
            w[b + "ffn_up.weight"], w[b + "ffn_up.bias"] = sv[a + "mlp.fc1.weight"], sv[a + "mlp.fc1.bias"]
            w[b + "ffn_down.weight"], w[b + "ffn_down.bias"] = sv[a + "mlp.fc2.weight"], sv[a + "mlp.fc2.bias"]
        w["mm.patchpos.proj.weight"], w["mm.patchpos.proj.bias"] = patchpos.proj.weight, patchpos.proj.bias
        for x in "qkv":
            w["mm.pool.%s.weight" % x] = getattr(adapter.image_pooling_2d, x + "_proj").weight
            w["mm.pool.%s.bias" % x] = getattr(adapter.image_pooling_2d, x + "_proj").bias
        w["mm.pool.pos_bias"] = adapter.positional_embeddings.bias
        w["mm.up.weight"] = adapter.image_projector.up_proj.weight
        w["mm.gate.weight"] = adapter.image_projector.gate_proj.weight
        w["mm.down.weight"] = adapter.image_projector.down_proj.weight
        enc = M.Molmo3Encoder(w)
        img = torch.randint(0, 256, (3, 300, 420), generator=torch.Generator().manual_seed(5), dtype=torch.uint8)
        p = M.preprocess(img)
        with torch.no_grad():
            vo = vision(p["pixel_values"], output_hidden_states=True)
            hs = vo.hidden_states
            pf = torch.cat([hs[l + 1 if l >= 0 else l] for l in cfg.adapter_config.vision_feature_layer], dim=-1)
            pf = pf + patchpos(pf, p["image_position_ids"].clamp(min=0))
            rows_hf = adapter(pf, p["image_token_pooling"]).last_hidden_state
        ours = enc.encode(img)
        self.assertEqual(tuple(ours.shape), tuple(rows_hf.shape))
        self.assertEqual(tuple(ours.shape), (518, 2560))
        self.assertLess(float((ours - rows_hf).abs().max()), 1e-4)


class TestMolmo3Mmproj(unittest.TestCase):
    MMPROJ = os.environ.get("KINDI_MOLMO3_MMPROJ",
                            r"C:\development\Code-Work\.models\molmo3\molmo3-4b-mmproj-f16.gguf")

    def test_real_mmproj_encodes(self):
        if not os.path.exists(self.MMPROJ):
            self.skipTest("Molmo3 mmproj file not present")
        w = M.load_mmproj(self.MMPROJ)
        self.assertEqual(tuple(w["v.patch_embd.weight"].shape), (1152, 588))
        self.assertEqual(tuple(w["v.blk.24.ffn_down.weight"].shape), (1152, 4304))
        self.assertEqual(tuple(w["mm.pool.pos_bias"].shape), (9, 2304))
        enc = M.Molmo3Encoder(w)
        img = torch.randint(0, 256, (3, 300, 420), generator=torch.Generator().manual_seed(5), dtype=torch.uint8)
        rows = enc.encode(img)
        self.assertEqual(tuple(rows.shape), (518, 2560))
        self.assertTrue(bool(torch.isfinite(rows).all()))

    def test_8b_shaped_adapter(self):
        # Molmo3-8B: the same tower (1152), an adapter with the 8B widths (FFN 12288 -> text hidden 4096). The encoder is
        # shape-driven, so the 8B mmproj needs no code change; no Molmo3-8B GGUF has been published to test the real one.
        if not os.path.exists(self.MMPROJ):
            self.skipTest("Molmo3 mmproj file not present")
        w = M.load_mmproj(self.MMPROJ)
        g = torch.Generator().manual_seed(3)
        for k, shape in (("mm.up.weight", (12288, 1152)), ("mm.gate.weight", (12288, 1152)),
                         ("mm.down.weight", (4096, 12288))):
            w[k] = torch.randn(*shape, generator=g) * 0.02
        enc = M.Molmo3Encoder(w)
        img = torch.randint(0, 256, (3, 224, 224), generator=g, dtype=torch.uint8)
        rows = enc.encode(img)
        self.assertEqual(rows.shape[1], 4096)
        self.assertTrue(bool(torch.isfinite(rows).all()))

    def test_detail_low_uses_fewer_crops(self):
        if not os.path.exists(self.MMPROJ):
            self.skipTest("Molmo3 mmproj file not present")
        import io

        from PIL import Image
        from kindi.vision.parts import ImageRef
        v = M.Molmo3Vision(self.MMPROJ, device="cpu", log=lambda m: None)
        b = io.BytesIO()
        Image.new("RGB", (800, 800), (90, 120, 150)).save(b, format="PNG")
        data = b.getvalue()
        auto, low = ImageRef(data, "auto"), ImageRef(data, "low")
        self.assertEqual(v.count(auto), 752)                   # (layout tokens: 196 low-res + 23 x 24 high-res + markers)
        self.assertEqual(v.count(low), 410)
        im_auto, im_low = v.encode(auto), v.encode(low)
        self.assertEqual(tuple(im_auto.rows.shape), (725, 2560))
        self.assertEqual(tuple(im_low.rows.shape), (392, 2560))
        self.assertEqual(len(v.cache), 2)                      # (the same pixels at two crop counts: two entries)

    def test_fp16_tower_matches_fp32(self):
        if not os.path.exists(self.MMPROJ):
            self.skipTest("Molmo3 mmproj file not present")
        if not torch.cuda.is_available():
            self.skipTest("no CUDA card")
        w = M.load_mmproj(self.MMPROJ)
        img = torch.randint(0, 256, (3, 150, 200), generator=torch.Generator().manual_seed(11), dtype=torch.uint8)
        p = M.preprocess(img)
        a = M.Molmo3Encoder(w, device="cpu", dtype=torch.float32).encode_preprocessed(
            p["pixel_values"], p["image_position_ids"], p["image_token_pooling"])
        b = M.Molmo3Encoder(w, device="cuda:0", dtype=torch.float16).encode_preprocessed(
            p["pixel_values"], p["image_position_ids"], p["image_token_pooling"]).cpu()
        self.assertEqual(tuple(a.shape), tuple(b.shape))
        cos = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
        self.assertGreater(cos, 0.999)
        self.assertLess(float((a - b).norm() / a.norm()), 0.02)

    def test_rejects_other_mmproj(self):
        other = os.environ.get("KINDI_QWEN35_MMPROJ", "")
        if not other or not os.path.exists(other):
            self.skipTest("no non-Molmo3 mmproj given")
        with self.assertRaises(ValueError):
            M.load_mmproj(other)


class TestMolmo3Layout(unittest.TestCase):

    def test_layout_tokens(self):
        toks = M.layout((14, 14), (14, 23))
        self.assertEqual(len(toks), 1 + 196 + 1 + 1 + (23 + 1) * 14 + 1)
        self.assertEqual(toks[0], M.LOW_RES_START)
        self.assertEqual(toks[-1], M.IMAGE_END)
        self.assertEqual(toks.count(M.IMAGE_LOW_RES), 196)
        self.assertEqual(toks.count(M.IMAGE_PATCH), 14 * 23)
        self.assertEqual(toks.count(M.IMAGE_COL), 14)

    def test_expand_prompt_positions(self):
        rows = torch.zeros(14 * 14 + 14 * 23, 2560)
        im = M.ImageEncoded(rows, (14, 14), (14, 23), "d")
        ids = [151644, 10, M.IMAGE_TOKEN, 20, M.IMAGE_TOKEN, 30]
        out, embeds = M.expand_prompt(ids, [im, im])
        self.assertEqual(len(embeds), 2)
        for pos, r in embeds:
            self.assertEqual(len(pos), rows.shape[0])
            self.assertTrue(all(out[p] == M.IMAGE_LOW_RES for p in pos[:196]))
            self.assertTrue(all(out[p] == M.IMAGE_PATCH for p in pos[196:]))
        self.assertEqual(out[-1], 30)
        with self.assertRaises(ValueError):
            M.expand_prompt([M.IMAGE_TOKEN], [im, im])

    def test_molmo3_vision_encodes_and_expands(self):
        path = TestMolmo3Mmproj.MMPROJ
        if not os.path.exists(path):
            self.skipTest("Molmo3 mmproj file not present")
        import numpy as np
        vis = M.Molmo3Vision(path, device="cpu", log=lambda m: None)
        img = np.random.RandomState(3).randint(0, 256, (240, 320, 3), dtype=np.uint8)
        e = vis.encode(img)
        self.assertEqual(e.low, (14, 14))
        self.assertEqual(e.high, (14, 14))
        self.assertEqual(tuple(e.rows.shape), (392, 2560))
        out, embeds = M.expand_prompt([1, M.IMAGE_TOKEN, 2], [e])
        self.assertEqual(len(out), 1 + len(M.layout((14, 14), (14, 14))) + 1)
        self.assertEqual(embeds[0][0][-1], max(i for i, t in enumerate(out) if t == M.IMAGE_PATCH))
        self.assertIs(vis.encode(img), e)                 # cached by pixel digest


if __name__ == "__main__":
    unittest.main()
