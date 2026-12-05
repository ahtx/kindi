"""Phase 3 (model loading) tests: inkling2 pack building and CPU-side loading.

Run from the kindi repo root:  python3 -m unittest discover -s tests -v

The gap list these tests pin down (see kindi/kindi/inkling2_cli.py docstring for
file:line evidence):

  - kindi_pack.json fields 0.7.0 consumes: backend/source_sha256 (server.py:82-84),
    model_path/eos_token_id (server.py:105-108 -> inkling2_gen.py:62,60),
    model/source_file/model_id (config.py:114-124, verify.py:28),
    files integrity record (packcheck.py:32-37; convert.py:201-202 precedent,
    checked at engine.py:482 / verify.py:88), context_length/tensor_types parity
    with nanbeige_cli.py:31-35.
  - Spec build from GGUF metadata only (no GPU): loop geometry, experts, vocab.

kindi.gguf is read-only (no writer API), so the fixture below packs a minimal
GGUF v3 byte stream by hand; the real file is used read-only when present.
GPU-dependent assertions run only with INK2_GPU_TESTS=1.
"""
import json
import os
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from kindi.gguf import GGUF
from kindi.inkling2p.loader import Spec

REAL_GGUF = os.environ.get("INK2_TEST_Q4XL", "")

# GGUF v3 value type ids (gguf.py _SCALAR / STRING / ARRAY)
T_U32, T_F32, T_STR, T_ARR = 4, 6, 8, 9


def _pstr(s):
    b = s.encode() if isinstance(s, str) else s
    return struct.pack("<Q", len(b)) + b


def write_gguf(path, kv, tensors=()):
    """Minimal GGUF v3 writer: header + kv + tensor infos (+ padding to alignment)."""
    def vval(ty, v):
        if ty == T_STR:
            return _pstr(v)
        if ty == T_ARR:
            et, items = v
            out = struct.pack("<I", et) + struct.pack("<Q", len(items))
            for it in items:
                out += _pstr(it) if et == T_STR else struct.pack("<I", it)
            return out
        return struct.pack("<I" if ty == T_U32 else "<f", v)

    body = struct.pack("<QQ", len(tensors), len(kv))
    for k, (ty, v) in kv.items():
        body += _pstr(k) + struct.pack("<I", ty) + vval(ty, v)
    for name, ne, ty, off in tensors:
        body += _pstr(name) + struct.pack("<I", len(ne))
        body += b"".join(struct.pack("<Q", d) for d in ne)
        body += struct.pack("<IQ", ty, off)
    align = int(kv.get("general.alignment", (T_U32, 32))[1])
    pad = -len(body) % align
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<I", 3) + body + b"\0" * pad)


def tiny_inkling_kv():
    """Every key Spec and inkling2_cli.convert read, with toy dimensions."""
    a = "inkling2"
    kv = {"general.architecture": (T_STR, a), "general.name": (T_STR, "Inkling-2-Mini-Toy"),
          a + ".block_count": (T_U32, 8), a + ".num_loops": (T_U32, 2),
          a + ".loop.core_start": (T_U32, 1), a + ".loop.core_end": (T_U32, 3),
          a + ".loop.gate_rank": (T_U32, 8),
          a + ".embedding_length": (T_U32, 16), a + ".feed_forward_length": (T_U32, 8),
          a + ".attention.head_count": (T_ARR, (T_U32, [1] * 8)),
          a + ".attention.head_count_kv": (T_ARR, (T_U32, [1] * 8)),
          a + ".attention.key_length": (T_U32, 4), a + ".attention.value_length": (T_U32, 4),
          a + ".expert_count": (T_U32, 4), a + ".expert_used_count": (T_U32, 2),
          a + ".expert_feed_forward_length": (T_U32, 8),
          a + ".vocab_size": (T_U32, 9), a + ".vocab_size_unpadded": (T_U32, 9),
          a + ".attention.sliding_window": (T_U32, 64),
          a + ".attention.sliding_window_pattern": (T_ARR, (T_U32, [0] * 8)),
          a + ".shortconv.l_cache": (T_U32, 4),
          a + ".attention.relative_length": (T_U32, 2), a + ".attention.relative_extent": (T_U32, 8),
          a + ".attention.qk_clip": (T_F32, 22.0), a + ".attention.relative_clip": (T_F32, 8.0),
          a + ".attention.log_scale_floor": (T_U32, 512), a + ".attention.log_scale_alpha": (T_F32, 0.1),
          a + ".activation.situ_beta": (T_F32, 4.0), a + ".activation.situ_linear_beta": (T_F32, 25.0),
          a + ".attn_res.block_size": (T_U32, 6),
          a + ".context_length": (T_U32, 4096),
          "tokenizer.ggml.tokens": (T_ARR, (T_STR, ["<pad>", "a", "b", "c", "d", "e", "f", "g", "<eos>"])),
          "tokenizer.ggml.merges": (T_ARR, (T_STR, ["a b"])),
          "tokenizer.ggml.eos_token_id": (T_U32, 8)}
    return kv


class SyntheticGGUF(unittest.TestCase):
    """the hand-built fixture is a valid GGUF for the reader, the recognizer and the Spec"""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "toy.gguf")
        write_gguf(self.path, tiny_inkling_kv(),
                   tensors=[("blk.0.attn_q.weight", [4, 16], 8, 0)])

    def tearDown(self):
        self.dir.cleanup()

    def test_fixture_reads_back(self):
        g = GGUF(self.path)
        self.assertEqual(g.kv["general.architecture"], "inkling2")
        self.assertEqual(len(g.tensors), 1)

    def test_is_inkling2(self):
        from kindi.inkling2p import cli as inkling2_cli
        self.assertTrue(inkling2_cli.is_inkling2(GGUF(self.path)))
        other = os.path.join(self.dir.name, "other.gguf")
        kv = tiny_inkling_kv()
        kv["general.architecture"] = (T_STR, "llama")
        write_gguf(other, kv)
        self.assertFalse(inkling2_cli.is_inkling2(GGUF(other)))

    def test_spec_from_fixture(self):
        s = Spec(GGUF(self.path))
        # block_count 8, core [1,3) (2 blocks), loops 2 -> stored 6
        self.assertEqual((s.n_logical, s.loop.n_stored, s.n_loops), (8, 6, 2))
        self.assertEqual(s.loop.logical_to_stored(3), 1)      # second core pass starts
        self.assertEqual(s.loop.logical_to_stored(4), 2)      # wraps to core block 2
        self.assertEqual(s.loop.logical_to_stored(5), 3)      # suffix after 2 core passes
        self.assertEqual((s.n_exp, s.n_exp_used, s.n_vocab), (4, 2, 9))


class ConvertManifest(unittest.TestCase):
    """kindi convert on the fixture yields a pack with every field 0.7.0 consumes"""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.gguf = os.path.join(self.dir.name, "toy.gguf")
        write_gguf(self.gguf, tiny_inkling_kv(),
                   tensors=[("blk.0.attn_q.weight", [4, 16], 8, 0),
                            ("blk.1.ffn_down.weight", [4, 16], 8, 0)])
        self.out = os.path.join(self.dir.name, "pack")
        from kindi.convert import convert
        self.man = convert(self.gguf, self.out, log=lambda *a: None, inkling_engine="p4")

    def tearDown(self):
        self.dir.cleanup()

    def test_dispatch_and_core_fields(self):
        m = self.man
        self.assertEqual(m["backend"], "kindi_inkling2p")
        self.assertEqual(m["model_path"], os.path.abspath(self.gguf))  # inkling2_gen.py:62
        self.assertEqual(m["source_file"], "toy.gguf")              # config.py:121
        self.assertEqual(m["model"], "Inkling-2-Mini-Toy")          # config.py:121
        self.assertTrue(m["model_id"])                              # verify.py:28
        self.assertIn("kindi_version", m)
        self.assertEqual(m["pack_format"], 1)
        self.assertTrue(len(m["source_sha256"]) == 64)              # server.py:83 pack_id
        self.assertEqual(m["eos_token_id"], 8)                      # inkling2_gen.py:60
        self.assertEqual(m["context_length"], 4096)                 # nanbeige/lightning parity
        self.assertIn("8", m["tensor_types"])                       # both fixture tensors are Q8_0
        self.assertEqual(m["tensor_types"]["8"], 2)

    def test_tokenizer_pieces(self):
        with open(os.path.join(self.out, "vocab.json")) as f:
            self.assertEqual(json.load(f), ["<pad>", "a", "b", "c", "d", "e", "f", "g", "<eos>"])
        with open(os.path.join(self.out, "merges.txt")) as f:
            self.assertEqual(f.read(), "a b")

    def test_files_integrity_record(self):
        """B16: size/fast/sha256 of each pack file, and packcheck.check agrees (engine.py:482)"""
        from kindi import packcheck
        self.assertEqual(set(self.man["files"]), {"vocab.json", "merges.txt"})
        for rec in self.man["files"].values():
            self.assertEqual(set(rec), {"size", "fast", "sha256"})
        self.assertEqual(packcheck.check(self.out, "full", self.man), 2)

    def test_manifest_field_presence_contract(self):
        """the full hand-built contract every consumer field, through the same dicts"""
        for field in ("backend", "source_sha256", "model_path", "eos_token_id", "model",
                      "source_file", "model_id", "files", "context_length", "tensor_types",
                      "kindi_version", "pack_format", "vocab_size"):
            self.assertIn(field, self.man)


class RealGGUFSpec(unittest.TestCase):
    """Spec build from the real Inkling-2-Mini metadata (read-only, CPU)"""

    @unittest.skipUnless(os.path.exists(REAL_GGUF), "the real GGUF is not mounted")
    def test_spec_dimensions(self):
        s = Spec(GGUF(REAL_GGUF))
        self.assertEqual(s.n_logical, 48)
        self.assertEqual(s.loop.n_stored, 24)
        self.assertEqual((s.loop.core_start, s.loop.core_end, s.n_loops), (6, 18, 3))
        self.assertEqual(s.n_exp, 128)
        self.assertEqual(s.n_exp_used, 8)
        self.assertEqual(s.n_vocab, 201024)

    @unittest.skipUnless(os.path.exists(REAL_GGUF), "the real GGUF is not mounted")
    def test_real_gguf_recognized(self):
        from kindi.inkling2p import cli as inkling2_cli
        self.assertTrue(inkling2_cli.is_inkling2(GGUF(REAL_GGUF)))


class GPUBackend(unittest.TestCase):
    """Inkling2Backend construction (needs the GPU engine); CPU runs skip these"""

    @unittest.skipUnless(os.environ.get("INK2_GPU_TESTS"), "set INK2_GPU_TESTS=1 on the P4 host")
    def test_backend_constructs(self):
        from kindi.inkling2p.gen import Inkling2Backend
        pack = os.environ.get("INK2_TEST_PACK", os.environ.get("INK2_PACK", os.path.expanduser("~/.kindi/pack")))
        man = json.load(open(os.path.join(pack, "kindi_pack.json")))
        cfg = {"pack": pack, "ctx": 512}
        b = Inkling2Backend(man, cfg, log=lambda *a: None)
        self.assertEqual(b.eos, man["eos_token_id"])


if __name__ == "__main__":
    unittest.main()
