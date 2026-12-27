"""kindi verify for kindi_dense packs (scn-5): routing, PASS / TIE / FAIL against a reference file, on a tiny olmo2 GGUF.

Run: python -m unittest tests.test_ai2_verify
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

from kindi import dense_cli, dense_ref, verify  # noqa: E402
from test_ai2_olmo2_ref import make_olmo2  # noqa: E402


class TestDenseVerify(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls._env = mock.patch.dict(os.environ, {"KINDI_DENSE_DEVICE": "cpu"})   # the tiny model is CPU-only (head dim 4)
        cls._env.start()
        cls.tmp = tempfile.mkdtemp(prefix="kindi-verify-")
        cls.path, cls.W, cls.c = make_olmo2(cls.tmp)
        cls.ids = [3, 9, 1]
        cls.expected = dense_ref.DenseRef(cls.path, device="cpu").generate(cls.ids, 4)
        cls.sha = "cd" * 32
        cls.man = {"backend": "kindi_dense", "arch": "olmo2", "model_path": cls.path,
                   "source_sha256": cls.sha, "source_file": os.path.basename(cls.path), "model_id": "tiny-olmo3"}

    @classmethod
    def tearDownClass(cls):
        cls._env.stop()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _ref(self, name, prompts):
        p = os.path.join(self.tmp, name)
        with open(p, "w", encoding="utf-8") as f:
            json.dump({"source": "test (llama.cpp)", "source_sha256": self.sha, "prompts": prompts}, f)
        return p

    def test_pass_exit_0(self):
        rp = self._ref("ref-pass.json", [{"prompt": "p", "ids": self.ids, "expected": self.expected,
                                          "gap": [5.0] * 4}])
        logs = []
        with mock.patch("kindi.verify.find_reference", return_value=(rp, "test reference")):
            rc = dense_cli.verify({"pack": self.tmp, "ctx": 256}, self.man, log=logs.append)
        self.assertEqual(rc, 0, "\n".join(logs))
        self.assertTrue(any("ALL PASS" in m for m in logs))
        self.assertIn("dense CPU reference", "\n".join(logs))     # no CUDA card in the unit test

    def test_near_tie_is_accepted(self):
        wrong = list(self.expected)
        wrong[2] = (wrong[2] + 1) % self.c["V"]
        rp = self._ref("ref-tie.json", [{"prompt": "p", "ids": self.ids, "expected": wrong,
                                         "gap": [5.0, 5.0, 0.0005, 5.0]}])
        logs = []
        with mock.patch("kindi.verify.find_reference", return_value=(rp, "test reference")):
            rc = dense_cli.verify({"pack": self.tmp, "ctx": 256}, self.man, log=logs.append)
        self.assertEqual(rc, 0, "\n".join(logs))
        self.assertTrue(any("TIE" in m for m in logs))

    def test_hard_mismatch_fails(self):
        wrong = list(self.expected)
        wrong[1] = (wrong[1] + 1) % self.c["V"]
        rp = self._ref("ref-fail.json", [{"prompt": "p", "ids": self.ids, "expected": wrong,
                                          "gap": [5.0] * 4}])
        logs = []
        with mock.patch("kindi.verify.find_reference", return_value=(rp, "test reference")):
            rc = dense_cli.verify({"pack": self.tmp, "ctx": 256}, self.man, log=logs.append)
        self.assertEqual(rc, 1, "\n".join(logs))
        self.assertTrue(any(m.startswith("prompt 1") and "FAIL" in m for m in logs))

    def test_other_source_checkpoint_refused(self):
        rp = self._ref("ref-sha.json", [{"prompt": "p", "ids": self.ids, "expected": self.expected}])
        with open(rp) as f:
            d = json.load(f)
        d["source_sha256"] = "ee" * 32
        with open(rp, "w") as f:
            json.dump(d, f)
        logs = []
        with mock.patch("kindi.verify.find_reference", return_value=(rp, "test reference")):
            rc = dense_cli.verify({"pack": self.tmp, "ctx": 256}, self.man, log=logs.append)
        self.assertEqual(rc, 2)

    def test_no_reference_exit_2(self):
        logs = []
        with mock.patch("kindi.verify.find_reference", return_value=(None, "no llama.cpp reference for X")):
            rc = dense_cli.verify({"pack": self.tmp, "ctx": 256}, self.man, log=logs.append)
        self.assertEqual(rc, 2)
        self.assertIn("no llama.cpp reference", logs[-1])

    def test_run_routes_dense_backend(self):
        pack = tempfile.mkdtemp(prefix="kindi-pack-")
        try:
            with open(os.path.join(pack, "kindi_pack.json"), "w") as f:
                json.dump(self.man, f)
            with mock.patch("kindi.dense_cli.verify", return_value=7) as m:
                rc = verify.run({"pack": pack, "ctx": 256}, log=lambda s: None)
            self.assertEqual(rc, 7)
            m.assert_called_once()
        finally:
            shutil.rmtree(pack, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
