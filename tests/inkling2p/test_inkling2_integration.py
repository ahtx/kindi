"""Phase 1/2 red-green integration tests: Inkling-2-Mini as a kindi backend.

Run from the kindi repo root:  python3 -m unittest discover -s tests -v

Anti-cheating note (per OKF "Acceptance criteria per phase"): dispatch and
catalog tests are BEHAVIORAL — they drive public interfaces (Kindi.__init__
dispatch over a real temp pack, catalog helpers) and are proven red by
mutation in the phase-1 commit (backend branch reverted -> dispatch test
fails; MODELS entry dropped -> catalog test fails). Log-line asserts appear
only where the line itself is the deliverable (cmd_info UX text).
"""

import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)


def _stub_backend_module():
    """a kindi.inkling2p.gen stand-in recording its construction"""
    rec = {}

    class StubBackend:
        def __init__(self, man, cfg, log=print):
            rec["man"], rec["cfg"] = man, cfg
            self.eng = rec["eng"] = object()
            self.tok = rec["tok"] = object()

    mod = types.ModuleType("kindi.inkling2p.gen")
    mod.Inkling2Backend = StubBackend
    mod.rec = rec
    return mod


class BackendDispatch(unittest.TestCase):
    """Kindi.__init__ dispatches a p4-engine pack to the backend class
    and wires eng/tok — behavioral over a real temp pack + stub module."""

    def test_dispatch_constructs_backend_and_wires(self):
        import kindi.server as srv

        stub = _stub_backend_module()
        with tempfile.TemporaryDirectory() as td:
            pack = os.path.join(td, "pack")
            os.makedirs(pack)
            man = {"backend": "kindi_inkling2p", "model": "Inkling-2-Mini",
                   "model_path": "/nonexistent.gguf", "eos_token_id": 200006,
                   "context_length": 128}
            with open(os.path.join(pack, "kindi_pack.json"), "w") as f:
                json.dump(man, f)
            cfg = {"pack": pack, "ctx": 128, "state_dir": td, "slots": 1,
                   "config": os.path.join(td, "kindi.conf")}
            with mock.patch.dict(sys.modules, {"kindi.inkling2p.gen": stub}):
                k = srv.Kindi(cfg, log=lambda *a, **kw: None)
        self.assertEqual(stub.rec["man"]["backend"], "kindi_inkling2p",
                         "backend must receive the manifest")
        self.assertEqual(k.variant, "inkling2p")
        self.assertIs(k.eng, stub.rec["eng"], "Kindi.eng must be the backend's engine")
        self.assertIs(k.tok, stub.rec["tok"], "Kindi.tok must be the backend's tokenizer")

    def test_backend_module_importable(self):
        from kindi.inkling2p.gen import Inkling2Backend
        self.assertTrue(isinstance(Inkling2Backend, type))

    def test_cli_module_importable(self):
        from kindi.inkling2p import cli as inkling2_cli
        for fn in ("is_inkling2", "convert"):
            self.assertTrue(hasattr(inkling2_cli, fn), fn)


class SelectorWiring(unittest.TestCase):
    """--inkling-engine: upstream stays the default; p4 picks kindi/inkling2p for packs of either backend name"""

    def _kindi(self, backend, engine):
        import kindi.server as srv
        stub = _stub_backend_module()
        up = types.ModuleType("kindi.inkling2_gen")
        up.InklingBackend = type("UpstreamStub", (), {"__init__": lambda s, man, cfg, log=print: setattr(s, "eng", object()) or setattr(s, "tok", object())})
        with tempfile.TemporaryDirectory() as td:
            pack = os.path.join(td, "pack")
            os.makedirs(pack)
            with open(os.path.join(pack, "kindi_pack.json"), "w") as f:
                json.dump({"backend": backend, "model": "Inkling-2-Mini", "model_path": "/nonexistent.gguf"}, f)
            cfg = {"pack": pack, "ctx": 128, "state_dir": td, "slots": 1, "inkling_engine": engine}
            with mock.patch.dict(sys.modules, {"kindi.inkling2p.gen": stub, "kindi.inkling2_gen": up}):
                return srv.Kindi(cfg, log=lambda *a, **kw: None), stub

    def test_default_is_upstreams_engine(self):
        k, stub = self._kindi("kindi_inkling2", "upstream")
        self.assertEqual(k.variant, "inkling2")
        self.assertNotIn("man", stub.rec)

    def test_p4_selects_the_alternative_for_either_pack_backend(self):
        for backend in ("kindi_inkling2", "kindi_inkling2p"):
            k, stub = self._kindi(backend, "p4")
            self.assertEqual(k.variant, "inkling2p", backend)
            self.assertIs(k.eng, stub.rec["eng"])

    def test_p4_pack_runs_on_p4_even_without_the_flag(self):
        k, stub = self._kindi("kindi_inkling2p", "upstream")
        self.assertEqual(k.variant, "inkling2p")

    def test_info_describes_the_engine(self):
        with tempfile.TemporaryDirectory() as td:
            pack = os.path.join(td, "pack")
            os.makedirs(pack)
            with open(os.path.join(pack, "kindi_pack.json"), "w") as f:
                json.dump({"backend": "kindi_inkling2p", "model": "Inkling-2-Mini", "source_file": "inkling.gguf"}, f)
            run = subprocess.run([sys.executable, "-m", "kindi", "--pack", pack, "info"],
                                 cwd=REPO, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("Inkling-2-Mini p4 engine", run.stdout)

    def test_bad_engine_name_is_refused(self):
        from kindi import config as C
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(SystemExit):
                C.load(None, {"pack": td, "model_name": "m", "inkling_engine": "banana"})


if __name__ == "__main__":
    unittest.main()
