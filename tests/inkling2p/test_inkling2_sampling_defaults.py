"""Sampling defaults come from the GGUF header (general.sampling.*), requests override them, min_p
filters, and /health reports defaults and per-request effective values. CPU only, scripted engine."""
import os
import struct
import tempfile
import threading
import types
import unittest

import numpy as np

from kindi import server
from kindi.inkling2p.gen import Inkling2Backend, read_sampling_defaults, effective_sampling
from tests.inkling2p.test_inkling2_turn import TEXT, END, K, run
from tests.inkling2p.test_inkling2_xml_tool_calls import be


def _s(x):
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def write_gguf(path, kvs):
    """a tiny GGUF (no tensors): kvs = {key: ("f"|"I"|"i", value)}"""
    ty = {"f": 6, "I": 4, "i": 5}
    body = b"".join(_s(k) + struct.pack("<I", ty[t]) + struct.pack("<" + t, v) for k, (t, v) in kvs.items())
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)) + body)


FULL = {"general.sampling.temp": ("f", 1.0), "general.sampling.top_k": ("i", 50),
        "general.sampling.top_p": ("f", 1.0), "general.sampling.min_p": ("f", 0.0)}


class Defaults(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)

    def test_read_from_header(self):
        p = os.path.join(self.d.name, "a.gguf")
        write_gguf(p, dict(FULL, **{"general.sampling.temp": ("f", 0.5), "general.sampling.min_p": ("f", 0.25)}))
        self.assertEqual(read_sampling_defaults(p),
                         {"temperature": 0.5, "top_p": 1.0, "top_k": 50, "min_p": 0.25})

    def test_absent_keys_and_missing_file_are_neutral(self):
        p = os.path.join(self.d.name, "b.gguf")
        write_gguf(p, {"general.sampling.top_k": ("i", 7)})
        self.assertEqual(read_sampling_defaults(p), {"temperature": 1.0, "top_p": 1.0, "top_k": 7, "min_p": 0.0})
        self.assertEqual(read_sampling_defaults(os.path.join(self.d.name, "none")),
                         {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0})

    def test_backend_init_uses_qwen_defaults_and_only_reports_the_gguf_values(self):
        """the effective defaults are Qwen3's thinking-mode recommendation (0.6 / 0.95 / 20 / 0), not the
        GGUF header's (1 / 1 / 50 / 0); the header values are read for /health only"""
        p = os.path.join(self.d.name, "c.gguf")
        write_gguf(p, FULL)
        logs = []
        b = object.__new__(Inkling2Backend)
        b.man, b.log, b.cfg = {"model_path": p}, logs.append, {}
        b._init_sampling(b.cfg)           # the init's first lines only: reading the header must not need the GPU
        self.assertEqual(b.sampling_defaults, {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0})
        self.assertEqual(b._sampling_gguf, {"temperature": 1.0, "top_p": 1.0, "top_k": 50, "min_p": 0.0})
        self.assertEqual(len(logs), 1)
        self.assertIn("temperature 0.6", logs[0])
        self.assertIn("top_k 20", logs[0])
        self.assertIn("GGUF", logs[0])
        self.assertIn("top_k 50", logs[0])

    def test_config_keys_beat_the_builtin_defaults_only_when_set(self):
        from kindi import config as C
        self.assertEqual(effective_sampling({"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0}),
                         {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0})   # the generic config defaults: not set
        cfg = C.Config(temperature=0.3, top_p=0.8, top_k=40, min_p=0.05)
        cfg.explicit = {"temperature", "top_k", "min_p"}
        self.assertEqual(effective_sampling(cfg), {"temperature": 0.3, "top_p": 0.95, "top_k": 40, "min_p": 0.05})

    def test_config_load_records_what_the_user_set(self):
        from kindi import config as C
        old = {k: os.environ.pop(k, None) for k in ("KINDI_TOP_K", "KINDI_TEMPERATURE", "KINDI_CONFIG")}
        try:
            conf = os.path.join(self.d.name, "empty.conf")      # not the host's ~/.kindi/kindi.conf, which sets a temperature
            with open(conf, "w") as f:
                f.write("[kindi]\n")
            cfg = C.load(conf, {"pack": self.d.name, "model_name": "m"})
            self.assertFalse({"temperature", "top_p", "top_k", "min_p"} & set(cfg.explicit))
            os.environ["KINDI_TOP_K"] = "7"
            cfg = C.load(conf, {"pack": self.d.name, "model_name": "m", "temperature": 0.1})
            self.assertEqual(set(cfg.explicit) & {"temperature", "top_p", "top_k", "min_p"}, {"top_k", "temperature"})
            self.assertEqual(effective_sampling(cfg)["top_k"], 7)
            self.assertEqual(effective_sampling(cfg)["temperature"], 0.1)
        finally:
            os.environ.pop("KINDI_TOP_K", None)
            for k, v in old.items():
                if v is not None:
                    os.environ[k] = v

    def test_config_flag_names_the_file_that_is_read(self):
        """--config FILE reads FILE (not ~/.kindi/kindi.conf), and a missing FILE is an error, not a silent fallback"""
        from kindi import config as C
        conf = os.path.join(self.d.name, "mine.conf")
        with open(conf, "w") as f:
            f.write("[kindi]\ntop_k = 11\n")
        old = os.environ.pop("KINDI_TOP_K", None)
        try:
            cfg = C.load(conf, {"pack": self.d.name, "model_name": "m"})
            self.assertEqual((cfg["top_k"], cfg.source), (11, conf))
            with self.assertRaises(SystemExit):
                C.load(os.path.join(self.d.name, "absent.conf"), {"pack": self.d.name, "model_name": "m"})
        finally:
            if old is not None:
                os.environ["KINDI_TOP_K"] = old

    def test_request_overrides_and_effective_values_in_done(self):
        b = be([TEXT, 20, END])
        b._sampling = {"temperature": 0.9, "top_p": 0.8, "top_k": 50, "min_p": 0.1}
        ev = run(b, temperature=0.0, top_k=0, min_p=None)
        self.assertEqual(ev[-1][1]["sampling"], {"temperature": 0.0, "top_p": 0.8, "top_k": 0, "min_p": 0.1})
        b2 = be([TEXT, 20, END])
        b2._sampling = {"temperature": 0.9, "top_p": 0.8, "top_k": 50, "min_p": 0.1}
        body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 1}
        done = list(b2.generate(K, body))[-1][1]
        self.assertEqual(done["sampling"], b2._sampling)

    def test_health_has_defaults(self):
        from tests.inkling2p.test_inkling2_health import _Stub
        b = object.__new__(Inkling2Backend)
        b.man, b.eng, b._health_state = {"model_path": "m"}, _Stub(), {}
        b._sampling = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
        b._sampling_gguf = {"temperature": 1.0, "top_p": 1.0, "top_k": 50, "min_p": 0.0}
        b.cfg = {}
        h = b.health_extra()["inkling"]
        self.assertEqual(h["sampling_defaults"], b._sampling)
        self.assertEqual(h["sampling_gguf"], b._sampling_gguf)
        self.assertEqual(h["effort_default"], {"effort": "none", "effort_level": "0", "effort_source": "default"})
        b.cfg = {"reasoning_effort": "low"}
        self.assertEqual(b.health_extra()["inkling"]["effort_default"],
                         {"effort": "low", "effort_level": "0.2", "effort_source": "config.reasoning_effort"})


class MinP(unittest.TestCase):
    def setUp(self):
        self.b = types.SimpleNamespace(vocab=range(10))
        self.pick = lambda lg, t, tp, tk, rng, mp: Inkling2Backend._pick(self.b, lg, t, tp, tk, rng, mp)

    def test_min_p_keeps_only_tokens_above_fraction_of_max(self):
        # probs proportional to 1, .5, .2, .05 ... : min_p .3 keeps ids 0,1 only
        lg = np.log(np.array([1, .5, .2, .05, .01, .01, .01, .01, .01, .01], np.float32))
        rng = np.random.default_rng(3)
        seen = {self.pick(lg, 1.0, 1.0, 0, rng, 0.3) for _ in range(400)}
        self.assertEqual(seen, {0, 1})
        seen = {self.pick(lg, 1.0, 1.0, 0, rng, 0.0) for _ in range(2000)}
        self.assertGreater(len(seen), 4)

    def test_min_p_uses_temperature_scaled_probs_and_combines_with_top_k(self):
        lg = np.log(np.array([1, .5, .2, .05, .01, .01, .01, .01, .01, .01], np.float32))
        rng = np.random.default_rng(4)
        # temperature 0.5 squares the ratios: .5 -> .25 < .3, so only id 0 survives
        self.assertEqual({self.pick(lg, 0.5, 1.0, 0, rng, 0.3) for _ in range(200)}, {0})
        # top_k 1 wins over min_p 0 / any min_p
        self.assertEqual({self.pick(lg, 1.0, 1.0, 1, rng, 0.9) for _ in range(50)}, {0})


if __name__ == "__main__":
    unittest.main()
