"""Exact mode (kindi.inkling2p.exact): knob -> effective flags, precedence, cache fingerprint, /health field.
Public interfaces only (config.load, __main__.main, apply, fingerprint, health_extra, set_route_mode).
No GPU."""
import os
import tempfile
import unittest
from unittest import mock


from kindi import config as C
from kindi.inkling2p import convcache as cc
from kindi.inkling2p import exact as X
from kindi import server
from kindi.inkling2p.gen import Inkling2Backend

# written out here on purpose (not read from X.EXACT_SET): the table the engine must see in exact mode
EXPECTED = {
    "INK2_DP4A": "0", "INK2_DECODE_SHAREQ": "0", "INK2_KV": "f16", "INK2_ROUTE_MODE": "off", "INK2_ROUTE_EXP": "0",
    "INK2_REQ4_EXPERTS": "0", "INK2_REQ4_DENSE": "0", "INK2_REQ4_HEAD": "0", "INK2_PREFILL_ATTN_DP4A": "0",
    "INK2_PREFILL_ATTN_SPLIT": "0", "INK2_PREFILL_DENSE_GEMM": "0", "INK2_DECODE_SPLITKV": "0", "INK2_DECODE_SWA": "0",
    "INK2_BLOCK_UNSPLIT": "0", "INK2_PREFILL_ROWS": "512",
}
PRODUCTION = {"INK2_KV": "k8v4", "INK2_ROUTE_MODE": "p95", "INK2_DP4A": "1", "INK2_REQ4_EXPERTS": "1",
              "INK2_PREFILL_ATTN_DP4A": "1", "INK2_PREFILL_DENSE_GEMM": "1", "INK2_DECODE_SPLITKV": "1"}
KNOBS = ("KINDI_EXACT", "KINDI_FAST", "INK2_EXACT", "INK2_EXACT_KEEP", "KINDI_CONFIG")


class Table(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        p = mock.patch.dict(os.environ)
        p.start()
        self.addCleanup(p.stop)
        for k in KNOBS:
            os.environ.pop(k, None)
        old = dict(X.STATE)
        self.addCleanup(lambda: X.STATE.update(old))

    def conf(self, text=""):
        path = os.path.join(self.d.name, "k.conf")
        with open(path, "w") as f:
            f.write("[kindi]\n" + text)
        return path

    def load(self, text="", **ov):
        return C.load(self.conf(text), dict({"pack": self.d.name, "model_name": "m", "inkling_engine": "p4"}, **ov))

    def test_other_engines_ignore_every_exact_knob(self):
        """without --inkling-engine p4 nothing here is read: KINDI_FAST=0 keeps meaning what it means to other engines"""
        for var, val in (("INK2_EXACT", "1"), ("KINDI_FAST", "0")):
            with mock.patch.dict(os.environ, {var: val}):
                cfg = C.load(self.conf(), {"pack": self.d.name, "model_name": "m"})
                self.assertEqual((cfg["inkling_engine"], cfg["exact"]), ("upstream", 0), var)

    def test_every_knob_asks_for_exact_and_unset_does_not(self):
        self.assertEqual(self.load()["exact"], 0)
        self.assertEqual(self.load("exact = 1\n")["exact"], 1)             # the config key
        for var, val in (("INK2_EXACT", "1"), ("KINDI_FAST", "0"), ("KINDI_EXACT", "1")):
            with mock.patch.dict(os.environ, {var: val}):
                self.assertEqual(self.load()["exact"], 1, var)
        self.assertEqual(self.load(exact="1")["exact"], 1)                 # what --exact passes

    def test_precedence_file_then_env_then_flag(self):
        self.assertEqual(self.load("exact = 1\n")["exact"], 1)
        with mock.patch.dict(os.environ, {"KINDI_FAST": "1"}):
            self.assertEqual(self.load("exact = 1\n")["exact"], 0)         # env beats the file
        with mock.patch.dict(os.environ, {"INK2_EXACT": "0"}):
            self.assertEqual(self.load("exact = 1\n")["exact"], 0)
            self.assertEqual(self.load("exact = 1\n", exact="1")["exact"], 1)   # the flag beats the env
        with mock.patch.dict(os.environ, {"INK2_EXACT": "banana"}):
            with self.assertRaises(SystemExit):
                self.load()

    def test_exact_forces_the_whole_table_over_production_values(self):
        env = dict(PRODUCTION, INK2_CONV_DIR="/x")
        st = X.apply(True, env)
        for k, v in EXPECTED.items():
            self.assertEqual(env[k], v, k)
        self.assertEqual(env["INK2_CONV_DIR"], "/x")                       # unrelated settings stay
        self.assertTrue(st["exact"])
        self.assertEqual(set(st["forced"]), set(EXPECTED))
        self.assertEqual(st["forced"]["INK2_KV"], ["k8v4", "f16"])

    def test_unset_changes_nothing(self):
        env = dict(PRODUCTION)
        st = X.apply(False, env)
        self.assertEqual(env, PRODUCTION)
        self.assertEqual((st["exact"], st["forced"]), (False, {}))
        bare = {}
        X.apply(False, bare)
        self.assertEqual(bare, {})

    def test_a_kept_flag_means_not_exact(self):
        env = {"INK2_EXACT_KEEP": "INK2_KV", "INK2_KV": "k8v4"}
        st = X.apply(True, env)
        self.assertEqual((env["INK2_KV"], st["exact"], st["kept"]), ("k8v4", False, ["INK2_KV"]))
        self.assertEqual(env["INK2_DP4A"], "0")

    def test_the_command_line_flag_reaches_the_environment(self):
        from kindi import __main__ as M
        path = self.conf("pack = %s\n" % self.d.name)
        with mock.patch.dict(os.environ, PRODUCTION), mock.patch.object(M, "cmd_info", return_value=0):
            M.main(["--config", path, "--inkling-engine", "p4", "--exact", "info"])
            self.assertEqual({k: os.environ[k] for k in EXPECTED}, EXPECTED)
        with mock.patch.dict(os.environ, PRODUCTION), mock.patch.object(M, "cmd_info", return_value=0):
            M.main(["--config", path, "info"])
            self.assertEqual({k: os.environ[k] for k in PRODUCTION}, PRODUCTION)
        with mock.patch.dict(os.environ, PRODUCTION), mock.patch.object(M, "cmd_info", return_value=0):
            M.main(["--config", path, "--inkling-engine", "p4", "info"])        # p4 without --exact: defaults stay
            self.assertEqual({k: os.environ[k] for k in PRODUCTION}, PRODUCTION)
        with mock.patch.dict(os.environ, PRODUCTION), mock.patch.object(M, "cmd_info", return_value=0):
            M.main(["--config", path, "--exact", "info"])                      # upstream's engine: --exact is not applied
            self.assertEqual({k: os.environ[k] for k in PRODUCTION}, PRODUCTION)


class Gate(unittest.TestCase):
    """kindi verify's verdict: ours (default) and upstream's (exact mode) on the same results"""

    def setUp(self):
        old = dict(X.STATE)
        self.addCleanup(lambda: X.STATE.update(old))

    # (where, kindi, llama-server, llama-server's top-2 gap)
    PROBES = [("probe %d" % i, 5, 5, 0.5) for i in range(3)]

    def results(self, *diffs):
        para = [("position %d" % i, 7, 7, 0.4) for i in range(100)]
        for i, (gap) in enumerate(diffs):
            para[10 + i] = ("position %d" % (10 + i), 8, 7, gap)
        return self.PROBES + para

    def test_upstream_rule_is_zero_non_tie_at_0_08(self):
        from kindi.inkling2p import verify
        ok, lines = verify.inkling2_verdict(self.results(), 3, exact=True)
        self.assertTrue(ok)
        ok, _ = verify.inkling2_verdict(self.results(0.05, 0.079), 3, exact=True)      # two ties at 0.08
        self.assertTrue(ok)
        ok, lines = verify.inkling2_verdict(self.results(0.05, 0.08), 3, exact=True)   # a gap of exactly 0.08 is a difference
        self.assertFalse(ok)
        self.assertIn("1 non-tie", "\n".join(lines))
        self.assertIn("first divergence position 10", "\n".join(lines))

    def test_the_two_gates_differ_and_are_both_reported(self):
        from kindi.inkling2p import verify
        res = self.results(0.05)       # a 0.05-gap difference: a tie for upstream (0.08), a difference for ours (0.01)
        ok_exact, lines = verify.inkling2_verdict(res, 3, exact=True)
        ok_ours, _ = verify.inkling2_verdict(res, 3, exact=False)
        self.assertTrue(ok_exact and ok_ours)
        text = "\n".join(lines)
        self.assertIn("gate (ours", text)
        self.assertIn("gate (upstream", text)
        many = self.results(*([0.5] * 12))      # 12 of 100 non-tie: ours (90%) fails, so does upstream's
        self.assertEqual((verify.inkling2_verdict(many, 3, exact=False)[0], verify.inkling2_verdict(many, 3, exact=True)[0]),
                         (False, False))
        few = self.results(0.5)                 # 1 non-tie: ours passes (99%), upstream's fails
        self.assertEqual((verify.inkling2_verdict(few, 3, exact=False)[0], verify.inkling2_verdict(few, 3, exact=True)[0]),
                         (True, False))

    def test_a_probe_difference_fails_ours_and_counts_for_upstream(self):
        from kindi.inkling2p import verify
        res = self.results()
        res[1] = ("probe 1", 9, 5, 0.5)
        self.assertEqual((verify.inkling2_verdict(res, 3, exact=False)[0], verify.inkling2_verdict(res, 3, exact=True)[0]),
                         (False, False))
        st = verify.inkling2_stats(res, 3, 0.08)
        self.assertEqual((st["positions"], st["mismatches"], st["non_tie"], st["first_divergence"][0]), (103, 1, 1, "probe 1"))


class _PrefillBackend(object):
    """a model whose next token after n tokens is n % 5, read through the prompt path only"""

    class _Xp(object):
        asnumpy = staticmethod(lambda a: a)

    class _S(object):
        n_vocab_unpad = 5

    def __init__(self):
        self.calls, self.active_tokens, self.parked = [], [1], [1]
        self.eng = self
        self.xp, self.s = self._Xp(), self._S()

    def reset(self):
        pass

    slot_reset = reset

    def _prepare_prompt(self, ids):
        self.calls.append(len(ids))
        assert self.active_tokens == [] and self.parked == []        # a fresh state every time
        import numpy as np
        out = np.zeros(8)
        out[len(ids) % 5] = 1.0
        return (out, 0)


class PrefillPath(unittest.TestCase):
    def test_every_stride_th_position_is_prefilled_up_to_and_including_it(self):
        from kindi.inkling2p import verify
        ref = {"sequence": list(range(40)), "top1": [(i + 1) % 5 for i in range(39)], "gap": [0.5] * 39}
        b = _PrefillBackend()
        res = verify.inkling2_agreement_prefill(b, ref, stride=8)
        self.assertEqual(b.calls, [8, 16, 24, 32])
        self.assertEqual([r[0] for r in res], ["prefill position %d" % i for i in (7, 15, 23, 31)])
        self.assertTrue(all(r[1] == r[2] for r in res))
        ref["top1"][15] = 4                                     # the reference disagrees at one prefilled position
        st = verify.inkling2_stats(verify.inkling2_agreement_prefill(_PrefillBackend(), ref, stride=8), 0, 0.08)
        self.assertEqual((st["positions"], st["non_tie"], st["first_divergence"][0]), (4, 1, "prefill position 15"))


class Eng(object):
    kv_caps = [8, 8]
    kv_format = "f16"
    route_mode = "off"


class Fingerprint(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.model = os.path.join(self.d.name, "m.gguf")
        with open(self.model, "wb") as f:
            f.write(b"A" * 4096)
        old = dict(X.STATE)
        self.addCleanup(lambda: X.STATE.update(old))

    def test_exact_never_shares_a_cache_directory_with_another_mode(self):
        X.STATE.update(exact=False)
        a = cc.fingerprint(Eng(), self.model, 1024)
        X.STATE.update(exact=True)
        b = cc.fingerprint(Eng(), self.model, 1024)         # same engine, same env: only the mode differs
        self.assertNotEqual(a, b)
        X.STATE.update(exact=False)
        self.assertEqual(a, cc.fingerprint(Eng(), self.model, 1024))     # unset: the fingerprint of before exact existed

    def test_exact_environment_differs_from_production_environment(self):
        with mock.patch.dict(os.environ, PRODUCTION):
            prod = cc.fingerprint(Eng(), self.model, 1024)
            X.apply(True)
            self.assertNotEqual(prod, cc.fingerprint(Eng(), self.model, 1024))


class _Ey(object):
    route_mode, route_cfg = "off", None

    def route_config(self, **kw):
        raise AssertionError("exact mode must not reconfigure the routing")


def backend():
    b = object.__new__(Inkling2Backend)
    b.eng, b.batch_slots, b.log = _Ey(), 1, lambda *a: None
    b.store_route_mode, b.foreign_from = "off", None
    return b


class Server(unittest.TestCase):
    def setUp(self):
        p = mock.patch.dict(os.environ)
        p.start()
        self.addCleanup(p.stop)
        old = dict(X.STATE)
        self.addCleanup(lambda: X.STATE.update(old))
        X.apply(True)

    def test_health_reports_exact(self):
        from tests.inkling2p.test_inkling2_health import _Stub
        b = backend()
        b.eng, b.man, b._health_state = _Stub(), {"model_path": "/m/x.gguf"}, {}
        b._effort_report = lambda req, cfg: {}
        h = b.health_extra()
        self.assertIs(h["exact"], True)
        self.assertEqual(h["inkling"]["exact_kept"], [])
        X.apply(False)
        self.assertIs(b.health_extra()["exact"], False)
        X.apply(True)
        os.environ["INK2_KV"] = "k8v4"                      # the environment drifted from the exact set: not exact
        self.assertIs(b.health_extra()["exact"], False)

    def test_route_trim_cannot_be_switched_on_live(self):
        b = backend()
        self.assertEqual(b.route_status(), {"mode": "off", "exact": True, "live_capable": False})
        for mode in ("p95", "loops886"):
            with self.assertRaisesRegex(RuntimeError, "exact mode"):
                b.set_route_mode(mode)


if __name__ == "__main__":
    unittest.main()
