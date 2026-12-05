"""Public fingerprint(): depends on what decides cached numerics, not on engine source text. CPU only."""
import importlib
import os
import sys
import tempfile
import unittest
from unittest import mock

from kindi.inkling2p import convcache as cc


def make_engine(tmp, src_comment="", kv="k8v4", cls_extra=""):
    """fake engine class living in its own module file, so its 'source' can change independently"""
    name = "fake_eng_mod"
    path = os.path.join(tmp, name + ".py")
    with open(path, "w") as f:
        f.write("VERIFY_ROWS = 4\n%s\nclass E:\n    kv_caps=[8,8]\n    kv_format=%r\n%s\n" % (src_comment, kv, cls_extra))
    sys.path.insert(0, tmp)
    sys.modules.pop(name, None)
    try:
        return importlib.import_module(name).E()
    finally:
        sys.path.remove(tmp)


class T(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.model = os.path.join(self.tmp, "m.gguf")
        with open(self.model, "wb") as f:
            f.write(b"A" * 4096)

    def fp(self, eng=None, model=None, B=1024, **kw):
        return cc.fingerprint(eng or make_engine(self.tmp), model or self.model, B, **kw)

    def test_source_change_keeps_fingerprint(self):
        a = self.fp(make_engine(self.tmp))
        b = self.fp(make_engine(self.tmp, "# an unrelated edit\nX = 1"))
        self.assertEqual(a, b)

    def test_kv_mode_changes_it(self):
        self.assertNotEqual(self.fp(make_engine(self.tmp, kv="k8v4")), self.fp(make_engine(self.tmp, kv="f16")))

    def test_numerics_version_changes_it(self):
        a = self.fp()
        old = cc.CONV_CACHE_NUMERICS_VERSION
        cc.CONV_CACHE_NUMERICS_VERSION = old + 1
        try:
            self.assertNotEqual(a, self.fp())
        finally:
            cc.CONV_CACHE_NUMERICS_VERSION = old

    def test_pack_model_changes_it(self):
        other = os.path.join(self.tmp, "n.gguf")
        with open(other, "wb") as f:
            f.write(b"B" * 4096)
        self.assertNotEqual(self.fp(), self.fp(model=other))

    def test_block_size_and_numerics_env_change_it(self):
        self.assertNotEqual(self.fp(B=1024), self.fp(B=2048))
        # hermetic: other test modules set INK2_DP4A at import, so the baseline is pinned here, not assumed unset
        with mock.patch.dict(os.environ):
            os.environ.pop("INK2_DP4A", None)
            a = self.fp()
            os.environ["INK2_DP4A"] = "0"
            self.assertNotEqual(a, self.fp())

    def test_dense_gemm_flag_and_min_change_it(self):
        """the effective INK2_PREFILL_DENSE_GEMM / INK2_DENSE_GEMM_MIN of the engine module decide cached prefill numerics"""
        def eng(on, mn=None):
            e = make_engine(self.tmp, "PREFILL_DENSE_GEMM = %r\nPREFILL_DENSE_GEMM_MIN = %r" % (on, mn if mn is not None else 2))
            return e
        off, on128, on4096 = self.fp(eng(False)), self.fp(eng(True)), self.fp(eng(True, 4096))
        self.assertNotEqual(off, on128)
        self.assertNotEqual(on128, on4096)
        self.assertEqual(off, self.fp(eng(False, 4096)))          # min is irrelevant while the path is off
        self.assertEqual(off, self.fp(make_engine(self.tmp)))    # a module without the flag fingerprints as off

    def test_prefill_attn_dp4a_and_split_change_it(self):
        """the int8-dp4a / split-K prefill window attention decides prefill-written K/V numerics; off fingerprints as before the flag existed"""
        def eng(dp, sp=False, tiles=256):
            # (distinct text per call: same-size sources written within one second would reuse a stale .pyc)
            return make_engine(self.tmp, "PREFILL_ATTN_DP4A = %r\nPREFILL_ATTN_SPLIT = %r\nPREFILL_ATTN_TILES = %r  # %r" % (dp, sp, tiles, "#" * (len(str(dp)) * 7 + len(str(sp)) * 3 + tiles % 97)))
        off, dp, sp, dp64 = self.fp(eng(False)), self.fp(eng(True)), self.fp(eng(False, True)), self.fp(eng(True, tiles=64))
        self.assertEqual(len({off, dp, sp, dp64}), 4)
        self.assertEqual(off, self.fp(make_engine(self.tmp)))

    def test_decode_splitkv_flag_changes_it(self):
        """the engine's effective split-KV decode flag decides decode-written KV numerics; off fingerprints as before the flag existed"""
        on = self.fp(make_engine(self.tmp, cls_extra="    decode_splitkv = True"))
        off = self.fp(make_engine(self.tmp, cls_extra="    decode_splitkv = False"))
        self.assertNotEqual(on, off)
        self.assertEqual(off, self.fp(make_engine(self.tmp)))      # an engine without the flag fingerprints as off

    def test_route_mode_changes_it(self):
        """a decode-only routing trim changes decode-written KV; off fingerprints as before the mode existed"""
        def eng(mode):
            e = make_engine(self.tmp)
            if mode is not None:
                e.route_mode = mode
            return e
        base, off, p95, l886 = (self.fp(eng(m)) for m in (None, "off", "p95", "loops886"))
        self.assertEqual(base, off)
        self.assertEqual(len({off, p95, l886}), 3)


class DefaultFlag(unittest.TestCase):
    def test_prefill_attn_dp4a_default_on_with_off_switch(self):
        import subprocess, sys
        def val(env):
            e = {k: v for k, v in os.environ.items() if not k.startswith("INK2_")}
            e.update(env)
            r = subprocess.run([sys.executable, "-c", "import kindi.inkling2p.engine as E;print(int(E.PREFILL_ATTN_DP4A))"], env=e, capture_output=True, text=True,
                               cwd=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
            return r.stdout.split()[0]
        self.assertEqual(val({}), "1")
        self.assertEqual(val({"INK2_PREFILL_ATTN_DP4A": "0"}), "0")

    def test_route_mode_default_off_and_modes(self):
        """the decode-only routing trim stays off by default (gate: see ROADMAP-perf.md #3); modes are the two measured candidates"""
        from kindi.inkling2p import engine as EM
        self.assertEqual(EM.ROUTE_MODE_DEFAULT, "off")
        self.assertEqual(EM.ROUTE_MODES["off"], {})
        self.assertEqual(sorted(EM.ROUTE_MODES), ["loops886", "off", "p95"])
        self.assertEqual(EM.ROUTE_MODES["p95"], {"p": 0.95})
        self.assertEqual(EM.ROUTE_MODES["loops886"], {"loops": [8, 8, 6]})

    def test_split_kv_decode_default_on_and_zero_turns_it_off(self):
        from kindi.inkling2p import splitkv as S
        self.assertTrue(S.default_enabled({}))
        self.assertTrue(S.default_enabled({"INK2_DECODE_SPLITKV": "1"}))
        self.assertFalse(S.default_enabled({"INK2_DECODE_SPLITKV": "0"}))
        old = os.environ.pop("INK2_DECODE_SPLITKV", None)
        try:
            self.assertTrue(S.default_enabled())                    # the real process environment, unset
        finally:
            if old is not None:
                os.environ["INK2_DECODE_SPLITKV"] = old


if __name__ == "__main__":
    unittest.main()
