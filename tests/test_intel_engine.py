"""The Arc engine's server/cache contract, on a fake OpenCL device.

The real ArcStep needs an OpenCL loader and a card; these tests use its shape and
state flow (host dicts, device-resident M/conv under the default gates path,
layer-keyed K/V) so the adapter, the cache hooks and the saved-opening round trip
are exercised on every host.
"""
import json
import os

import numpy as np
import pytest

from kindi import cache, intel_engine
from kindi.intel_gate import SERVER_27B_SOURCE_SHA256


class _FakeDev(object):
    def __init__(self):
        self.bufs = {}
        self.enqueues = 0
        self.fail_write = False

    def read(self, buf, elements, key):
        self.enqueues += 1
        return np.array(self.bufs[buf], dtype=np.float32, copy=True)

    def write(self, buf, data, key):
        self.enqueues += 1
        if self.fail_write:
            raise RuntimeError("device write failed")
        self.bufs[buf] = np.array(data, dtype=np.float32, copy=True)

    def finish(self):
        pass


class _FakeStep(object):
    """ArcStep's public shape, with the device M/conv state authoritative."""

    def __init__(self, ctx=8, vocab=4):
        self.ctx, self.vocab = int(ctx), int(vocab)
        self.NL, self.attn_layers = 4, [1, 3]
        self.NV, self.HK, self.CC, self.D, self.W = 1, 1, 3, 4, 4
        self.kv, self.use_gates, self.use_delta, self.use_attn = "f16", True, True, False
        self.manifest = {"model": "fake-arc", "dimensions": {"layers": self.NL}}
        self.report = {"device": {"name": "Fake Arc"}}
        self.M = {il: np.zeros((self.NV, self.HK, self.HK), dtype=np.float32) for il in range(self.NL)}
        self.conv = {il: np.zeros(3 * self.CC, dtype=np.float32) for il in range(self.NL)}
        self.Kc = {il: np.zeros((self.ctx, 1, 2), dtype=np.float16) for il in self.attn_layers}
        self.Vc = {il: np.zeros((self.ctx, 1, 2), dtype=np.float16) for il in self.attn_layers}
        self.dev = _FakeDev()
        self.Mdev, self.conv_state = "Mdev", "conv"
        self.dev.bufs["Mdev"] = np.zeros(self.NL * self.NV * self.HK * self.HK, dtype=np.float32)
        self.dev.bufs["conv"] = np.zeros(self.NL * 3 * self.CC, dtype=np.float32)
        self.m_before = []
        self.closed = False

    def step(self, tok, pos, head=True):
        self.m_before.append(float(self.dev.bufs["Mdev"][0]))
        for il in range(self.NL):
            if il in self.attn_layers:
                self.Kc[il][pos] = np.float16(tok + il)
                self.Vc[il][pos] = np.float16(tok + il + 1)
                continue
            weight = il + 1
            if self.use_gates:
                self.dev.bufs["conv"][il * 3 * self.CC] += weight
                if self.use_delta:
                    self.dev.bufs["Mdev"][il] += weight
                else:
                    self.M[il][0, 0, 0] += weight
            else:
                self.conv[il][0] += weight
                self.M[il][0, 0, 0] += weight
        if not head:
            return np.zeros(self.D, dtype=np.float32)
        logits = np.zeros(self.vocab, dtype=np.float32)
        logits[int(tok) % self.vocab] = 1.0
        return int(np.argmax(logits)), logits

    def reset(self):
        for il in range(self.NL):
            self.M[il].fill(0)
            self.conv[il].fill(0)
        for a in list(self.Kc.values()) + list(self.Vc.values()):
            a.fill(0)
        self.dev.bufs["Mdev"].fill(0)
        self.dev.bufs["conv"].fill(0)
        self.m_before = []

    def finish(self):
        pass

    def close(self):
        self.closed = True


def _engine(tmp_path, step=None):
    step = step or _FakeStep()
    vocab = {"t%d" % i: i for i in range(step.vocab)}
    (tmp_path / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    return intel_engine.ArcEngine(str(tmp_path), step=step, log=lambda *a: None)


def _cfg(tmp_path, keep=0):
    return {
        "checkpoint_every": 16, "park_max": 0, "prefix_max": keep, "prefix_min": 0,
        "checkpoint_budget_mb": 64, "state_dir": str(tmp_path / "state"),
        "turn_save": 0, "turn_keep": 0, "turn_disk_mb": 1, "turn_min": 64,
    }


def test_the_host_view_is_synced_from_the_device_state(tmp_path):
    step = _FakeStep()
    eng = _engine(tmp_path, step)
    eng.feed(1, 0)
    assert [float(m[0, 0, 0]) for m in eng.M] == [1.0, 3.0]
    assert [float(c[0]) for c in eng.conv] == [1.0, 3.0]
    assert [a[0, 0, 0] for a in eng.Kc] == [np.float16(2), np.float16(4)]
    assert [a[0, 0, 0] for a in eng.Vc] == [np.float16(3), np.float16(5)]

    # A restored host state goes back to the device before the next token.
    eng.M[0][0, 0, 0] = 7.0
    eng.conv[0][0] = 8.0
    eng.state_restored()
    assert float(step.dev.bufs["Mdev"][0]) == 7.0
    assert float(step.dev.bufs["conv"][0]) == 8.0


def test_the_runner_restores_a_branch_and_uploads_the_recurrent_state(tmp_path):
    step = _FakeStep()
    eng = _engine(tmp_path, step)
    runner = cache.Runner(eng, _cfg(tmp_path), "fake", lambda *a: None)
    runner.prepare([1, 2, 3], boundary=2, opening_end=1)
    after_first = list(step.m_before)

    # [1, 0, 3] shares one token with the first prompt: the checkpoint at 1 is
    # restored and token 0 is fed from the device state at that checkpoint.
    nxt, cached = runner.prepare([1, 0, 3], boundary=2, opening_end=1)
    assert cached == 1
    assert nxt == 3
    second = step.m_before[len(after_first):]
    assert second and second[0] == 1.0, (after_first, second)


def test_a_saved_opening_restores_the_host_arrays_and_the_device_state(tmp_path):
    step = _FakeStep()
    eng = _engine(tmp_path, step)
    for pos, tok in enumerate((1, 2, 3)):
        eng.feed(tok, pos)
    openings = cache.Openings(eng, str(tmp_path / "openings"), 2, lambda *a: None)
    tokens = [1, 2, 3]
    openings.save(tokens, [m.copy() for m in eng.M], [c.copy() for c in eng.conv])

    eng.reset()
    assert float(step.dev.bufs["Mdev"][0]) == 0.0
    p, _Ms, _Cs = openings.load(openings.key_of(tokens))
    assert p == 3
    assert [float(m[0, 0, 0]) for m in eng.M] == [3.0, 9.0]
    assert [float(c[0]) for c in eng.conv] == [3.0, 9.0]
    assert float(step.dev.bufs["Mdev"][0]) == 3.0
    assert float(step.dev.bufs["Mdev"][2]) == 9.0
    assert float(step.dev.bufs["conv"][0]) == 3.0
    assert float(step.dev.bufs["conv"][2 * 3 * step.CC]) == 9.0
    assert [a[2, 0, 0] for a in eng.Kc] == [np.float16(4), np.float16(6)]


def test_the_arc_cache_fingerprint_identifies_the_pack_layout_and_source(tmp_path):
    """A 4-trit state must never be resumed by a 5-trit (or other-source) engine.

    The saved-opening/turn key is the token prefix; the fingerprint is what keeps
    differently packed arithmetic apart when two packs share a state directory.
    """
    def fingerprint(trit_pack, source_sha256):
        step = _FakeStep()
        step.manifest = dict(step.manifest, model="Ternary-Bonsai-2.5-27B",
                             trit_pack=trit_pack, source_sha256=source_sha256)
        eng = _engine(tmp_path, step)
        try:
            return eng.cache_fingerprint()
        finally:
            eng.close()

    base = SERVER_27B_SOURCE_SHA256
    four = fingerprint(4, base)
    five = fingerprint(5, base)
    other_source = fingerprint(4, "0" * 64)
    assert len({four, five, other_source}) == 3


_ARC_BASE_MANIFEST = {
    "model": "Ternary-Bonsai-2.5-27B",
    "dimensions": {"width": 5120, "layers": 64},
    "source_format": "PTQ1_0",
    "source_sha256": SERVER_27B_SOURCE_SHA256,
    "trit_pack": 4,
}


@pytest.mark.parametrize("change", [
    {"model": "Other-Arc"},
    {"dimensions": {"width": 5120, "layers": 63}},
    {"dimensions": {"width": 5119, "layers": 64}},
    {"source_format": "Q2_0"},
    {"source_sha256": "0" * 64},
    {"trit_pack": 5},
], ids=["model", "layers", "width", "format", "source", "trit"])
def test_a_different_arc_pack_identity_is_invisible_to_the_cache(tmp_path, change):
    """Every identity field the requirement names must stop a saved state at the consumer."""
    def engine(manifest):
        step = _FakeStep()
        step.manifest = dict(step.manifest, **manifest)
        eng = _engine(tmp_path, step)
        return eng, cache.engine_fingerprint(eng, {"head": "exact"})

    tokens = [1, 2, 3]
    first, fp_first = engine(_ARC_BASE_MANIFEST)
    second, fp_second = engine(dict(_ARC_BASE_MANIFEST, **change))
    try:
        openings_first = cache.Openings(first, str(tmp_path / "openings"), 2, lambda *a: None,
                                        fingerprint=fp_first)
        for pos, tok in enumerate(tokens):
            first.feed(tok, pos)
        openings_first.save(tokens, [m.copy() for m in first.M], [c.copy() for c in first.conv])
        assert openings_first.has(tokens)

        openings_second = cache.Openings(second, str(tmp_path / "openings"), 2, lambda *a: None,
                                         fingerprint=fp_second)
        assert not openings_second.has(tokens)
        assert openings_first.key_of(tokens) not in openings_second.entries

        turns_first = cache.Turns(first, str(tmp_path / "turns"), keep=2, disk_mb=8,
                                  log=lambda *a: None, fingerprint=fp_first)
        assert turns_first.capture(tokens, ([m.copy() for m in first.M],
                                            [c.copy() for c in first.conv])) is True
        assert turns_first.wait(5)
        key = turns_first.key_of(tokens)
        assert key in turns_first.entries

        turns_second = cache.Turns(second, str(tmp_path / "turns"), keep=2, disk_mb=8,
                                   log=lambda *a: None, fingerprint=fp_second)
        assert key not in turns_second.entries
    finally:
        first.close()
        second.close()


def test_the_same_arc_pack_identity_can_reuse_its_saved_state(tmp_path):
    """The separation must not turn every cache into a miss for the same pack."""
    def engine():
        step = _FakeStep()
        step.manifest = dict(step.manifest, **_ARC_BASE_MANIFEST)
        eng = _engine(tmp_path, step)
        return eng, cache.engine_fingerprint(eng, {"head": "exact"})

    tokens = [1, 2, 3]
    first, fp_first = engine()
    second, fp_second = engine()
    try:
        openings_first = cache.Openings(first, str(tmp_path / "openings"), 2, lambda *a: None,
                                        fingerprint=fp_first)
        for pos, tok in enumerate(tokens):
            first.feed(tok, pos)
        openings_first.save(tokens, [m.copy() for m in first.M], [c.copy() for c in first.conv])
        assert fp_first[0] == fp_second[0]
        assert cache.Openings(second, str(tmp_path / "openings"), 2, lambda *a: None,
                              fingerprint=fp_second).has(tokens)

        turns_first = cache.Turns(first, str(tmp_path / "turns"), keep=2, disk_mb=8,
                                  log=lambda *a: None, fingerprint=fp_first)
        assert turns_first.capture(tokens, ([m.copy() for m in first.M],
                                            [c.copy() for c in first.conv])) is True
        assert turns_first.wait(5)
        key = turns_first.key_of(tokens)
        turns_second = cache.Turns(second, str(tmp_path / "turns"), keep=2, disk_mb=8,
                                   log=lambda *a: None, fingerprint=fp_second)
        assert key in turns_second.entries
    finally:
        first.close()
        second.close()


def test_a_runner_uses_the_pack_specific_cache_directory(tmp_path):
    """The production Runner must wire the pack set into its openings/turns roots."""
    cfg = _cfg(tmp_path)
    cfg.update(prefix_max=2, prefix_min=0, turn_save=0)
    runners = []
    try:
        for trit_pack in (4, 5):
            step = _FakeStep()
            step.manifest = dict(step.manifest, model="Ternary-Bonsai-2.5-27B",
                                 trit_pack=trit_pack, source_sha256=SERVER_27B_SOURCE_SHA256)
            eng = _engine(tmp_path, step)
            runners.append(cache.Runner(eng, cfg, "arc-27b", lambda *a: None))

        assert runners[0].fingerprint[0] != runners[1].fingerprint[0]
        assert runners[0].openings.root != runners[1].openings.root
        assert runners[0].turns.root != runners[1].turns.root
    finally:
        for runner in runners:
            runner.eng.close()


def test_the_cache_engine_fingerprint_separates_arc_pack_layouts(tmp_path):
    """`cache.Runner` saves under `engine_fingerprint`, not the raw Arc string."""
    fingerprints = []
    for trit_pack in (4, 5):
        step = _FakeStep()
        step.manifest = dict(step.manifest, model="Ternary-Bonsai-2.5-27B",
                             trit_pack=trit_pack, source_sha256=SERVER_27B_SOURCE_SHA256)
        eng = _engine(tmp_path, step)
        try:
            fingerprints.append(cache.engine_fingerprint(eng, {"head": "exact"})[0])
        finally:
            eng.close()
    assert fingerprints[0] != fingerprints[1]


def test_a_saved_turn_restores_the_device_state_too(tmp_path):
    step = _FakeStep()
    eng = _engine(tmp_path, step)
    for pos, tok in enumerate((1, 2, 3)):
        eng.feed(tok, pos)
    turns = cache.Turns(eng, str(tmp_path / "turns"), keep=2, disk_mb=8, log=lambda *a: None)
    assert turns.capture([1, 2, 3], ([m.copy() for m in eng.M], [c.copy() for c in eng.conv])) is True
    assert turns.wait(5)
    key = turns.key_of([1, 2, 3])

    eng.reset()
    assert float(step.dev.bufs["Mdev"][0]) == 0.0
    p, _Ms, _Cs = turns.load(key)
    assert p == 3
    assert float(step.dev.bufs["Mdev"][0]) == 3.0
    assert float(step.dev.bufs["Mdev"][2]) == 9.0
    assert float(step.dev.bufs["conv"][0]) == 3.0


def test_the_host_fallback_paths_keep_their_own_state(tmp_path):
    for gates, delta in ((False, True), (True, False)):
        step = _FakeStep()
        step.use_gates, step.use_delta = gates, delta
        eng = _engine(tmp_path, step)
        eng.feed(2, 0)
        assert [float(m[0, 0, 0]) for m in eng.M] == [1.0, 3.0]
        assert [float(c[0]) for c in eng.conv] == [1.0, 3.0]
        if not gates:
            assert float(step.dev.bufs["Mdev"][0]) == 0.0
        else:
            assert float(step.dev.bufs["conv"][0]) == 1.0
            assert float(step.dev.bufs["Mdev"][0]) == 0.0


def _char_tok():
    class CharTok(object):
        vocab = ["v%d" % i for i in range(256)]

        def encode(self, text):
            return [ord(c) % 256 for c in str(text)] or [1]

        def decode_bytes(self, token):
            return bytes([int(token) % 256])

    return CharTok()


def _drive_kindi(eng, cfg, tmp_path, grammar=False):
    from kindi import server
    from kindi.sampling import Sampler

    K = object.__new__(server.Kindi)
    K.cfg = dict(cfg)
    K.native = False
    K.nanbeige = None
    K.variant = "bonsai27"
    K.tok = _char_tok()
    K.eng = eng
    K.runner = cache.Runner(eng, _cfg(tmp_path), "fake", lambda *a: None)
    K.sample = Sampler(eng)
    K.busy = {"active": False, "phase": "", "prompt_tokens": 0, "cached": 0,
              "read": 0, "generated": 0, "started": 0.0}
    K.stats = {"requests": 0, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0,
               "gen_seconds": 0.0, "last_tok_s": 0.0, "spec_passes": 0, "spec_drafted": 0,
               "spec_accepted": 0}
    K.log = lambda *a: None
    K.head_mode = lambda: "exact"
    K.t0 = 0.0
    req = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 6 if grammar else 2,
           "temperature": 0.0, "top_p": 1.0, "top_k": 0}
    if grammar:
        req["response_format"] = {"type": "json_schema", "json_schema": {"schema": {
            "type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}}}
    picked = []
    sample = K.sample

    def recording(*args, **kwargs):
        allowed = kwargs.get("allowed")
        token = sample(*args, **kwargs)
        if allowed is not None:
            assert token in set(np.asarray(allowed).tolist())
        picked.append(token)
        return token

    K.sample = recording
    items = list(K.generate(req))
    return next(value for kind, value in items if kind == "done"), picked


def test_kindi_generate_runs_the_arc_engine_runner_and_sampler(tmp_path):
    eng = _engine(tmp_path, _FakeStep(ctx=128, vocab=256))
    cfg = _cfg(tmp_path)
    cfg.update(model_name="fake", temperature=0.0, top_p=1.0, top_k=0, max_tokens=2,
               repeat_stop=False, fast_clusters=0, head="exact", ctx=eng.ctx)
    done, picked = _drive_kindi(eng, cfg, tmp_path)
    assert done["finish"] == "length"
    assert len(picked) == 2


def test_kindi_generate_applies_a_json_grammar_over_the_arc_engine(tmp_path):
    eng = _engine(tmp_path, _FakeStep(ctx=128, vocab=256))
    cfg = _cfg(tmp_path)
    cfg.update(model_name="fake", temperature=0.0, top_p=1.0, top_k=0, max_tokens=6,
               repeat_stop=False, fast_clusters=0, head="exact", ctx=eng.ctx)
    done, picked = _drive_kindi(eng, cfg, tmp_path, grammar=True)
    assert done["finish"] == "length"
    assert picked


def test_the_arc_server_gate_refuses_a_non_measured_manifest(tmp_path):
    (tmp_path / "kindi_pack.json").write_text(json.dumps({"dimensions": {"width": 2048, "layers": 24}}),
                                            encoding="utf-8")
    with pytest.raises(SystemExit, match="Bonsai 2.5 27B"):
        intel_engine.ArcEngine(str(tmp_path), log=lambda *a: None)


def test_a_same_shaped_bonsai_2_27b_is_not_admitted(tmp_path):
    (tmp_path / "kindi_pack.json").write_text(json.dumps({
        "model": "Ternary-Bonsai-2-27B",
        "dimensions": {"width": 5120, "layers": 64}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="not 'Ternary-Bonsai-2-27B'"):
        intel_engine.ArcEngine(str(tmp_path), log=lambda *a: None)



def test_the_bonsai_backend_closes_its_engine():
    from kindi.backends.bonsai import BonsaiBackend

    class Engine(object):
        closed = False

        def close(self):
            self.closed = True

    backend = BonsaiBackend()
    engine = Engine()
    backend.engine = engine
    backend.close()
    assert backend.engine is None
    assert engine.closed


def _write_27b_pack(tmp_path):
    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "kindi_pack.json").write_text(json.dumps({
        "model": "Ternary-Bonsai-2.5-27b",
        "source_format": "PTQ1_0",
        "source_sha256": SERVER_27B_SOURCE_SHA256,
        "dimensions": {"width": 5120, "layers": 64},
    }), encoding="utf-8")
    (pack / "vocab.json").write_text(json.dumps(["<a>", "<b>", "<c>", "<d>"]), encoding="utf-8")
    (pack / "merges.txt").write_text("", encoding="utf-8")
    return pack


def _write_2b_pack(tmp_path, source_format=None):
    pack = tmp_path / "pack-2b"
    pack.mkdir()
    man = {
        "model": "Ternary-Bonsai-2-2B",
        "source_sha256": "36061ad406df8a4903a6db005be350c50fabfaf717f9ef0acf4b76adcd9929fa",
        "dimensions": {"width": 2048, "layers": 24},
    }
    if source_format is not None:
        man["source_format"] = source_format
    (pack / "kindi_pack.json").write_text(json.dumps(man), encoding="utf-8")
    (pack / "vocab.json").write_text(json.dumps(["<a>", "<b>", "<c>", "<d>"]), encoding="utf-8")
    (pack / "merges.txt").write_text("", encoding="utf-8")
    return pack


def test_the_intel_gateway_dispatches_to_the_arc_engine(tmp_path, monkeypatch):
    from kindi.engine import make_engine

    pack = _write_27b_pack(tmp_path)

    class GatewayArcStep(object):
        def __new__(cls, pack, ctx=4096, device=0, device_name=None, resident=None):
            return _FakeStep(ctx=ctx, vocab=4)

    from kindi import intel_step
    monkeypatch.setattr(intel_step, "ArcStep", GatewayArcStep)
    monkeypatch.setenv("KINDI_DEVICE", "intel")
    engine = make_engine(str(pack), ctx=16, log=lambda *a: None)
    try:
        assert isinstance(engine, intel_engine.ArcEngine)
        assert engine.kv == "f16"
    finally:
        engine.close()


def test_the_intel_gateway_loads_a_27b_pack_through_the_bonsai_backend(tmp_path, monkeypatch):
    from kindi.backends.bonsai import BonsaiBackend

    pack = _write_27b_pack(tmp_path)

    class GatewayArcStep(object):
        def __new__(cls, pack, ctx=4096, device=0, device_name=None, resident=None):
            return _FakeStep(ctx=ctx, vocab=4)

    from kindi import intel_step
    monkeypatch.setattr(intel_step, "ArcStep", GatewayArcStep)
    monkeypatch.setenv("KINDI_DEVICE", "intel")
    backend = BonsaiBackend()
    backend.load({"pack": str(pack), "ctx": 16})
    try:
        assert backend.loaded
        assert isinstance(backend.engine, intel_engine.ArcEngine)
        assert backend.engine.kv == "f16"
        assert len(backend.engine.vocab) == 4
    finally:
        backend.close()
    assert backend.engine is None
    assert not backend.loaded


def test_the_intel_gateway_dispatches_the_measured_2b_pack(tmp_path, monkeypatch):
    from kindi.engine import make_engine

    pack = _write_2b_pack(tmp_path)

    class GatewayArcStep(object):
        def __new__(cls, pack, ctx=4096, device=0, device_name=None, resident=None):
            return _FakeStep(ctx=ctx, vocab=4)

    from kindi import intel_step
    monkeypatch.setattr(intel_step, "ArcStep", GatewayArcStep)
    monkeypatch.setenv("KINDI_DEVICE", "intel")
    engine = make_engine(str(pack), ctx=16, log=lambda *a: None)
    try:
        assert isinstance(engine, intel_engine.ArcEngine)
        assert engine.kv == "f16"
    finally:
        engine.close()


def test_a_2b_pack_from_another_source_quantization_is_not_the_measured_artifact(tmp_path):
    from kindi import intel_gate

    measured = json.loads((_write_2b_pack(tmp_path) / "kindi_pack.json").read_text(encoding="utf-8"))
    assert intel_gate.server_supported(measured)
    assert intel_gate.server_name(measured) == intel_gate.SERVER_2B_MODEL
    for fmt in ("PQ2_0", "Q2_0"):
        other = dict(measured, source_format=fmt)
        assert not intel_gate.server_supported(other), fmt
        assert "Bonsai 2 2B" in intel_gate.server_refusal(other)
    five_trit = dict(measured, trit_pack=5)
    assert not intel_gate.server_supported(five_trit)
    assert not intel_gate.server_supported(dict(measured, model="x2b"))
    assert not intel_gate.server_supported(dict(measured, source_sha256="0" * 64))


def test_generate_walks_every_prompt_token_and_the_requested_steps(tmp_path):
    step = _FakeStep()
    eng = _engine(tmp_path, step)
    got = eng.generate([1, 2, 3], 4)
    assert len(got) == 4
    # Three prompt tokens feed two positions, then four head steps run.
    assert len(step.m_before) == 6
    assert got == [3, 3, 3, 3]      # _FakeStep's argmax is the token it was fed


def test_the_27b_gate_requires_a_measured_source_and_layout():
    from kindi import intel_gate

    man = {"model": "Ternary-Bonsai-2.5-27B", "source_format": "PTQ1_0",
           "source_sha256": intel_gate.SERVER_27B_SOURCE_SHA256,
           "dimensions": {"width": 5120, "layers": 64}}
    assert intel_gate.server_name(man) == intel_gate.SERVER_MODEL
    assert intel_gate.server_name(dict(man, source_sha256=intel_gate.SERVER_27B_MTP_SOURCE_SHA256)) \
        == intel_gate.SERVER_MODEL
    assert not intel_gate.server_supported(dict(man, source_sha256="0" * 64))
    five_trit = dict(man, trit_pack=5)
    assert intel_gate.server_name(five_trit) == intel_gate.SERVER_MODEL
    refused = dict(five_trit, source_sha256=intel_gate.SERVER_27B_MTP_SOURCE_SHA256)
    assert not intel_gate.server_supported(refused)
    assert "base-source 5-trit" in intel_gate.server_refusal(refused)


def test_a_failed_upload_blocks_decode_until_reset(tmp_path):
    step = _FakeStep()
    eng = _engine(tmp_path, step)
    eng.feed(1, 0)
    eng.M[0][0, 0, 0] = 7.0
    step.dev.fail_write = True
    with pytest.raises(RuntimeError, match="device write failed"):
        eng.state_restored()
    with pytest.raises(RuntimeError, match="did not complete a cache restore"):
        _ = eng.M
    with pytest.raises(RuntimeError, match="did not complete a cache restore"):
        eng.feed(2, 1)

    eng.reset()
    eng.feed(2, 1)
    assert float(step.dev.bufs["Mdev"][0]) == 1.0


def test_a_missing_vocabulary_closes_the_step(tmp_path):
    step = _FakeStep()
    with pytest.raises(OSError):
        intel_engine.ArcEngine(str(tmp_path), step=step, log=lambda *a: None)
    assert step.closed


def test_the_server_adapter_refuses_a_quantized_cache_and_accepts_attention_switches(tmp_path):
    step = _FakeStep()
    step.kv = "q8_0"
    with pytest.raises(SystemExit, match="f16 K/V only"):
        _engine(tmp_path, step)

    # Device attention is now the server default; the env gate no longer refuses it.
    old = os.environ.get("KINDI_INTEL_ATTN")
    os.environ["KINDI_INTEL_ATTN"] = "1"
    try:
        intel_engine._server_modes()
    finally:
        if old is None:
            os.environ.pop("KINDI_INTEL_ATTN", None)
        else:
            os.environ["KINDI_INTEL_ATTN"] = old


def test_the_server_accepts_the_resident_probe_mode(monkeypatch):
    """The resident path now keeps a host mirror, so saved openings can restore it."""
    monkeypatch.setenv("KINDI_INTEL_RESIDENT", "1")
    intel_engine._server_modes()


def test_the_server_refuses_an_injected_resident_step(tmp_path):
    """The constructor's test seam must not bypass the host-K/V rule."""
    step = _FakeStep()
    step.use_resident = True
    with pytest.raises(SystemExit, match="host K/V mirror"):
        _engine(tmp_path, step)
    assert step.closed                     # the engine owns a step once passed


def test_the_server_uses_the_resident_step_and_fills_the_host_kv_mirror(tmp_path):
    class _MirrorStep(_FakeStep):
        def __init__(self):
            super().__init__()
            self.use_resident = True
            self.use_attn = True
            self.mirror_reads = []
            self.mirror_writes = 0

        def read_kv_mirror(self, n):
            self.mirror_reads.append(n)

        def write_kv_mirror(self):
            self.mirror_writes += 1

    step = _MirrorStep()
    eng = _engine(tmp_path, step)
    assert eng._resident is True
    eng.feed(1, 0)
    assert step.mirror_reads == []          # no per-token drain
    assert eng.Kc[0][0, 0, 0] == np.float16(2)
    assert step.mirror_reads == [1]         # one lazy read for the checkpoint view
    assert eng.Vc[0][0, 0, 0] == np.float16(3)
    assert step.mirror_reads == [1]         # Kc/Vc share the dirty flag
    eng.state_restored()
    assert step.mirror_writes == 1

    # A branch restore must capture the device K/V before the cache replaces
    # the host state; otherwise state_restored uploads stale rows.
    eng.feed(3, 1)
    eng.begin_restore()
    assert step.mirror_reads[-1] == 2


def test_the_server_resident_default_can_be_disabled(monkeypatch):
    monkeypatch.delenv("KINDI_INTEL_SERVER_RESIDENT", raising=False)
    assert intel_engine._server_resident() is True
    for raw in ("0", "false", "no", "off"):
        monkeypatch.setenv("KINDI_INTEL_SERVER_RESIDENT", raw)
        assert intel_engine._server_resident() is False
    monkeypatch.setenv("KINDI_INTEL_SERVER_RESIDENT", "1")
    assert intel_engine._server_resident() is True


def test_an_owned_resident_step_is_closed_when_the_server_refuses_it(tmp_path, monkeypatch):
    """A step this constructor built must not leak its OpenCL objects on refusal."""
    (tmp_path / "kindi_pack.json").write_text(json.dumps({"model": "fake"}), encoding="utf-8")
    made = []

    class _OwnedStep(_FakeStep):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.use_resident = True
            made.append(self)

    from kindi import intel_gate, intel_step
    monkeypatch.setattr(intel_gate, "server_supported", lambda man: True)
    monkeypatch.setattr(intel_step, "ArcStep", _OwnedStep)
    with pytest.raises(SystemExit, match="host K/V mirror"):
        intel_engine.ArcEngine(str(tmp_path), device=0, log=lambda *a: None)
    assert made and made[0].closed


def test_the_server_accepts_an_empty_resident_variable(monkeypatch):
    """An empty value is off for the step, so it must be off for the server too."""
    monkeypatch.setenv("KINDI_INTEL_RESIDENT", "")
    intel_engine._server_modes()
    monkeypatch.setenv("KINDI_INTEL_RESIDENT", "false")
    intel_engine._server_modes()


def test_the_server_refuses_an_injected_device_attention_step(tmp_path):
    """Device attention has no host K/V, whether resident or not."""
    step = _FakeStep()
    step.use_attn = True
    with pytest.raises(SystemExit, match="device-attention"):
        _engine(tmp_path, step)


def test_the_server_refuses_device_attention_outside_the_resident_mode(tmp_path):
    """A non-resident device-attention step would bypass the mirror lifecycle."""
    class _MirrorStep(_FakeStep):
        def __init__(self):
            super().__init__()
            self.use_attn = True

        def read_kv_mirror(self, n):
            pass

        def write_kv_mirror(self):
            pass

    step = _MirrorStep()
    with pytest.raises(SystemExit, match="KINDI_INTEL_SERVER_RESIDENT"):
        _engine(tmp_path, step)
    assert step.closed


def test_the_server_treats_empty_and_false_attention_as_off(monkeypatch):
    monkeypatch.setenv("KINDI_INTEL_ATTN", "")
    intel_engine._server_modes()
    monkeypatch.setenv("KINDI_INTEL_ATTN", "false")
    intel_engine._server_modes()
