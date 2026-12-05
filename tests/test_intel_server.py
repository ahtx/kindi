"""Hardware-gated end-to-end check of the Arc server path.

Run on a host with an Arc card, a 2.5 27B pack and the OpenCL loader:

    KINDI_ARC_PACK=/path/to/bonsai-2.5-27b python -m pytest -q tests/test_intel_server.py

It is skipped everywhere else.  The first check is teacher-forced token identity
against the CPU engine (the oracle `kindi intel-step` uses); the second is the
server cache: a saved opening is written, the engine is reset, and the restored
state must produce the CPU's next token.  The third is `cache.Runner`: a branch
that shares a prefix restores the boundary checkpoint, including the device-side
recurrent state, and must agree with a fresh CPU read of the same branch.
"""
import os

import numpy as np
import pytest

PACK = os.environ.get("KINDI_ARC_PACK")
pytestmark = pytest.mark.skipif(not PACK, reason="set KINDI_ARC_PACK to a Bonsai 2.5 27B pack on an Arc host")


def _quiet(*args, **kwargs):
    pass


def test_the_arc_server_path_is_token_exact_and_resumes_a_saved_opening(tmp_path):
    from kindi import cache, cpu, intel_engine

    ctx = int(os.environ.get("KINDI_ARC_CTX", "2048"))
    prefix = [128, 2562, 2027, 31823]
    eng = intel_engine.ArcEngine(PACK, ctx=ctx, log=_quiet)
    # The default server path keeps attention on the host, so the two full f16
    # device K/V vectors must not be allocated in the first place (128 MiB at
    # 27B/2K, 1.5 GiB at 24K).
    assert eng.step_impl.Kdev is None and eng.step_impl.Vdev is None
    assert eng.report["kv"]["device_bytes"] == 0
    ref = cpu.Engine(PACK, ctx=ctx, threads=2, log=None)
    try:
        for pos, tok in enumerate(prefix[:-1]):
            eng.feed(tok, pos)
            ref.feed(tok, pos)
        toks = list(prefix)
        pos = len(prefix) - 1
        for _ in range(3):
            got = eng.step(toks[-1], pos)
            want = ref.step(toks[-1], pos)
            assert got == want, (pos, toks[-1], got, want)
            np.testing.assert_allclose(eng.ylog, ref.logits, atol=2e-3, rtol=2e-3)
            toks.append(want)
            pos += 1

        # A saved opening of every token but the last: reset, restore, then the
        # last token must decode exactly as the uninterrupted CPU state does.
        eng.reset()
        ref.reset()
        for p, tok in enumerate(prefix[:-1]):
            eng.feed(tok, p)
            ref.feed(tok, p)
        openings = cache.Openings(eng, str(tmp_path / "openings"), 2, _quiet)
        state = prefix[:-1]
        openings.save(state, [m.copy() for m in eng.M], [c.copy() for c in eng.conv])
        eng.reset()
        p, _Ms, _Cs = openings.load(openings.key_of(state))
        assert p == len(state)
        got = eng.step(prefix[-1], len(prefix) - 1)
        want = ref.step(prefix[-1], len(prefix) - 1)
        assert got == want
        np.testing.assert_allclose(eng.ylog, ref.logits, atol=2e-3, rtol=2e-3)
    finally:
        eng.close()
        ref.close()


def test_the_arc_server_branch_restores_the_boundary_checkpoint(tmp_path):
    from kindi import cache, cpu, intel_engine

    ctx = int(os.environ.get("KINDI_ARC_CTX", "2048"))
    eng = intel_engine.ArcEngine(PACK, ctx=ctx, log=_quiet)
    ref = cpu.Engine(PACK, ctx=ctx, threads=2, log=None)
    cfg = {"checkpoint_every": 16, "park_max": 0, "prefix_max": 2, "prefix_min": 1,
           "checkpoint_budget_mb": 0, "state_dir": str(tmp_path / "state"),
           "turn_save": 0, "turn_keep": 0, "turn_disk_mb": 1, "turn_min": 64}
    try:
        runner = cache.Runner(eng, cfg, "arc-27b", _quiet)
        first = [128, 2562, 2027, 31823]
        boundary = len(first) - 1
        runner.prepare(first, boundary, boundary)
        branch = first[:-1] + [2028]
        nxt, cached = runner.prepare(branch, boundary, boundary)
        assert cached >= boundary, cached
        for pos, tok in enumerate(branch[:-1]):
            ref.feed(tok, pos)
        want = ref.step(branch[-1], len(branch) - 1)
        assert nxt == want, (nxt, want)
    finally:
        eng.close()
        ref.close()
