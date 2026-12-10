# SPDX-License-Identifier: AGPL-3.0-only
"""The Intel step wiring: the float host model of the ternary GEMV, without a GPU.

The pack kernels accumulate the folded input in float32 (a real GEMV), and the host model in
`intel_ternary` is the bit-exact reference for them. These tests pin the two halves of that: the
model is float (with non-integer inputs it must NOT agree with the old int-truncated model, which
is the bug that made `pack_gemv4` return garbage on real activations), the split model is
consistent with the whole, and `_rms_rows` mirrors kcpu.c's rms_rows (mean square, not sum).
"""
import ctypes
import os

import numpy as np
import pytest

from kindi import intel_cl, intel_step, intel_ternary


def _int_model(bcodes, dpm, x, rows, cols):
    """The pre-fix host model: x truncated to int32 before the dot."""
    phases = cols // intel_ternary.PHASE
    codes = np.asarray(bcodes, dtype=np.uint8).reshape(phases, 32, rows)
    scales = np.asarray(dpm, dtype=np.float16).astype(np.float32)
    out = np.zeros(rows, dtype=np.float32)
    for ph in range(phases):
        b = codes[ph].astype(np.int32)
        xv = np.asarray(x, dtype=np.int32)[ph * intel_ternary.PHASE:(ph + 1) * intel_ternary.PHASE].reshape(32, 4)
        dot = ((b % 3 - 1) * xv[:, 0][:, None]
               + (b // 3 % 3 - 1) * xv[:, 1][:, None]
               + (b // 9 % 3 - 1) * xv[:, 2][:, None]
               + (b // 27 % 3 - 1) * xv[:, 3][:, None]).sum(axis=0)
        out = (out + dot.astype(np.float32) * scales[ph]).astype(np.float32)
    return out


def test_float_model_differs_from_int_model_on_real_activations():
    _trits, bcodes, dpm, x = intel_ternary.matrix(64, 512)
    f = intel_ternary.reference(bcodes, dpm, x, 64, 512)
    i = _int_model(bcodes, dpm, x, 64, 512)
    assert not np.allclose(f, i)
    # and the integer model is wrong by a large factor, not a rounding error
    assert np.abs(f - i).max() > 1.0


def test_float_model_still_matches_int_model_on_integer_activations():
    _trits, bcodes, dpm, _x = intel_ternary.matrix(64, 512)
    x = ((np.arange(512, dtype=np.int64) * 5 + 3) % 7 - 3).astype(np.float32)
    f = intel_ternary.reference(bcodes, dpm, x, 64, 512)
    i = _int_model(bcodes, dpm, x, 64, 512)
    assert np.array_equal(f, i)


def test_partials_sum_to_reference():
    for parts in (1, 2, 4):
        _trits, bcodes, dpm, x = intel_ternary.matrix(64, 512)
        split = intel_ternary.partials(bcodes, dpm, x, 64, 512, parts).sum(axis=0, dtype=np.float32)
        assert np.array_equal(split, intel_ternary.reference(bcodes, dpm, x, 64, 512))


def test_rms_rows_uses_mean_square():
    rng = np.random.RandomState(7)
    x = rng.randn(37).astype(np.float32)
    w = (1.0 + 0.1 * rng.randn(37)).astype(np.float32)
    got = intel_step._rms_rows(x, w, 37)
    acc = np.sum(x.astype(np.float64) * x.astype(np.float64))
    sc = np.float32(1.0) / np.float32(np.sqrt(np.float32(acc / np.float64(37)) + np.float32(1e-6)))
    want = ((x * sc) * w).astype(np.float32)
    assert np.array_equal(got, want)


def _tiny_pack(tmp_path):
    """A pack directory with just what a tokenizer needs: vocab.json and merges.txt."""
    import json
    vocab = ["!"] + ["a%d" % i for i in range(250)] + ["<|im_end|>", "<|endoftext|>"]
    (tmp_path / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (tmp_path / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
    return str(tmp_path)


def test_load_tokenizer_and_stop_ids_read_the_pack(tmp_path):
    """`intel-run` decodes text with the pack's own vocab; the stop set is the two end tokens."""
    tok = intel_step.load_tokenizer(_tiny_pack(tmp_path))
    assert len(tok.vocab) == 253
    assert intel_step._stop_ids(tok) == {251, 252}


def test_run_generate_reports_the_platform_error_instead_of_raising(tmp_path, monkeypatch):
    """A run with no usable GPU must come back as a report with `ok: False`, like run_step does."""
    tok = intel_step.load_tokenizer(_tiny_pack(tmp_path))
    monkeypatch.setattr(intel_step, "ArcStep", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no device")))
    report = intel_step.run_generate(str(tmp_path), [1, 2], 4, tok=tok)
    assert report["ok"] is False
    assert "no device" in report["error"]
    assert "error" in intel_step.render_generate(report)


def test_arc_step_selects_five_trit_gemv_and_embedding_layout(tmp_path):
    """A 5-trit manifest picks `pack_gemv5`, and `_embed_row` decodes its 26-byte phases."""
    import json

    from kindi.convert import phase_bytes5

    rng = np.random.RandomState(5)
    rows, cols = 4, 128
    trits = rng.randint(0, 3, size=(rows, cols)).astype(np.uint8)
    codes = np.ascontiguousarray(phase_bytes5(trits).T)
    scales = np.array([[0.5], [0.75], [1.0], [1.25]], dtype=np.float16)
    (tmp_path / "bcodes.bin").write_bytes(codes.tobytes())
    (tmp_path / "dpm.bin").write_bytes(scales.T.tobytes())
    (tmp_path / "f32.bin").write_bytes(b"")
    (tmp_path / "bcodes_index.json").write_text(json.dumps({
        "trit_pack": 5,
        "tensors": {"token_embd.weight": {"rows": rows, "ne0": cols, "bc_off": 0, "dpm_off": 0}},
    }), encoding="utf-8")
    (tmp_path / "kindi_pack.json").write_text(json.dumps({
        "trit_pack": 5, "bcodes_bytes": int(codes.nbytes), "dpm_bytes": int(scales.nbytes),
        "head": "token_embd.weight",
    }), encoding="utf-8")
    (tmp_path / "index.json").write_text(json.dumps({"tensors": {}}), encoding="utf-8")

    class _Dev(object):
        gemv4 = object()
        gemv5 = object()
        gemv4_wg = object()
        gemv5_wg = object()

    dev = _Dev()
    step = intel_step.ArcStep.__new__(intel_step.ArcStep)
    step.pack_dir, step.report, step.dev = str(tmp_path), {}, dev
    step._load_pack()
    assert step.trit_pack == 5
    assert dev.gemv is _Dev.gemv5 and dev.gemv_wg is _Dev.gemv5_wg
    want = (trits[2].astype(np.float32) - 1) * np.float32(scales[2, 0])
    np.testing.assert_array_equal(step._embed_row(2), want)
def test_gates_transcription_matches_vectorized_host_math():
    """The K5/K6 device kernels transcribe the host numpy lines op-for-op.

    GATES_SOURCE cannot run on CPU-only CI, so this pins its arithmetic: a float32 scalar
    transcription of ssm_gates/conv1d_silu (accumulation order included) is compared against
    the vectorized host path the kernels replaced. The gate dots reduce sequentially while
    numpy calls BLAS, so gb/gg agree to ~1e-7 (the softplus branch is exercised with a forced
    a > 20 entry); the conv mult/add chain has no reduction and no exp, so it is bit-exact.
    """
    rng = np.random.RandomState(11)
    D, NV, CC = 512, 9, 320
    xn = rng.randn(D).astype(np.float32)
    beta = rng.randn(NV, D).astype(np.float32)
    alpha = rng.randn(NV, D).astype(np.float32)
    dt = rng.randn(NV).astype(np.float32)
    dt[0] = np.float32(25.0)
    sa = (0.5 + rng.rand(NV)).astype(np.float32)
    gb_v = intel_step._sigm(beta @ xn)
    a = alpha @ xn + dt
    gg_v = np.where(a > 20.0, a, np.log1p(np.exp(np.minimum(a, 20.0)))).astype(np.float32) * sa
    gb_t = np.empty(NV, dtype=np.float32)
    gg_t = np.empty(NV, dtype=np.float32)
    for r in range(NV):
        sb = np.float32(0.0)
        sadd = np.float32(0.0)
        for i in range(D):
            sb = np.float32(sb + np.float32(beta[r, i] * xn[i]))
            sadd = np.float32(sadd + np.float32(alpha[r, i] * xn[i]))
        gb_t[r] = np.float32(1.0) / np.float32(np.float32(1.0) + np.exp(-sb).astype(np.float32))
        av = np.float32(sadd + dt[r])
        sp = av if av > np.float32(20.0) else np.log1p(np.exp(min(av, np.float32(20.0))))
        gg_t[r] = np.float32(sp * sa[r])
    assert a[0] > 20.0
    np.testing.assert_allclose(gb_t, gb_v, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(gg_t, gg_v, rtol=1e-6, atol=1e-7)
    w = rng.randn(CC, 4).astype(np.float32)
    cv = rng.randn(3 * CC).astype(np.float32)
    nwent = rng.randn(CC).astype(np.float32)
    o_v = cv[:CC] * w[:, 0] + cv[CC:2 * CC] * w[:, 1] + cv[2 * CC:] * w[:, 2] + nwent * w[:, 3]
    o_t = np.empty(CC, dtype=np.float32)
    for i in range(CC):
        s0, s1, s2 = cv[i], cv[CC + i], cv[2 * CC + i]
        y = np.float32(s0 * w[i, 0]) + np.float32(s1 * w[i, 1])
        y = np.float32(y + np.float32(s2 * w[i, 2]))
        y = np.float32(y + np.float32(nwent[i] * w[i, 3]))
        o_t[i] = y
    np.testing.assert_array_equal(o_t, o_v)
    np.testing.assert_array_equal(intel_step._silu(o_t), intel_step._silu(o_v))


def test_l2norm_helper_matches_scalar_kcpu_transcription():
    """The K7 L2 block is an L2 norm, not an RMS: no division by n, no weight, fmax floor.

    A float32 scalar transcription of kcpu.c's loop (sequential accumulation) is compared
    against the vectorized `_l2norm_rows` helper the device `l2norm_heads` kernel mirrors.
    The helper accumulates in float64 while the scalar loop is float32, so they agree to
    ~1e-7; the zero row exercises the 1e-6 floor (no NaN), and every nonzero row must come
    back at unit norm."""
    rng = np.random.RandomState(27)
    NK, HK = 3, 8
    cs = rng.randn(2 * NK * HK + 5 * HK).astype(np.float32)
    cs[HK:2 * HK] = np.float32(0.0)
    cs[2 * HK:3 * HK] *= np.float32(1e-9)
    got = intel_step._l2norm_rows(cs, NK, HK)
    assert got.shape == (2 * NK * HK,)
    want = np.empty(2 * NK * HK, dtype=np.float32)
    for r in range(2 * NK):
        xr = cs[r * HK:(r + 1) * HK]
        acc = np.float32(0.0)
        for e in range(HK):
            acc = np.float32(acc + np.float32(xr[e] * xr[e]))
        sc = np.float32(1.0) / max(np.float32(np.sqrt(acc)), np.float32(1e-6))
        want[r * HK:(r + 1) * HK] = (xr * sc).astype(np.float32)
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-7)
    assert np.all(np.isfinite(got))
    norms = np.sqrt(np.sum(got.reshape(2 * NK, HK).astype(np.float64) ** 2, axis=1))
    np.testing.assert_allclose(norms[0], 1.0, rtol=1e-6, atol=1e-7)
    np.testing.assert_array_equal(got[HK:2 * HK], np.zeros(HK, dtype=np.float32))


def test_delta_helper_matches_scalar_kcpu_transcription():
    """The K7 delta helper transcribes kcpu.c's per-head loop op-for-op.

    A float32 scalar triple loop (i-outer, j-inner, the C order) is compared against the
    vectorized `_delta_rule_numpy` helper the device `gdn_delta` kernel mirrors, state
    update included. Reductions span only HK=4 here, so they agree tightly."""
    rng = np.random.RandomState(48)
    NV, NK, HK = 3, 2, 4
    qk = rng.randn(2 * NK, HK).astype(np.float32)
    v = rng.randn(NV, HK).astype(np.float32)
    gb = (0.5 + rng.rand(NV)).astype(np.float32)
    gg = rng.randn(NV).astype(np.float32)
    M0 = rng.randn(NV, HK, HK).astype(np.float32)
    norm_w = (0.5 + rng.rand(HK)).astype(np.float32)
    got_out, got_M = intel_step._delta_rule_numpy(qk, v, gb, gg, M0.copy(), norm_w)
    M, out = M0.copy(), np.empty((NV, HK), dtype=np.float32)
    scale = np.float32(1.0 / np.sqrt(HK))
    for hh in range(NV):
        kh = hh % NK
        ks, qs = qk[NK + kh], qk[kh]
        e = np.exp(gg[hh]).astype(np.float32)
        sk = np.zeros(HK, dtype=np.float32)
        for i in range(HK):
            ki = np.float32(ks[i])
            for j in range(HK):
                sk[j] = np.float32(sk[j] + np.float32(np.float32(M[hh, i, j] * e) * ki))
        dd = np.empty(HK, dtype=np.float32)
        for j in range(HK):
            dd[j] = np.float32(np.float32(v[hh, j] - sk[j]) * gb[hh])
        o = np.zeros(HK, dtype=np.float32)
        for i in range(HK):
            ki = np.float32(ks[i])
            qi = np.float32(qs[i])
            for j in range(HK):
                mm = np.float32(np.float32(M[hh, i, j] * e) + np.float32(ki * dd[j]))
                M[hh, i, j] = mm
                o[j] = np.float32(o[j] + np.float32(mm * qi))
        o = np.float32(o * scale)
        acc = np.float64(0.0)
        for j in range(HK):
            acc += np.float64(o[j]) * np.float64(o[j])
        sc = np.float32(1.0) / np.float32(np.sqrt(np.float32(acc / np.float64(HK))
                                                  + np.float32(1e-6)))
        out[hh] = ((o * sc) * norm_w).astype(np.float32)
    np.testing.assert_allclose(got_out, out, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(got_M, M, rtol=1e-6, atol=1e-7)


@pytest.mark.skipif(os.environ.get("KINDI_INTEL_LIVE") != "1",
                    reason="needs an Intel GPU and the 2B pack")
def test_delta_live_matches_fallback(monkeypatch):
    """The K7 gate: device L2 + delta must reproduce the host path's tokens, live on the Arc.

    Runs the 2B teacher-forced oracle twice (KINDI_INTEL_DELTA=1 vs 0); both must verify
    against the CPU engine with identical tokens. Skipped without KINDI_INTEL_LIVE=1, so
    CPU-only CI never needs a GPU; the benchmark page records the measured runs."""
    pack = os.path.expanduser("~/.kindi/packs/bonsai-2b")
    if not os.path.isdir(pack):
        pytest.skip("no 2B pack")
    monkeypatch.setenv("KINDI_INTEL_DELTA", "1")
    on = intel_step.run_step(pack, None, 2, device_name="Arc")
    monkeypatch.setenv("KINDI_INTEL_DELTA", "0")
    off = intel_step.run_step(pack, None, 2, device_name="Arc")
    assert on["ok"] and off["ok"]
    assert [s["tok"] for s in on["steps"]] == [s["tok"] for s in off["steps"]]


def test_argmax_helper_matches_numpy_with_ties():
    """The K11 spec twin transcribes the first-max-wins rule.

    `_argmax_numpy` (strict `>`, like the device `argmax_row` kernel and kcpu.c's head
    loop) is compared against `np.argmax` on random rows and on rows with tied maxima
    at several positions: ties must resolve to the first index, and the single-element
    row exercises the loop boundary."""
    rng = np.random.RandomState(63)
    for trial in range(25):
        row = rng.randn(int(rng.randint(1, 300))).astype(np.float32)
        if trial % 3 == 0 and len(row) > 2:
            row[rng.randint(0, len(row))] = row.max()
        assert intel_step._argmax_numpy(row) == int(np.argmax(row))
    tied = np.array([1.0, 5.0, 3.0, 5.0, 5.0], dtype=np.float32)
    assert intel_step._argmax_numpy(tied) == 1


@pytest.mark.skipif(os.environ.get("KINDI_INTEL_LIVE") != "1",
                    reason="needs an Intel GPU and the 2B pack")
def test_argmax_live_matches_fallback(monkeypatch):
    """The K11 gate: device argmax must reproduce the host path's tokens, live on the Arc.

    Runs the 2B teacher-forced oracle twice (KINDI_INTEL_ARGMAX=1 vs 0); both must verify
    against the CPU engine with identical tokens. The device path returns no logits, so
    the oracle records null dlogits there and token identity is the gate. Skipped without
    KINDI_INTEL_LIVE=1, so CPU-only CI never needs a GPU."""
    pack = os.path.expanduser("~/.kindi/packs/bonsai-2b")
    if not os.path.isdir(pack):
        pytest.skip("no 2B pack")
    monkeypatch.setenv("KINDI_INTEL_ARGMAX", "1")
    on = intel_step.run_step(pack, None, 2, device_name="Arc")
    monkeypatch.setenv("KINDI_INTEL_ARGMAX", "0")
    off = intel_step.run_step(pack, None, 2, device_name="Arc")
    assert on["ok"] and off["ok"]
    assert [s["tok"] for s in on["steps"]] == [s["tok"] for s in off["steps"]]
    assert all(s["got_tok"] == s["ref_tok"] for s in on["steps"])
    assert all(s["max_abs_diff"] is None for s in on["steps"])
    assert all(s["max_abs_diff"] is not None for s in off["steps"])


def test_qk_norm_rope_helper_matches_host_math():
    """The K9 spec twin transcribes the host RMS + partial RoPE row op-for-op.

    A float32 scalar transcription of the `_rms_rows` + RoPE lines the device
    `qk_norm_rope` kernel mirrors is compared against the `_qk_norm_rope_numpy` helper.
    The helper accumulates the mean square Kahan-style while `_rms_rows` uses float64,
    so they agree to ~1e-7; the zero row exercises the 1e-6 floor (no NaN), and rows
    past 2*rh must pass through untouched."""
    rng = np.random.RandomState(61)
    HD, rh = 16, 4
    src = rng.randn(HD).astype(np.float32)
    w = (0.5 + rng.rand(HD)).astype(np.float32)
    cs = rng.randn(rh).astype(np.float32)
    sn = rng.randn(rh).astype(np.float32)
    got = intel_step._qk_norm_rope_numpy(src, w, cs, sn, HD, rh)
    assert got.shape == (HD,)
    tmp = intel_step._rms_rows(src, w, HD)
    want = tmp.copy()
    a_, b_ = tmp[:rh], tmp[rh:2 * rh]
    want[:rh] = a_ * cs - b_ * sn
    want[rh:2 * rh] = a_ * sn + b_ * cs
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-7)
    zero = intel_step._qk_norm_rope_numpy(np.zeros(HD, dtype=np.float32), w, cs, sn,
                                          HD, rh)
    assert np.all(np.isfinite(zero))
    np.testing.assert_array_equal(zero, np.zeros(HD, dtype=np.float32))
    tiny = intel_step._qk_norm_rope_numpy((rng.randn(HD) * 1e-9).astype(np.float32),
                                          w, cs, sn, HD, rh)
    assert np.all(np.isfinite(tiny))


def test_attn_decode_helper_matches_host_math():
    """The K10 spec twin transcribes the host scores/softmax/weighted-V lines.

    A float32 scalar triple loop (t-outer, j-inner, the C order) is compared against the
    `_attn_decode_numpy` helper the device `attn_decode` kernel mirrors, gate included.
    Reductions span only HD=8 here, so they agree tightly."""
    rng = np.random.RandomState(62)
    n, HD = 5, 8
    q = rng.randn(HD).astype(np.float32)
    K = rng.randn(n, HD).astype(np.float32).astype(np.float16).astype(np.float32)
    V = rng.randn(n, HD).astype(np.float32).astype(np.float16).astype(np.float32)
    gate = rng.randn(HD).astype(np.float32)
    got = intel_step._attn_decode_numpy(q, K, V, gate)
    assert got.shape == (HD,)
    sc = np.sum(K * q[None, :], axis=1).astype(np.float32) * np.float32(0.0625)
    mx = np.max(sc)
    ex = np.exp(sc - mx)
    pr = (ex / np.sum(ex)).astype(np.float32)
    acc = np.sum(V * pr[:, None], axis=0).astype(np.float32)
    want = (acc * intel_step._sigm(gate)).astype(np.float32)
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-7)
    assert np.all(np.isfinite(got))


def test_q8_0_cache_round_trips_within_half_a_step():
    """The host q8_0 cache is int8 + one fp16 scale per 32 values, like the CUDA layout.

    Error is bounded by half a quantization step (plus the fp16 scale's own rounding); an
    all-zero block stores a zero scale and decodes exactly, so an untouched cache is not NaN.
    """
    rng = np.random.RandomState(63)
    x = rng.randn(6, 128).astype(np.float32) * np.linspace(0.5, 4.0, 6, dtype=np.float32)[:, None]
    q, d = intel_step.q8_0_encode(x)
    assert q.shape == x.shape and q.dtype == np.int8
    assert d.shape == (6, 4) and d.dtype == np.float16
    got = intel_step.q8_0_decode(q, d)
    step = np.repeat(d.astype(np.float32), 32, axis=-1)
    assert (np.abs(got - x) <= step / 2 + np.abs(x) * 1e-3).all()
    z = np.zeros((3, 32), dtype=np.float32)
    qz, dz = intel_step.q8_0_encode(z)
    assert not qz.any() and not dz.any()
    np.testing.assert_array_equal(intel_step.q8_0_decode(qz, dz), z)
    with pytest.raises(ValueError, match="multiple of 32"):
        intel_step.q8_0_encode(np.zeros(100, dtype=np.float32))
    with pytest.raises(ValueError, match="cannot come from"):
        intel_step.q8_0_decode(np.zeros(32, dtype=np.int8), np.zeros(2, dtype=np.float16))


def test_k8v4_v_cache_round_trips_within_half_a_step():
    """The k8v4 V codec is symmetric 4-bit, one fp16 scale per 32 values, like the CUDA layout.

    The scale is amax / 7 (the largest magnitude maps to +/-7), so error is bounded by half a
    step plus the fp16 scale's own rounding; the low nibble is the even index, and a zero block
    stores a zero scale and zero nibbles so it decodes exactly.
    """
    rng = np.random.RandomState(64)
    x = rng.randn(4, 128).astype(np.float32) * np.linspace(0.5, 4.0, 4, dtype=np.float32)[:, None]
    packed, d = intel_step.q4_encode(x)
    assert packed.shape == (4, 64) and packed.dtype == np.uint8
    assert d.shape == (4, 4) and d.dtype == np.float16
    got = intel_step.q4_decode(packed, d)
    step = np.repeat(d.astype(np.float32), 32, axis=-1)
    assert (np.abs(got - x) <= step / 2 + np.abs(x) * 1e-3).all()
    assert (np.abs(got - x) <= np.abs(x).max(axis=-1, keepdims=True) / 14 + 1e-5).all()
    z = np.zeros((2, 32), dtype=np.float32)
    pz, dz = intel_step.q4_encode(z)
    assert (pz == 0x88).all() and not dz.any()      # q = 0 stores as the neutral nibble 8
    np.testing.assert_array_equal(intel_step.q4_decode(pz, dz), z)
    with pytest.raises(ValueError, match="multiple of 32"):
        intel_step.q4_encode(np.zeros(100, dtype=np.float32))
    with pytest.raises(ValueError, match="cannot come from"):
        intel_step.q4_decode(np.zeros(16, dtype=np.uint8), np.zeros(2, dtype=np.float16))


def test_kv_bytes_counts_the_layout_it_stores():
    """The report's footprint follows the arrays: f16 4 B, q8_0 2 B + 1/8, k8v4 1.5 B + 1/8 a value."""
    cells = 32 * 10_000
    assert intel_step._kv_bytes("f16", cells) == 4 * cells
    assert intel_step._kv_bytes("q8_0", cells) == 2 * cells + 4 * (cells // 32)
    assert intel_step._kv_bytes("k8v4", cells) == cells + cells // 2 + 4 * (cells // 32)


def test_kv_mode_refuses_what_it_cannot_serve(monkeypatch):
    """The Arc step's cache mode: f16 by default, q8_0 and gated k8v4 only for host attention.

    The ARC-1 device kernels read f16 K/V, so either quantized mode with KINDI_INTEL_ATTN=1 is a
    configuration error rather than a silent fallback; the codecs' 32-value block also rules out
    a head dim that is not a multiple of it, and k8v4 keeps the CUDA cache's experimental gate.
    """
    assert intel_step._kv_mode("", False, 128) == "f16"
    assert intel_step._kv_mode(None, False, 256) == "f16"
    assert intel_step._kv_mode("Q8_0", False, 128) == "q8_0"
    with pytest.raises(SystemExit, match="host attention"):
        intel_step._kv_mode("q8_0", True, 128)
    with pytest.raises(SystemExit, match="multiple of 32"):
        intel_step._kv_mode("q8_0", False, 100)
    monkeypatch.delenv("KINDI_KV_EXPERIMENTAL", raising=False)
    with pytest.raises(SystemExit, match="KINDI_KV_EXPERIMENTAL=1"):
        intel_step._kv_mode("k8v4", False, 128)
    monkeypatch.setenv("KINDI_KV_EXPERIMENTAL", "1")
    assert intel_step._kv_mode("K8V4", False, 128) == "k8v4"
    with pytest.raises(SystemExit, match="host attention"):
        intel_step._kv_mode("k8v4", True, 128)
    with pytest.raises(SystemExit, match="multiple of 32"):
        intel_step._kv_mode("k8v4", False, 100)
    with pytest.raises(SystemExit, match="f16, q8_0 or k8v4"):
        intel_step._kv_mode("fp8", False, 128)


def test_attn_decode_online_matches_batch():
    """The online twin is the batch twin's math: same result up to rescale rounding.

    Pins the `attn_fused` decode contract (running max/sum with rescaling, single pass)
    against the batch spec twin at a tolerance the rescale multiplications fit in; the
    device kernel is then checked against the online twin by composition below."""
    rng = np.random.RandomState(63)
    n, HD = 9, 16
    q = rng.randn(HD).astype(np.float32)
    K = rng.randn(n, HD).astype(np.float32).astype(np.float16).astype(np.float32)
    V = rng.randn(n, HD).astype(np.float32).astype(np.float16).astype(np.float32)
    gate = rng.randn(HD).astype(np.float32)
    got = intel_step._attn_decode_online_numpy(q, K, V, gate)
    want = intel_step._attn_decode_numpy(q, K, V, gate)
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)
    assert np.all(np.isfinite(got))


def test_attn_fused_order_matches_host_math():
    """The ARC-1f op order: norm+RoPE, f16 append, online-softmax scores/weighted-V, gate.

    Composes the two spec twins over one synthetic head through an f16 K/V cache and
    checks the result against the host `_attn` lines computed independently: the fused
    kernel must implement exactly this order, so the twin composition is its contract.
    The online rescale rounding widens the tolerance to 1e-6 (verified tight above)."""
    rng = np.random.RandomState(65)
    HD, rh = 16, 4
    qhalf = rng.randn(HD).astype(np.float32)
    ksrc = rng.randn(HD).astype(np.float32)
    vrow = rng.randn(HD).astype(np.float32)
    wq = (0.5 + rng.rand(HD)).astype(np.float32)
    wk = (0.5 + rng.rand(HD)).astype(np.float32)
    cs = rng.randn(rh).astype(np.float32)
    sn = rng.randn(rh).astype(np.float32)
    gate = rng.randn(HD).astype(np.float32)
    n = 3
    Kh = rng.randn(n, HD).astype(np.float32)
    Vh = rng.randn(n, HD).astype(np.float32)
    q = intel_step._qk_norm_rope_numpy(qhalf, wq, cs, sn, HD, rh)
    k = intel_step._qk_norm_rope_numpy(ksrc, wk, cs, sn, HD, rh)
    K = np.concatenate([Kh, k[None, :]], axis=0)
    V = np.concatenate([Vh, vrow[None, :]], axis=0)
    Kf = K.astype(np.float16).astype(np.float32)
    Vf = V.astype(np.float16).astype(np.float32)
    got = intel_step._attn_decode_online_numpy(q, Kf, Vf, gate)
    tmpq = intel_step._rms_rows(qhalf, wq, HD)
    want_q = tmpq.copy()
    a_, b_ = tmpq[:rh], tmpq[rh:2 * rh]
    want_q[:rh] = a_ * cs - b_ * sn
    want_q[rh:2 * rh] = a_ * sn + b_ * cs
    tmpk = intel_step._rms_rows(ksrc, wk, HD)
    want_k = tmpk.copy()
    c_, d_ = tmpk[:rh], tmpk[rh:2 * rh]
    want_k[:rh] = c_ * cs - d_ * sn
    want_k[rh:2 * rh] = c_ * sn + d_ * cs
    Kr = np.concatenate([Kh, want_k[None, :]], axis=0).astype(np.float16).astype(np.float32)
    Vr = np.concatenate([Vh, vrow[None, :]], axis=0).astype(np.float16).astype(np.float32)
    sc = np.sum(Kr * want_q[None, :], axis=1).astype(np.float32) * np.float32(0.0625)
    mx = np.max(sc)
    ex = np.exp(sc - mx)
    pr = (ex / np.sum(ex)).astype(np.float32)
    acc = np.sum(Vr * pr[:, None], axis=0).astype(np.float32)
    want = (acc * intel_step._sigm(gate)).astype(np.float32)
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)
    assert np.all(np.isfinite(got))


@pytest.mark.skipif(os.environ.get("KINDI_INTEL_LIVE") != "1",
                    reason="needs an Intel GPU and the 2B pack")
def test_attn_live_matches_fallback(monkeypatch):
    """The ARC-1 gate: device RMS/RoPE/scores/softmax must reproduce the host path's tokens.

    Runs the 2B teacher-forced oracle twice (KINDI_INTEL_ATTN=1 vs 0); both must verify
    against the CPU engine with identical tokens. Skipped without KINDI_INTEL_LIVE=1, so
    CPU-only CI never needs a GPU; the benchmark page records the measured runs."""
    pack = os.path.expanduser("~/.kindi/packs/bonsai-2b")
    if not os.path.isdir(pack):
        pytest.skip("no 2B pack")
    monkeypatch.setenv("KINDI_INTEL_ATTN", "1")
    on = intel_step.run_step(pack, None, 2, device_name="Arc")
    monkeypatch.setenv("KINDI_INTEL_ATTN", "0")
    off = intel_step.run_step(pack, None, 2, device_name="Arc")
    assert on["ok"] and off["ok"]
    assert [s["tok"] for s in on["steps"]] == [s["tok"] for s in off["steps"]]


@pytest.mark.skipif(os.environ.get("KINDI_INTEL_LIVE") != "1",
                    reason="needs an Intel GPU and the 2B pack")
def test_attn_fused_matches_fallback(monkeypatch):
    """The ARC-1f gate: the fused single pass must reproduce the host path's tokens.

    Runs the 2B teacher-forced oracle three ways (fused, split, host fallback); all
    three must verify against the CPU engine with identical tokens. Skipped without
    KINDI_INTEL_LIVE=1, so CPU-only CI never needs a GPU."""
    pack = os.path.expanduser("~/.kindi/packs/bonsai-2b")
    if not os.path.isdir(pack):
        pytest.skip("no 2B pack")
    monkeypatch.setenv("KINDI_INTEL_ATTN", "1")
    monkeypatch.setenv("KINDI_INTEL_ATTN_FUSED", "1")
    fused = intel_step.run_step(pack, None, 2, device_name="Arc")
    monkeypatch.setenv("KINDI_INTEL_ATTN_FUSED", "0")
    split = intel_step.run_step(pack, None, 2, device_name="Arc")
    monkeypatch.setenv("KINDI_INTEL_ATTN", "0")
    off = intel_step.run_step(pack, None, 2, device_name="Arc")
    assert fused["ok"] and split["ok"] and off["ok"]
    assert [s["tok"] for s in fused["steps"]] == [s["tok"] for s in split["steps"]]
    assert [s["tok"] for s in fused["steps"]] == [s["tok"] for s in off["steps"]]


class _ClLib(object):
    """Records the release calls a device makes; every call answers CL_SUCCESS."""

    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        def call(*args, **kwargs):
            self.calls.append(name)
            return 0
        return call


def test_a_device_release_frees_every_object_it_created_once():
    dev = intel_step._Device.__new__(intel_step._Device)
    dev.report = {"returncodes": {}}
    dev.lib = _ClLib()
    dev.queue, dev.context = 11, 12
    dev.buffers, dev.kernels, dev.programs = [21, 22], [31, 32], [41]
    dev.enqueues, dev._released = 0, False
    assert dev.release() == 5              # two kernels, one program, two buffers
    assert dev.lib.calls == ["clFinish", "clReleaseKernel", "clReleaseKernel", "clReleaseProgram",
                             "clReleaseMemObject", "clReleaseMemObject",
                             "clReleaseCommandQueue", "clReleaseContext"]
    assert (dev.buffers, dev.kernels, dev.programs) == ([], [], [])
    assert dev.queue is None and dev.context is None
    assert dev.release() == 0 and len(dev.lib.calls) == 8      # a second call is a no-op


def test_a_device_whose_setup_failed_halfway_still_releases():
    dev = intel_step._Device.__new__(intel_step._Device)
    dev.report = {"returncodes": {}}
    dev.lib = _ClLib()
    dev.queue = dev.context = None
    dev.buffers, dev.kernels, dev.programs = [], [7], []
    dev.enqueues, dev._released = 0, False
    assert dev.release() == 1
    assert dev.lib.calls == ["clReleaseKernel"]


def test_the_attn_build_option_follows_the_head_dim():
    """HD % 8 == 0 is the only head_dim the half8 K/V loads can index exactly, so every other one
    asks for the scalar path instead of being refused at pack load. That tail is a lane-alignment
    fallback on a driver that has fp16; without `cl_khr_fp16` neither path builds (`vstore_half`)."""
    wg = b"-DATTN_WG_MAX=%d" % intel_step.ATTN_WG_MAX
    assert intel_step._attn_build_options(128) == wg
    assert intel_step._attn_build_options(256) == wg
    assert intel_step._attn_build_options(100) == wg + b" -DKINDI_NO_HALF8=1"
    assert intel_step._attn_build_options(6) == wg + b" -DKINDI_NO_HALF8=1"


def test_attn_workgroup_capacity_is_a_build_option_not_a_second_literal():
    """The Python constant is passed with -D; the source has no 2048 to drift from."""
    assert "#define ATTN_WG_MAX" not in intel_step.GATES_SOURCE
    assert (b"-DATTN_WG_MAX=%d" % intel_step.ATTN_WG_MAX) in intel_step._attn_build_options(128)


def test_a_device_without_fp16_is_refused_before_a_program_is_built():
    """The f16 K/V cache needs cl_khr_fp16; a late OpenCL build error is not a useful diagnosis."""
    with pytest.raises(ValueError, match="cl_khr_fp16"):
        intel_step._require_fp16({"extensions": "cl_khr_fp64"})
    intel_step._require_fp16({"extensions": "cl_khr_fp16 cl_khr_fp64"})


def _half8_lane(base, j):
    """The K/V half `vload_half8((base + j) >> 3, Kdev)` reads for lane j (OpenCL: p[8o .. 8o+7])."""
    return ((base + j) >> 3) * 8


def _kv_dot(K, q, hd, base, vector):
    """The kernel's score loop (intel_step.py:530-545): vector blocks of 8, then the scalar tail."""
    a, j = 0.0, 0
    while vector and j + 8 <= hd:
        o = _half8_lane(base, j)
        # the kernel's `a += pr.s0; a += pr.s1; ...`: eight sequential adds, left to right, so an
        # exactly aligned load reproduces the scalar sum bit for bit (a np.dot here would round
        # differently and hide that the indices are what changed)
        for lane in range(8):
            a += float(K[o + lane]) * float(q[j + lane])
        j += 8
    while j < hd:
        a += float(K[base + j]) * float(q[j])
        j += 1
    return a


def test_half8_kv_lanes_read_the_wrong_block_when_head_dim_is_not_a_multiple_of_8():
    """Pins the arithmetic behind `-DKINDI_NO_HALF8` without the Arc.

    `attn_decode`/`attn_fused` compute `base = moff + (t * NKV + kv) * HD` and load K with
    `vload_half8((base + j) >> 3, Kdev)` (intel_step.py:530-537 and its four siblings).
    `vload_half8` returns p[8o .. 8o+7], so lane j comes from `8 * ((base + j) // 8)`, which is
    `base + j` only while that index is 8-aligned. The host computes `moff = ai * ctx * NKV * HD`
    (intel_step.py:1558), so every base is a multiple of HD: aligned for HD % 8 == 0, and for any
    other HD the `(t * NKV + kv)` term walks off the grid. The first `base % 8` lanes of each 8-block
    then read halves *before* the row (the tail of the block is still right, which is why the bug
    looks like a small numeric drift). `_attn_build_options` turns the vector path off for exactly
    those packs, and the scalar `vload_half(base + j)` is exact at every HD.
    """
    hd, nkv = 12, 2                       # a legal head_dim (HD > 256 is what the host refuses)
    rng = np.random.default_rng(11)
    K = rng.standard_normal(2048).astype(np.float16)   # the f16 K cache, one distinct half per index
    q = rng.standard_normal(hd).astype(np.float32)
    assert intel_step._attn_build_options(hd).endswith(b"-DKINDI_NO_HALF8=1")
    # the mirror is only useful while the kernel says the same two things
    assert "vload_half8((base + j) >> 3" in intel_step.GATES_SOURCE
    assert "vload_half(base + j, (const __global half *)Kdev)" in intel_step.GATES_SOURCE

    base = 0 + (1 * nkv + 1) * hd          # moff = 0 (an HD multiple), t = 1, kv = 1 -> 36
    assert base == 36 and base % 8 == 4
    # lane j reads the start of the 8-half block that holds it, so every lane whose own index is not
    # 8-aligned comes from earlier in the block (32 instead of 33, 40 instead of 41, ...); only the
    # one lane per block that lands on the boundary is right
    wrong = 0
    for j in range(0, 16):
        want = base + j
        got = _half8_lane(base, j)
        assert got == 8 * (want // 8)
        assert (got != want) == (want % 8 != 0)
        wrong += got != want
    assert wrong == 14                    # seven of each block's eight lanes; one boundary lane is exact

    scalar = _kv_dot(K, q, hd, base, vector=False)
    vector = _kv_dot(K, q, hd, base, vector=True)
    assert vector != scalar
    # not float noise: the disagreement is the four misread lanes, each a full half's worth of dot
    assert abs(vector - scalar) > 1e-3


def test_half8_kv_lanes_are_exact_when_head_dim_is_a_multiple_of_8():
    """The same loop at HD % 8 == 0: every base is 8-aligned, so vector and scalar agree exactly."""
    hd, nkv, ctx, n = 128, 2, 16, 4
    rng = np.random.default_rng(5)
    K = rng.standard_normal(hd * nkv * (ctx + n) * 3).astype(np.float16)
    q = rng.standard_normal(hd).astype(np.float32)
    assert b"KINDI_NO_HALF8" not in intel_step._attn_build_options(hd)
    for ai in range(3):
        moff = ai * ctx * nkv * hd          # the host's moff, intel_step.py:1558
        for t in range(n):
            for kv in range(nkv):
                base = moff + (t * nkv + kv) * hd
                assert base % 8 == 0
                for j in range(0, hd, 8):
                    assert _half8_lane(base, j) == base + j
                assert _kv_dot(K, q, hd, base, vector=True) == _kv_dot(K, q, hd, base, vector=False)


class _InfoLib(object):
    """clGetDeviceInfo for one fake device: strings for the info params, 8 for the scalars."""

    strings = {0x102B: b"Intel(R) Arc(TM) A770 Graphics", 0x102C: b"Intel", 0x102D: b"32.0.101.9175",
               0x102F: b"OpenCL 1.2 ", 0x1031: b"OpenCL C 1.2 ",
               0x1030: b"cl_khr_fp16 cl_khr_fp64 cl_khr_subgroups"}

    def clGetDeviceInfo(self, device, param, size, buf, written):
        text = self.strings.get(param)
        if buf is None:
            written._obj.value = (len(text) + 1) if text else 8
            return 0
        data = (text + b"\0") if text else ctypes.string_at(ctypes.byref(ctypes.c_uint64(8)), 8)
        n = min(len(data), int(size))
        ctypes.memmove(buf, data, n)
        written._obj.value = n
        return 0


def test_the_device_report_carries_the_extension_string():
    """`intel_step` reads `fp16` from this dict, and until 2026-11-29 the key was absent, so every
    device reported fp16=False and `HAVE_HALF8` stayed 0 in every build - the half8 K/V loads
    were dead on the A770 even though it advertises the extension."""
    info = intel_cl._device_report(_InfoLib(), 0)
    assert "cl_khr_fp16" in info["extensions"]
    assert info["name"].startswith("Intel")


def test_the_scalar_kv_loads_cast_the_ushort_cache_to_half():
    """``vload_half`` takes ``const __global half *``, and the cache is ``ushort`` storage: an
    uncast call is a type error on every driver (the half8 path already casts)."""
    src = intel_step.GATES_SOURCE
    assert src.count("vload_half(") == 8
    assert src.count("(const __global half *)") == 15          # 8 scalar + 7 half8 loads
    assert "vload_half(base + j, Kdev)" not in src
    assert "vload_half(base + j, Vdev)" not in src


def test_the_kernel_can_force_the_scalar_kv_path():
    src = intel_step.GATES_SOURCE
    assert "#ifdef KINDI_NO_HALF8" in src
    # the override comes after the cl_khr_fp16 probe, so a device that has fp16 can still be told
    # to compile the scalar loads
    assert src.index("#ifdef cl_khr_fp16") < src.index("#ifdef KINDI_NO_HALF8")


class _BuildLib(object):
    """Enough of the OpenCL program API to record the build options a caller passes."""

    def __init__(self):
        self.builds = []

    def clCreateProgramWithSource(self, _ctx, _n, _strings, _lengths, _code):
        return 5

    def clBuildProgram(self, _program, _n, _handles, options, _cb, _user):
        self.builds.append(options)
        return 0


def test_build_hands_the_attn_option_to_clbuildprogram():
    dev = intel_step._Device.__new__(intel_step._Device)
    dev.lib, dev.context, dev.handles = _BuildLib(), 1, (1,)
    dev.report = {"returncodes": {}}
    dev.programs = []
    assert dev._build("source", "k", options=b"-DKINDI_NO_HALF8=1") == 5
    dev._build("source", "k")                       # the default still passes no options
    assert dev.lib.builds == [b"-DKINDI_NO_HALF8=1", None]
    assert dev.programs == [5, 5]                   # one registration per build, never a duplicate


class _FailedBuildLib(_ClLib):
    """A program object that is created but does not build; `_ClLib` records the release."""

    def clCreateProgramWithSource(self, _ctx, _n, _strings, _lengths, code):
        code._obj.value = 0
        return 7

    def clBuildProgram(self, _program, _n, _handles, _options, _cb, _user):
        return -11                                   # CL_BUILD_PROGRAM_FAILURE

    def clGetProgramBuildInfo(self, *_args):
        return -30                                   # no log to read; the message still names the build


def test_a_program_that_fails_to_build_is_registered_before_release():
    """HIF-9: `clCreateProgramWithSource` succeeds, then `clBuildProgram` fails.

    `_setup` raises out of `_Device.__init__`, which calls `release()` and re-raises because the
    caller never receives the device. The program must already be in `self.programs` at that point,
    or the failed build leaks its program object on the driver. Pinned on the host, no GPU needed.
    """
    dev = intel_step._Device.__new__(intel_step._Device)
    dev.report = {"returncodes": {}}
    dev.lib, dev.handles, dev.device_handle = _FailedBuildLib(), (1,), 1
    dev.queue = dev.context = None
    dev.kernels, dev.buffers, dev.programs = [], [], []
    dev.enqueues, dev._released = 0, False
    with pytest.raises(ValueError, match="did not build"):
        dev._build("source", "rms_sum")
    assert dev.programs == [7]                       # registered before the build, so release sees it
    assert dev.release() == 1
    assert dev.lib.calls == ["clReleaseProgram"]
    assert dev.programs == []


def test_a_build_failure_during_setup_is_released_by_the_constructor():
    """The production cleanup path, not just its two units.

    `_Device.__init__` catches a failed `_setup`, calls `release()` and re-raises, because the caller
    never receives the half-built device. A `_setup` that reaches a failing `_build` must therefore
    leave the program registered for `release()` and no OpenCL object behind.
    """
    lib = _FailedBuildLib()

    class _Probe(intel_step._Device):
        def _setup(self, _loader, _opener, _device, _device_name):
            self.lib, self.handles, self.device_handle = lib, (1,), 1
            self.queue = self.context = None
            self._build("source", "rms_sum")

    with pytest.raises(ValueError, match="did not build"):
        _Probe(None, None, 0, None, {"returncodes": {}})
    assert lib.calls == ["clReleaseProgram"]


def test_the_device_initialises_its_counters_before_setup():
    """`_Device.__init__` must set its counters before `_setup` runs.

    `_setup` writes the zeroed convolution state through `write()`, which increments
    `self.enqueues`; the 2026-11-28 live gate died on that first write with
    `AttributeError: '_Device' object has no attribute 'enqueues'` because the assignment had been
    folded into the end of the `attn_options` comment. `_setup` is the device boundary here.
    """
    seen = {}

    class _Probe(intel_step._Device):
        def _setup(self, loader, opener, device, device_name):
            seen["enqueues"] = self.enqueues
            seen["attn_options"] = self.attn_options
            raise RuntimeError("stop before OpenCL")

    with pytest.raises(RuntimeError, match="stop before OpenCL"):
        _Probe(None, None, 0, None, lambda *a: None, attn_options=b"-DKINDI_NO_HALF8=1")
    assert seen == {"enqueues": 0, "attn_options": b"-DKINDI_NO_HALF8=1"}

def test_every_gemv_takes_the_phase_split(monkeypatch):
    """A split GEMV reduces its phases in one work-group; a one-phase GEMV writes out directly.

    The 2026-11-26 wiring launched `pack_gemv4` with parts=1, one work-item per four rows that
    walked all 40 phases of a 4096 x 5120 row itself: 2.310 ms against 0.470 ms at one part per
    phase. The split then needed a second reduce launch per matrix, and on the 27B that reduce
    alone measured 22.3 ms/token (2026-12-07 profile) because every matrix wrote rows x parts
    partials. The work-group kernel keeps the phase split but sums the parts in local memory,
    so one launch produces the finished row and the reduce enqueue is gone. This pins that
    structure, not a number: the phase split and the ascending part order are what keep the
    arithmetic equal to the old two-launch path.
    """
    shapes = {"wide": (17408, 5120), "thin": (1024, 128)}
    seen = {"gemv": []}
    launched = []

    class _Dev(object):
        lib, queue = object(), 77
        gemv, gemv_wg = object(), object()
        enqueues = 0

    def fake_set_gemv_args(_lib, _kernel, codes, scales, x, out, rows, cols, parts, coff, soff):
        seen["gemv"].append({"kernel": _kernel, "out": out, "rows": rows, "cols": cols,
                             "parts": parts, "coff": coff, "soff": soff})

    def fake_launch_2d(_lib, _queue, _kernel, dim0, dim1, _report, key):
        launched.append(("2d", key, dim0, dim1))

    def fake_launch_2d_local(_lib, _queue, _kernel, dim0, dim1, loc0, loc1, _report, key):
        launched.append(("2d-local", key, dim0, dim1, loc0, loc1))

    monkeypatch.setattr(intel_step, "_set_gemv_args", fake_set_gemv_args)
    monkeypatch.setattr(intel_step, "_launch_2d", fake_launch_2d)
    monkeypatch.setattr(intel_step, "_launch_2d_local", fake_launch_2d_local)

    step = intel_step.ArcStep.__new__(intel_step.ArcStep)
    step.dev = _Dev()
    step.report = {"returncodes": {}}
    step.xp = 1000
    step.bc = {name: {"rows": rows, "ne0": cols} for name, (rows, cols) in shapes.items()}
    step.scales = {name: 3000 + i for i, name in enumerate(shapes)}
    step._codes_args = lambda name: (4000 + list(shapes).index(name), 16)
    dev = step.dev

    assert step._gemv_queue("wide", 5000) == 17408
    assert seen["gemv"][-1]["parts"] == 28 and seen["gemv"][-1]["out"] == 5000
    assert seen["gemv"][-1]["kernel"] is dev.gemv_wg
    assert launched == [("2d-local", "clEnqueueGemv", 4352, 28, 8, 28)]

    seen["gemv"].clear(), launched.clear()
    assert step._gemv_queue("thin", 6000) == 1024
    # 128 columns is one phase: the GEMV writes the output row directly, no split
    assert seen["gemv"][-1]["parts"] == 1 and seen["gemv"][-1]["out"] == 6000
    assert seen["gemv"][-1]["kernel"] is dev.gemv
    assert launched == [("2d", "clEnqueueGemv", (1024 + 3) // 4, 1)]
    assert dev.enqueues == 2


def test_gemv_group_concatenates_row_blocks_into_one_launch(monkeypatch):
    """q/k/v (or qkv+gate, gate+up) share one folded input, so their row blocks concatenate.

    The host must still pass each tensor's own codes/scales/output, keep the cumulative block
    bounds, and enqueue exactly one launch; the device group kernel maps block to item from
    those bounds. This pins the wiring, not a GPU number.
    """
    shapes = {"q": (6144, 5120), "k": (1024, 5120), "v": (1024, 5120)}
    launched, built = [], []

    class _Dev(object):
        lib, queue = object(), 77
        gemv_program = object()
        enqueues = 0

        def cached_kernel(self, program, name, args):
            built.append((program, name, args))
            return object()

    def fake_launch_2d_local(_lib, _queue, _kernel, dim0, dim1, loc0, loc1, _report, key):
        launched.append((key, dim0, dim1, loc0, loc1))

    monkeypatch.setattr(intel_step, "_launch_2d_local", fake_launch_2d_local)
    step = intel_step.ArcStep.__new__(intel_step.ArcStep)
    step.dev = _Dev()
    step.report = {"returncodes": {}}
    step.xp = 1000
    step.trit_pack = 4
    step.bc = {name: {"rows": rows, "ne0": cols} for name, (rows, cols) in shapes.items()}
    step.scales = {name: 3000 + i for i, name in enumerate(shapes)}
    step._codes_args = lambda name: (4000 + list(shapes).index(name), 16)

    bufs, rows = step._gemv_group(list(shapes), [1, 2, 3])
    assert bufs == (1, 2, 3) and rows == [6144, 1024, 1024]
    assert launched == [("clEnqueueGemv", 2048, 28, 8, 28)]
    assert step.dev.enqueues == 1 and len(built) == 1
    program, name, args = built[0]
    assert program is step.dev.gemv_program and name == "pack_gemv4_group"
    assert [args[i].value for i in (3, 9, 15, 21)] == [6144, 1024, 1024, 0]
    assert [args[i].value for i in (24, 25, 26, 27, 28, 29, 30, 31)] == [
        3, 5120, 28, 1536, 1792, 2048, 2048, 1000]


def test_a_pack_code_file_must_match_its_declared_trit_width():
    """A 4-trit blob behind a 5-trit manifest has plausible offsets but wrong phase strides."""
    bc = {"a.weight": {"rows": 8, "ne0": 128, "bc_off": 0}}
    intel_step._validate_codes(bc, 8 * 26, 5)
    intel_step._validate_codes(bc, 8 * 32, 4)
    with pytest.raises(ValueError, match="needs 208"):
        intel_step._validate_codes(bc, 8 * 32, 5)
    with pytest.raises(ValueError, match="expected 4 or 5"):
        intel_step._validate_codes(bc, 8 * 26, 6)


def test_a_pack_whose_columns_are_not_whole_phases_is_refused():
    """The GEMV walks `cols >> 7` phases, so a tail column or a sub-phase width would be dropped

    silently: 200 columns would compute 128 of them, and 64 would compute nothing and leave the
    output buffer unwritten. Both give plausible but wrong logits, so the pack is refused at load
    with the tensor named (2026-11-29 audit).
    """
    ok = {"blk.0.ffn_down.weight": {"rows": 5120, "ne0": 17408, "bc_off": 0},
          "token_embd.weight": {"rows": 248320, "ne0": 128, "bc_off": 4000}}
    intel_step._validate_codes(ok, 9000)
    with pytest.raises(ValueError, match="blk.0.ffn_down.weight has ne0=200"):
        intel_step._validate_codes({"blk.0.ffn_down.weight": {"rows": 5120, "ne0": 200, "bc_off": 0}})
    with pytest.raises(ValueError, match="blk.0.ffn_down.weight has ne0=64"):
        intel_step._validate_codes({"blk.0.ffn_down.weight": {"rows": 5120, "ne0": 64, "bc_off": 0}})
    with pytest.raises(ValueError, match="rows=0"):
        intel_step._validate_codes({"blk.0.ffn_down.weight": {"rows": 0, "ne0": 128, "bc_off": 0}})
    # a code index that is not strictly increasing would hand a tensor its neighbour's bytes
    with pytest.raises(ValueError, match="strictly increasing"):
        intel_step._validate_codes({"a.weight": {"rows": 8, "ne0": 128, "bc_off": 512},
                                    "b.weight": {"rows": 8, "ne0": 128, "bc_off": 512}})
    # a byte offset past the end of bcodes.bin is a truncated pack, not a short read to absorb
    with pytest.raises(ValueError, match="truncated pack"):
        intel_step._validate_codes({"a.weight": {"rows": 8, "ne0": 128, "bc_off": 4096}}, 4096)


def test_the_render_says_the_logit_comparison_was_skipped():
    """A None diff is the argmax path's normal mode, not a NaN in the logits.

    The line used to print `max|dlogit| nan (nan rel)` for every step of a healthy argmax run,
    which reads exactly like a numerical failure in the model (2026-11-29 audit).
    """
    report = {"pack": {"dir": "pack"}, "ok": True, "ms_per_step": 233.7, "enqueues_per_step": 1959.0,
              "steps": [{"pos": 3, "tok": 31823, "ref_tok": 9624, "got_tok": 9624, "match": True,
                         "max_abs_diff": None, "max_rel_diff": None, "ms": 220.4, "enqueues": 1959},
                        {"pos": 4, "tok": 9624, "ref_tok": 198, "got_tok": 198, "match": True,
                         "max_abs_diff": 2.63e-04, "max_rel_diff": 1.1e-05, "ms": 219.1,
                         "enqueues": 1959}]}
    text = intel_step.render(report)
    assert "skipped (argmax: no logits row)" in text
    assert "nan" not in text                      # a real NaN still prints as nan, a skip does not
    assert "max|dlogit| 0.000263" in text          # the step that did compare keeps its number
    assert "tokens/s" in text
    assert "ms/step" not in text


def test_render_generate_reports_tokens_per_second_and_ttft():
    """The canonical Arc generation summary uses the reporting units, not ms/step."""
    report = {"pack": {"dir": "pack"}, "ok": True, "tokens": [11, 12], "ntokens": 8,
              "prefix": [1, 2],
              "decode_tok_s": 16.25, "ttft_s": 0.359, "enqueues_per_step": 645.0,
              "enqueues": 645, "device": None, "text": ""}
    text = intel_step.render_generate(report)
    assert "16.25 tokens/s" in text
    assert "TTFT 0.359 s" in text
    assert "ms/step" not in text


def test_resident_fusions_are_one_launch_each(monkeypatch):
    """The three resident pair fusions replace six small launches with three.

    This pins the dispatch, not a GPU: `norm_fold` replaces rms_sum+fold_sign,
    `silu_fold` replaces silu_mul+fold_sign, and `gdn_mix_fold` replaces
    gdn_mix+fold_sign.  The local sizes are pinned too: the norm kernel needs the
    two reduction arrays plus one Hadamard block and a scalar, and each elementwise
    kernel needs one Hadamard block.
    """
    launched, locals_seen = [], []

    class _Dev(object):
        lib, queue = object(), 77
        norm_fold, silu_fold, gdn_mix_fold = object(), object(), object()
        enqueues = 0

    def fake_launch(_lib, _queue, _kernel, total, local, _report, key):
        launched.append((key, total, local))

    def fake_local(_lib, _kernel, _index, nbytes):
        locals_seen.append(nbytes)

    monkeypatch.setattr(intel_step, "_launch", fake_launch)
    monkeypatch.setattr(intel_step, "_local_arg", fake_local)
    monkeypatch.setattr(intel_step, "_set_arg", lambda *a: None)

    step = intel_step.ArcStep.__new__(intel_step.ArcStep)
    step.dev = _Dev()
    step.report = {"returncodes": {}}
    step.use_fused = True
    step.D, step.HB, step.NFF = 5120, 1024, 17408
    step.NV, step.HK, step.NK = 48, 128, 16
    step.h, step.res, step.xn, step.xp = 1, 2, 3, 4
    step.ybuf, step.ybuf2, step.outn = 5, 6, 7
    step.norm_buf = {"w": 8}
    step.sign_buf = {5120: 9, 17408: 10, 6144: 11}

    step._norm_fold_resident("w", 100)
    step._silu_fold_resident(17408)
    step._gdn_mix_fold_resident(200, 6144)

    assert [x[0] for x in launched] == ["clEnqueueNormFold", "clEnqueueSiluFold",
                                       "clEnqueueGdnMixFold"]
    assert [x[1] for x in launched] == [256, 17 * 256, 6 * 256]
    # norm_fold keeps every Hadamard block of the vector resident, so all blocks share one
    # stage barrier; the old kernel held one block and serialized the rest.
    assert locals_seen == [1024, 1024, 5120 * 4, 4, 4096, 4096]
    assert step.dev.enqueues == 3

    # Every h element is written in the reduction phase and read after the
    # barrier in the block phase, so a block that is not a power of two cannot
    # define the stage walk and is refused rather than raced.
    step.D, step.HB = 2000, 1000
    with pytest.raises(ValueError, match="not a power of two"):
        step._norm_fold_fused("w")


def test_gdn_delta_batches_m_loads_without_changing_the_serial_sum():
    """Eight independent M loads per iteration, same i-ascending accumulation order.

    The delta loop is latency-bound: one lane owns one M column and every iteration
    waits on the previous global load to update `sk`.  Loading eight rows before the
    first add gives the compiler eight outstanding loads while `sk` still takes the
    rows in the exact order the host reference uses, so the result is unchanged.
    """
    src = intel_step.GATES_SOURCE
    body = src[src.index("inline void gdn_delta_cell"):src.index("__kernel void gdn_delta(")]
    assert "float m0 = M[mb]" in body
    assert "float m7 = M[mb + 7u * HK]" in body
    assert body.index("sk += m0 * e * ks[i];") < body.index("sk += m7 * e * ks[i + 7u];")
    assert "o += mm0 * qs[i];" in body and "o += mm7 * qs[i + 7u];" in body


def test_fused_kernels_are_only_compiled_under_the_fused_define():
    """The default build must not compile the resident pair kernels.

    Their sources are always loaded as strings, but each fused kernel sits inside
    `#ifdef KINDI_FUSED`; only a resident fused device adds `-DKINDI_FUSED=1`.
    This keeps the host/server path and the `intel-norm` probe from compiling
    local-memory kernels they never launch.
    """
    for src, names in ((intel_step.NORM_SOURCE, ("norm_fold",)),
                       (intel_step.GATES_SOURCE, ("silu_fold", "gdn_mix_fold"))):
        start = src.index("#ifdef KINDI_FUSED")
        end = src.index("#endif", start)
        for name in names:
            at = src.index("__kernel void " + name)
            assert start < at < end


def test_fused_build_options_are_added_only_for_fused_devices():
    """The device passes the define only when it was constructed for fused kernels."""
    dev = intel_step._Device.__new__(intel_step._Device)
    dev.fused = False
    assert dev._fused_options() is None
    assert dev._fused_options(b"-DKINDI_NO_HALF8=1") == b"-DKINDI_NO_HALF8=1"
    dev.fused = True
    assert dev._fused_options() == b"-DKINDI_FUSED=1"
    assert dev._fused_options(b"-DKINDI_NO_HALF8=1") == \
        b"-DKINDI_FUSED=1 -DKINDI_NO_HALF8=1"


@pytest.mark.skipif(os.environ.get("KINDI_INTEL_LIVE") != "1",
                    reason="needs an Intel GPU and the 2B pack")
def test_resident_live_matches_default(monkeypatch):
    """The opt-in resident path must produce the same tokens as the host-residual path.

    `KINDI_INTEL_RESIDENT=1` keeps h and the layer intermediates on the card, which removes
    the per-layer uploads and blocking reads.  It changes the arithmetic order in the GEMV
    reductions (the same phase split both paths use), so token identity against the default
    path is the gate; the measured speedup belongs on the benchmark page, not in this test.
    """
    pack = os.path.expanduser("~/.kindi/packs/bonsai-2b")
    if not os.path.isdir(pack):
        pytest.skip("no 2B pack")
    monkeypatch.delenv("KINDI_INTEL_RESIDENT", raising=False)
    base = intel_step.run_step(pack, None, 1, device_name="Arc")
    monkeypatch.setenv("KINDI_INTEL_RESIDENT", "1")
    resident = intel_step.run_step(pack, None, 1, device_name="Arc")
    assert base["ok"] and resident["ok"]
    assert resident.get("resident") is True
    assert resident.get("fused") is True
    assert [s["tok"] for s in base["steps"]] == [s["tok"] for s in resident["steps"]]
    assert [s["got_tok"] for s in base["steps"]] == [s["got_tok"] for s in resident["steps"]]


@pytest.mark.skipif(os.environ.get("KINDI_INTEL_LIVE") != "1",
                    reason="needs an Intel GPU and the 2B pack")
def test_resident_fused_live_matches_split(monkeypatch):
    """The fused resident pairs must be token-identical to the split pair path, and
    must launch fewer kernels.  This is the A/B switch `KINDI_INTEL_FUSE=0`."""
    pack = os.path.expanduser("~/.kindi/packs/bonsai-2b")
    if not os.path.isdir(pack):
        pytest.skip("no 2B pack")
    monkeypatch.setenv("KINDI_INTEL_RESIDENT", "1")
    monkeypatch.setenv("KINDI_INTEL_FUSE", "1")
    fused = intel_step.run_step(pack, None, 2, device_name="Arc")
    monkeypatch.setenv("KINDI_INTEL_FUSE", "0")
    split = intel_step.run_step(pack, None, 2, device_name="Arc")
    assert fused["ok"] and split["ok"]
    assert fused.get("fused") is True and split.get("fused") is False
    assert [s["tok"] for s in fused["steps"]] == [s["tok"] for s in split["steps"]]
    assert [s["got_tok"] for s in fused["steps"]] == [s["got_tok"] for s in split["steps"]]
    assert fused["enqueues_per_step"] < split["enqueues_per_step"]


@pytest.mark.parametrize("flag", ["KINDI_INTEL_GATES", "KINDI_INTEL_DELTA"])
def test_resident_refuses_a_host_gate_or_delta_fallback(monkeypatch, flag):
    """The resident loop always uses the device gates/delta, so a host A/B fallback is invalid."""
    monkeypatch.setenv("KINDI_INTEL_RESIDENT", "1")
    monkeypatch.setenv(flag, "0")
    with pytest.raises(ValueError, match="needs the device gates and delta rule"):
        intel_step.ArcStep("unused")


@pytest.mark.parametrize("value", ["0", "false", "off"])
def test_resident_refuses_explicit_host_attention(monkeypatch, value):
    """Resident decode has no host K/V; an explicit ATTN=0 must fail, not be ignored."""
    monkeypatch.setenv("KINDI_INTEL_RESIDENT", "1")
    monkeypatch.setenv("KINDI_INTEL_ATTN", value)
    with pytest.raises(ValueError, match="device attention path"):
        intel_step.ArcStep("unused")


@pytest.mark.skipif(os.environ.get("KINDI_INTEL_LIVE") != "1",
                    reason="needs an Intel GPU and the 27B pack")
def test_resident_27b_live_matches_default(monkeypatch):
    """The 27B resident path must match the host path for two teacher-forced steps.

    `KINDI_INTEL_ARGMAX=0` keeps the logits row, so this pins the dlogit band the
    evidence page quotes, not only the token ids.  The fused path is the default
    resident mode; the two steps cover the second layer's pending residual add.
    """
    pack = os.path.expanduser("~/.kindi/packs/bonsai-2.5-27b")
    if not os.path.isdir(pack):
        pytest.skip("no 27B pack")
    monkeypatch.setenv("KINDI_INTEL_ARGMAX", "0")
    monkeypatch.delenv("KINDI_INTEL_RESIDENT", raising=False)
    base = intel_step.run_step(pack, None, 2, device_name="Arc")
    monkeypatch.setenv("KINDI_INTEL_RESIDENT", "1")
    resident = intel_step.run_step(pack, None, 2, device_name="Arc")
    assert base["ok"] and resident["ok"]
    assert resident.get("fused") is True
    assert len(resident["steps"]) == 2
    assert [s["tok"] for s in base["steps"]] == [s["tok"] for s in resident["steps"]]
    assert [s["got_tok"] for s in base["steps"]] == [s["got_tok"] for s in resident["steps"]]
    assert all(s["max_abs_diff"] is not None and s["max_abs_diff"] < 1e-3
               for s in resident["steps"])


@pytest.mark.parametrize("name", ["bonsai-4b", "bonsai-9b"])
@pytest.mark.skipif(os.environ.get("KINDI_INTEL_LIVE") != "1",
                    reason="needs an Intel GPU and the 4B/9B packs")
def test_resident_4b_9b_live_matches_split(monkeypatch, name):
    """The wider packs' fused/split rows are token-identical on hardware.

    The 9B path is the 4,096-wide Hadamard block, the largest local-memory shape;
    the tracked `results.json` rows record the same 64-token check.
    """
    pack = os.path.expanduser("~/.kindi/packs/" + name)
    if not os.path.isdir(pack):
        pytest.skip("no %s pack" % name)
    monkeypatch.setenv("KINDI_INTEL_RESIDENT", "1")
    monkeypatch.setenv("KINDI_INTEL_FUSE", "1")
    fused = intel_step.run_step(pack, None, 2, device_name="Arc")
    monkeypatch.setenv("KINDI_INTEL_FUSE", "0")
    split = intel_step.run_step(pack, None, 2, device_name="Arc")
    assert fused["ok"] and split["ok"]
    assert fused.get("fused") is True and split.get("fused") is False
    assert [s["tok"] for s in fused["steps"]] == [s["tok"] for s in split["steps"]]
    assert [s["got_tok"] for s in fused["steps"]] == [s["got_tok"] for s in split["steps"]]
    assert fused["enqueues_per_step"] < split["enqueues_per_step"]


@pytest.mark.parametrize(("value", "default", "want"), [
    ("", False, False),
    ("0", True, False),
    ("false", True, False),
    ("no", True, False),
    ("off", True, False),
    ("1", False, True),
    ("true", False, True),
    (None, False, False),
    (None, True, True),
])
def test_env_on_normalizes_boolean_switches(monkeypatch, value, default, want):
    if value is None:
        monkeypatch.delenv("KINDI_TEST_SWITCH", raising=False)
    else:
        monkeypatch.setenv("KINDI_TEST_SWITCH", value)
    assert intel_step._env_on("KINDI_TEST_SWITCH", default) is want


def test_fused_delta_falls_back_to_a_real_l2_pass(monkeypatch):
    """A failed `gdn_delta_l2` creation must not run plain `gdn_delta` on unnormalized q/k.

    The fused kernel normally owns the L2 normalization.  If the driver cannot create it, the
    old fallback launched the plain delta directly and silently dropped the L2 pass, changing
    the layer's arithmetic.  The fallback now launches `l2norm_heads` first and then the plain
    delta, so the dependency is preserved even without the fused kernel.
    """
    launched = []

    class _Dev(object):
        lib, queue = object(), 77
        delta, l2norm, delta_l2, gates_program = object(), object(), object(), object()
        enqueues = 0

        def cached_kernel(self, program, name, args):
            return None

    step = intel_step.ArcStep.__new__(intel_step.ArcStep)
    step.dev = _Dev()
    step.report = {"returncodes": {}}
    step.cs, step.gb, step.gg, step.Mdev, step.outn = 10, 11, 12, 13, 14
    step.gate = {0: {"nw": 15}}
    step.NK, step.NV, step.HK = 2, 2, 128
    step._gdn_device = lambda il, p, CC, NV: ([1, 2], 3)

    monkeypatch.setattr(intel_step, "_set_arg", lambda *a: None)
    monkeypatch.setattr(intel_step, "_launch",
                        lambda lib, queue, kernel, total, local, report, key:
                        launched.append((key, kernel, total, local)))
    monkeypatch.setattr(intel_step, "_launch_2d_local",
                        lambda lib, queue, kernel, d0, d1, l0, l1, report, key:
                        launched.append((key, kernel, d0, d1, l0, l1)))

    bufs, rows = step._gdn_delta_launch(0, "blk.0.", 4, 2, 2, 128)
    assert bufs == [1, 2] and rows == 3
    assert [row[0] for row in launched] == ["clEnqueueL2Norm", "clEnqueueGdnDelta"]
    assert launched[0][1] is step.dev.l2norm and launched[1][1] is step.dev.delta
    assert step.dev.enqueues == 2


def test_fused_delta_is_one_launch_and_skips_the_l2_pass(monkeypatch):
    """The fused kernel owns the normalization, so the split L2 launch must be absent."""
    launched, built = [], []

    class _Dev(object):
        lib, queue = object(), 77
        delta, delta_l2, gates_program = object(), object(), object()
        enqueues = 0

        def cached_kernel(self, program, name, args):
            built.append(name)
            return self.delta_l2

    step = intel_step.ArcStep.__new__(intel_step.ArcStep)
    step.dev = _Dev()
    step.report = {"returncodes": {}}
    step.cs, step.gb, step.gg, step.Mdev, step.outn = 10, 11, 12, 13, 14
    step.gate = {0: {"nw": 15}}
    step.NK, step.NV, step.HK = 2, 2, 128
    step._gdn_device = lambda il, p, CC, NV: ([1, 2], 3)
    monkeypatch.setattr(intel_step, "_set_arg", lambda *a: None)
    monkeypatch.setattr(intel_step, "_launch_2d_local",
                        lambda lib, queue, kernel, d0, d1, l0, l1, report, key:
                        launched.append((key, kernel, d0, d1, l0, l1)))

    step._gdn_delta_launch(0, "blk.0.", 4, 2, 2, 128)
    assert built == ["gdn_delta_l2"]
    assert launched == [("clEnqueueGdnDelta", step.dev.delta_l2, 2, 128, 1, 128)]
    assert step.dev.enqueues == 1


def test_attention_uses_the_short_context_work_group_and_falls_back(monkeypatch):
    """n <= ATTN_WG_MAX takes one work-group per head; longer n keeps the old kernel."""
    launched, built = [], []

    class _Dev(object):
        lib, queue = object(), 77
        gates_program = object()
        qkrope, qkrope_wg = object(), object()
        attndec, attndec_wg = object(), object()
        enqueues = 0

        def cached_kernel(self, program, name, args):
            built.append(name)
            return object()

    step = intel_step.ArcStep.__new__(intel_step.ArcStep)
    step.dev = _Dev()
    step.report = {"returncodes": {}}
    step.Kdev, step.Vdev = 201, 202
    step.attn_layers, step.ctx = [3], 2048
    step.NKV, step.HD, step.NH = 2, 128, 4
    step.qnwk = {3: (101, 102)}
    step.qr, step.kro, step.cosall, step.sinall, step.res = 103, 104, 105, 106, 107
    monkeypatch.setattr(intel_step, "_set_arg", lambda *a: None)
    monkeypatch.setattr(intel_step, "_launch",
                        lambda lib, queue, kernel, total, local, report, key:
                        launched.append((key, total, local)))

    step._attn_device_resident(3, "blk.3.", 0, 4, 2, 128, 64, 2, (1, 2, 3))
    assert built == ["qk_norm_rope_wg", "attn_decode_wg"]
    assert launched == [("clEnqueueQkNormRope", (4 + 2) * 128, 128),
                        ("clEnqueueAttnDecode", 4 * 256, 256)]

    launched.clear(), built.clear()
    step._attn_device_resident(3, "blk.3.", intel_step.ATTN_WG_MAX, 4, 2, 128, 64, 2, (1, 2, 3))
    assert built == ["attn_decode"]
    assert launched == [("clEnqueueQkNormRope", (4 + 2) * 128, 128),
                        ("clEnqueueAttnDecode", 4, 1)]
