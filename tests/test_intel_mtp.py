# SPDX-License-Identifier: AGPL-3.0-only
"""The Arc MTP head (blk.64): extraction and the head forward, without a GPU.

The forward math is inherited from ``mtp_cpu.Head``, so these tests pin the wiring that a
subclass can still get wrong: the sidecar layout, the dequant, the embedding source, the
output projection plumbing and the draft chaining.  The live gate (needs the Arc, the 27B
packs and the ``-mtp`` GGUF) runs one real row on both heads and demands token identity.
"""
import ast
import inspect
import json
import os
import struct
import textwrap

import numpy as np
import pytest

from kindi import intel_mtp, mtp_cpu

DIMS = {"D": 32, "NFF": 64, "NH": 4, "NHKV": 1, "HD": 8, "RD": 8,
        "base": 10000.0, "block": 64}
# (rows, cols) per MATS key at the synthetic dims (cols is a multiple of 32, Q4_0's group)
SHAPES = {"fc": (32, 64), "q": (64, 32), "k": (8, 32), "v": (8, 32),
          "o": (32, 32), "gate": (64, 32), "up": (64, 32), "down": (32, 64)}


def _q4_raw(rows, cols, seed):
    rng = np.random.RandomState(seed)
    nb = cols // 32
    d = rng.uniform(0.005, 0.02, size=(rows, nb)).astype(np.float16)
    qs = rng.randint(0, 256, size=(rows, nb, 16)).astype(np.uint8)
    raw = np.empty((rows, nb, 18), dtype=np.uint8)
    raw[:, :, 0:2] = np.frombuffer(d.tobytes(), dtype=np.uint8).reshape(rows, nb, 2)
    raw[:, :, 2:] = qs
    return raw


def _synthetic_sidecar(path, seed=11):
    rng = np.random.RandomState(seed)
    out = {}
    for i, (key, (rows, cols)) in enumerate(SHAPES.items()):
        out["q4_" + key] = _q4_raw(rows, cols, seed + i)
    for _i, (_key, _sfx) in enumerate(mtp_cpu.NORMS):
        wide = 8 if _key in ("q_norm", "k_norm") else 32
        out["n_" + _key] = (0.5 + rng.rand(wide)).astype(np.float32)
    out["out_norm_w"] = (0.5 + rng.rand(32)).astype(np.float32)
    out["dims_json"] = np.array(json.dumps(DIMS))
    out["meta_json"] = np.array(json.dumps({"source": "synthetic", "block": 64}))
    np.savez(path, **out)
    return out


class _StubEng(object):
    """The output projection both heads share here: the folded vector's first rows."""
    head_name, ylog_n, head_off = "output.weight", 4, 0

    def gemv_rows(self, name, rows, x):
        assert name == "output.weight"
        v = np.asarray(x, dtype=np.float32).reshape(-1)
        return v[:int(rows[1])].copy()


def _cpu_head(raw, norms, eng, embed, signs=None, hb=8):
    m = object.__new__(mtp_cpu.Head)
    m.dims = dict(DIMS)
    m.w = {key: (raw["q4_" + key], SHAPES[key][0], SHAPES[key][1]) for key in SHAPES}
    m.n = dict(norms)
    m.out_w = norms["out_norm_w"]
    m.eng = eng
    m._embed = embed
    m.order, m.hidden, m.emb_mode = "eh", "raw", "raw"
    m.rope_off, m.seed_enabled, m.seed_last, m.last_u = 0, False, False, None
    m.signs = signs
    m.hb = hb
    m.W = 8
    m.K = np.zeros((8, DIMS["NHKV"], DIMS["HD"]), np.float32)
    m.V = np.zeros((8, DIMS["NHKV"], DIMS["HD"]), np.float32)
    m.kp = np.full(8, -(1 << 30), np.int64)
    m.stats = {"rows": 0, "drafts": 0}
    m.reset()
    return m


def test_sidecar_row_matches_cpu_head_row_on_synthetic_dims(tmp_path):
    """Same weights, same stub projector, same inputs: token and output vector identical."""
    sidecar = str(tmp_path / "mtp_blk64.npz")
    saved = _synthetic_sidecar(sidecar)
    rng = np.random.RandomState(21)
    signs = np.where(rng.rand(DIMS["D"]) < 0.5, -1.0, 1.0).astype(np.float32)
    emb = (rng.randn(DIMS["D"]) * 0.2).astype(np.float32)
    hin = (rng.randn(DIMS["D"]) * 0.2).astype(np.float32)
    eng = _StubEng()
    norms = {key: saved["n_" + key] for key, _s in mtp_cpu.NORMS}
    norms["out_norm_w"] = saved["out_norm_w"]
    intel = intel_mtp.Head(sidecar, eng, lambda t: emb, signs, 8, k=3)
    cpu_head = _cpu_head(saved, norms, eng, lambda t: emb, signs=signs, hb=8)
    itok, iout = intel.row(emb, hin, 0)
    mtok, mout = cpu_head.row(emb, hin, 0)
    assert itok == mtok
    # the C q4_gemv and numpy W@x sum in a different order: same band the tree
    # already pins (test_q4_gemv_matches_the_dequantised_matrix, atol=1e-5)
    np.testing.assert_allclose(iout, mout, rtol=1e-6, atol=1e-5)
    # chained rows (the draft path) stay identical too
    idrafts = intel.draft([5, 6], hin, k=3)
    mdrafts = cpu_head.draft([5, 6], hin, k=3)
    assert idrafts == mdrafts
    assert intel.stats["rows"] == cpu_head.stats["rows"]


def test_check_sidecar_accepts_the_synthetic_file(tmp_path):
    sidecar = str(tmp_path / "mtp_blk64.npz")
    _synthetic_sidecar(sidecar)
    intel_mtp.check_sidecar(sidecar)      # no .sha256 file: structural check only


def test_check_sidecar_refuses_wrong_arrays_dtype_and_hash(tmp_path):
    sidecar = str(tmp_path / "mtp_blk64.npz")
    saved = _synthetic_sidecar(sidecar)
    with np.load(sidecar) as z:
        out = {k: np.array(z[k]) for k in z.files}
    del out["q4_fc"]
    np.savez(str(tmp_path / "short.npz"), **out)
    with pytest.raises(ValueError):
        intel_mtp.check_sidecar(str(tmp_path / "short.npz"))
    out["q4_fc"] = np.array(saved["q4_fc"]).astype(np.float32)
    np.savez(str(tmp_path / "baddtype.npz"), **out)
    with pytest.raises(ValueError):
        intel_mtp.check_sidecar(str(tmp_path / "baddtype.npz"))
    import hashlib as _hashlib
    with open(sidecar, "rb") as f:
        digest = _hashlib.sha256(f.read()).hexdigest()
    with open(sidecar + ".sha256", "w", encoding="ascii") as f:
        f.write("0" * 64 + "  mtp_blk64.npz\n")
    with pytest.raises(ValueError):
        intel_mtp.check_sidecar(sidecar)
    with open(sidecar + ".sha256", "w", encoding="ascii") as f:
        f.write(digest + "  mtp_blk64.npz\n")
    intel_mtp.check_sidecar(sidecar)      # matching hash passes


def test_check_sidecar_refuses_an_empty_hash_file(tmp_path):
    """A zero-byte .sha256 (an interrupted extractor run) used to raise IndexError from
    `f.read().split()[0]`; it must be the same ValueError as any other bad sidecar."""
    sidecar = str(tmp_path / "mtp_blk64.npz")
    _synthetic_sidecar(sidecar)
    with open(sidecar + ".sha256", "w", encoding="ascii") as f:
        f.write("")
    with pytest.raises(ValueError, match="empty"):
        intel_mtp.check_sidecar(sidecar)
    with open(sidecar + ".sha256", "w", encoding="ascii") as f:
        f.write("   \n")
    with pytest.raises(ValueError, match="empty"):
        intel_mtp.check_sidecar(sidecar)


def test_i8_from_sidecar_verifies_the_file(tmp_path):
    sidecar = str(tmp_path / "mtp_blk64.npz")
    _synthetic_sidecar(sidecar)
    with np.load(sidecar) as z:
        out = {k: np.array(z[k]) for k in z.files}
    del out["meta_json"]
    np.savez(str(tmp_path / "nometa.npz"), **out)
    eng = _StubEng()
    with pytest.raises(ValueError):
        intel_mtp.I8Head.from_sidecar(str(tmp_path / "nometa.npz"), eng, lambda t: 0,
                                      np.zeros(32, np.float32), 8, log=lambda *a: None)


def test_extract_refuses_a_gguf_without_the_head(tmp_path):
    """A valid GGUF with no ``eh_proj`` reaches the no-head refusal instead of an OSError."""
    gguf = _synthetic_mtp_gguf(tmp_path / "nohead.gguf", include_head=False)
    with pytest.raises(ValueError, match="carries no MTP head"):
        intel_mtp.extract_blk64(gguf, str(tmp_path / "out.npz"), log=lambda *a: None)


def _gguf():
    p = os.path.expanduser("~/.kindi/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf")
    return p if os.path.isfile(p) else None


def _synthetic_mtp_gguf(path, include_head=True):
    """A tiny valid GGUF carrying the blk.64 head tensors at the synthetic dims.

    The real extraction test needs the 27B ``-mtp`` file, which CI does not have; this keeps
    ``extract_blk64`` reachable there instead of skipping its whole 60-line body. With
    ``include_head=False`` the ``eh_proj`` tensor is omitted, so ``find_block`` sees no head.
    """
    kv = [
        (b"qwen35.embedding_length", 4, struct.pack("<I", DIMS["D"])),
        (b"qwen35.feed_forward_length", 4, struct.pack("<I", DIMS["NFF"])),
        (b"qwen35.attention.head_count", 4, struct.pack("<I", DIMS["NH"])),
        (b"qwen35.attention.head_count_kv", 4, struct.pack("<I", DIMS["NHKV"])),
        (b"qwen35.attention.key_length", 4, struct.pack("<I", DIMS["HD"])),
        (b"qwen35.rope.dimension_count", 4, struct.pack("<I", DIMS["RD"])),
        (b"qwen35.rope.freq_base", 6, struct.pack("<f", DIMS["base"])),
    ]
    tensors = []
    for i, (key, suffix) in enumerate(mtp_cpu.MATS):
        if not include_head and suffix == "nextn.eh_proj.weight":
            continue
        rows, cols = SHAPES[key]
        tensors.append(((b"blk.64." + suffix.encode()), [cols, rows], mtp_cpu.Q4_0,
                        _q4_raw(rows, cols, 30 + i).tobytes()))
    for key, suffix in mtp_cpu.NORMS:
        wide = 8 if key in ("q_norm", "k_norm") else 32
        vals = np.arange(wide, dtype=np.float32) + 0.5
        tensors.append(((b"blk.64." + suffix.encode()), [wide], 0, vals.tobytes()))
    vals = np.arange(DIMS["D"], dtype=np.float32) + 0.25
    tensors.append((b"output_norm.weight", [DIMS["D"]], 0, vals.tobytes()))

    def header(offsets):
        out = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)))
        for name, ty, payload in kv:
            out += struct.pack("<Q", len(name)) + name + struct.pack("<I", ty) + payload
        for (name, ne, ty, _blob), off in zip(tensors, offsets, strict=False):
            out += struct.pack("<Q", len(name)) + name + struct.pack("<I", len(ne))
            out += b"".join(struct.pack("<Q", n) for n in ne)
            out += struct.pack("<I", ty) + struct.pack("<Q", off)
        return bytes(out)

    offsets, at = [], 0
    for _name, _ne, _ty, blob in tensors:
        at = (at + 31) // 32 * 32
        offsets.append(at)
        at += len(blob)
    head = header(offsets)
    data_start = (len(head) + 31) // 32 * 32
    with open(path, "wb") as f:
        f.write(head)
        f.write(b"\0" * (data_start - len(head)))
        for (_name, _ne, _ty, blob), off in zip(tensors, offsets, strict=False):
            f.seek(data_start + off)
            f.write(blob)
    return str(path)


def test_extract_blk64_reads_a_synthetic_gguf(tmp_path):
    """The extraction path must not depend on the 27B file: a tiny GGUF with the head's 16
    tensors (15 head tensors plus output_norm) pins the parser, the Q4_0/F32 checks, the dims
    and the written sidecar."""
    gguf = _synthetic_mtp_gguf(tmp_path / "mtp.gguf")
    out = tmp_path / "mtp_blk64.npz"
    assert intel_mtp.extract_blk64(gguf, str(out), log=lambda *a: None) == str(out)
    with np.load(str(out)) as z:
        for key, (rows, cols) in SHAPES.items():
            assert z["q4_" + key].shape == (rows, cols // 32, 18), key
        assert json.loads(str(z["dims_json"])) == DIMS
        assert int(z["n_q_norm"].size) == 8 and int(z["n_e_norm"].size) == 32
        assert np.array_equal(z["n_e_norm"], np.arange(32, dtype=np.float32) + 0.5)
        assert np.array_equal(z["out_norm_w"], np.arange(DIMS["D"], dtype=np.float32) + 0.25)
        assert json.loads(str(z["meta_json"]))["block"] == 64


def test_extract_blk64_names_shapes_and_norms():
    """The sidecar holds exactly the manifest's 15 tensors at the documented shapes."""
    gguf = _gguf()
    if gguf is None:
        pytest.skip("no -mtp GGUF on this host")
    import tempfile

    from kindi.gguf import GGUF
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "mtp_blk64.npz")
        intel_mtp.extract_blk64(gguf, out, log=lambda *a: None)
        with np.load(out) as z:
            man = json.load(open(os.path.expanduser("~/.kindi/packs/bonsai-2.5-27b-mtp/kindi_pack.json"),
                                 encoding="utf-8"))
            assert sorted(man["mtp_head"]["tensors"]) == sorted(
                ["blk.64." + s for _k, s in mtp_cpu.MATS] + ["blk.64." + s for _k, s in mtp_cpu.NORMS])
            # documented shapes (docs/MTP.md): q 5120x12288, k/v 5120x1024, o 6144x5120,
            # gate/up 5120x17408, down 17408x5120, eh 10240x5120, norms as listed
            want_rc = {"fc": (5120, 10240), "q": (12288, 5120), "k": (1024, 5120), "v": (1024, 5120),
                       "o": (5120, 6144), "gate": (17408, 5120), "up": (17408, 5120),
                       "down": (5120, 17408)}
            for key, (rows, cols) in want_rc.items():
                raw = z["q4_" + key]
                assert raw.shape == (rows, cols // 32, 18), key
                assert raw.dtype == np.uint8
            norms = {key: np.asarray(z["n_" + key], dtype=np.float32) for key, _s in mtp_cpu.NORMS}
        g = GGUF(gguf)
        by = {t[0]: t for t in g.tensors}
        for key, sfx in mtp_cpu.NORMS:
            assert np.array_equal(norms[key], _gguf_f32(g, gguf, by["blk.64." + sfx])), key


def _gguf_f32(g, gguf_path, rec):
    ne, off = rec[1], rec[3]
    with open(gguf_path, "rb") as f:
        f.seek(int(g.data_start) + int(off))
        return np.frombuffer(f.read(4 * int(ne[0])), dtype=np.float32).copy()


@pytest.mark.skipif(os.environ.get("KINDI_INTEL_LIVE") != "1",
                    reason="needs the Arc, the 27B -mtp pack and its GGUF")
def test_head_row_is_token_identical_on_real_weights():
    """One real row on both heads: embedding, output vector and draft token identical.

    The trunk residual comes from the Arc itself (``ArcStep.step(head=False)`` on the
    -mtp pack); the CPU head projects through the host ternary reference while the Arc
    head projects through the device fold + head GEMV, so a shared token checks the
    whole chain including the two embedding decoders and the two projections.
    """
    from kindi import intel_step, intel_ternary
    gguf = _gguf()
    pack = os.path.expanduser("~/.kindi/packs/bonsai-2.5-27b-mtp")
    if gguf is None or not os.path.isdir(pack):
        pytest.skip("no -mtp GGUF/pack on this host")
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        sidecar = os.path.join(tmp, "mtp_blk64.npz")
        intel_mtp.extract_blk64(gguf, sidecar, log=lambda *a: None)
        runner = intel_step.ArcStep(pack, device_name="Arc")
        try:
            t0, t1 = 220, 16
            h = runner.step(t0, 0, head=False)
            iemb = runner._mtp_embed(t1)
            from kindi import intel_layer
            bc = runner.bc["token_embd.weight"]
            assert np.array_equal(iemb, intel_layer._row(runner.bcodes, runner.dpm16, bc, t1))

            class Eng(object):
                head_name, ylog_n, head_off = runner.head, runner.vocab, 0

                def gemv_rows(self, name, rows, x):
                    lo, hi = int(rows[0]), int(rows[1])
                    e = runner.bc[name]
                    r, c = int(e["rows"]), int(e["ne0"])
                    codes = np.asarray(
                        runner.bcodes[int(e["bc_off"]):int(e["bc_off"]) + r * c // 4],
                        dtype=np.uint8)
                    begin = int(e["dpm_off"]) // 2
                    dpm = np.asarray(
                        runner.dpm16[begin:begin + r * (c // 128)]).reshape(c // 128, r)
                    return intel_ternary.reference(
                        codes, dpm, np.ascontiguousarray(x, dtype=np.float32),
                        r, c)[lo:hi].copy()

            eng = Eng()
            ihead = intel_mtp.Head(sidecar, runner._mtp_eng(), runner._mtp_embed,
                                   runner.signs[runner.D], runner.HB, k=1)
            # the CPU head's embedding must be the same raw row the Arc side decodes
            mhead = mtp_cpu.Head(gguf, _MtpEngShim(eng, pack), k=1)
            memb = mhead._embed(t1)
            np.testing.assert_allclose(iemb, memb, rtol=1e-6, atol=1e-6)
            itok, iout = ihead.row(iemb, h, 0)
            mtok, mout = mhead.row(memb, h, 0)
            np.testing.assert_allclose(iout, mout, rtol=1e-5, atol=1e-4)
            assert itok == mtok
            assert np.isfinite(iout).all()
        finally:
            runner.close()


def _i8_pair(tmp_path, seed=21, k=3):
    """A synthetic sidecar with its f32 Head and int8 I8Head on the same stub."""
    sidecar = str(tmp_path / ("mtp_blk64_%d.npz" % seed))
    saved = _synthetic_sidecar(sidecar, seed=seed)
    rng = np.random.RandomState(seed)
    signs = np.where(rng.rand(DIMS["D"]) < 0.5, -1.0, 1.0).astype(np.float32)
    emb = (rng.randn(DIMS["D"]) * 0.2).astype(np.float32)
    hin = (rng.randn(DIMS["D"]) * 0.2).astype(np.float32)
    eng = _StubEng()
    f32h = intel_mtp.Head(sidecar, eng, lambda t: emb, signs, 8, k=k,
                           log=lambda *a: None)
    i8h = intel_mtp.I8Head.from_sidecar(sidecar, eng, lambda t: emb, signs, 8, k=k,
                                        log=lambda *a: None)
    return saved, f32h, i8h, emb, hin


def test_open_head_defaults_to_q40_and_follows_the_env(tmp_path, monkeypatch):
    """D1 keep-both: one sidecar, one call site, and KINDI_MTP_MODE picks the resident form.

    The default must stay the f32 path (the int8 one is tolerance-only until the live gate),
    and building the i8 head must not touch the stored file.
    """
    sidecar = str(tmp_path / "mtp_blk64_mode.npz")
    _synthetic_sidecar(sidecar, seed=5)
    with open(sidecar, "rb") as f:
        before = f.read()
    rng = np.random.RandomState(5)
    signs = np.where(rng.rand(DIMS["D"]) < 0.5, -1.0, 1.0).astype(np.float32)
    emb = (rng.randn(DIMS["D"]) * 0.2).astype(np.float32)
    eng = _StubEng()
    monkeypatch.delenv(intel_mtp.MTP_MODE_ENV, raising=False)
    assert intel_mtp.mtp_mode() == "q40"
    head = intel_mtp.open_head(sidecar, eng, lambda t: emb, signs, 8, k=2, log=lambda *a: None)
    assert type(head) is intel_mtp.Head
    monkeypatch.setenv(intel_mtp.MTP_MODE_ENV, "i8")
    i8 = intel_mtp.open_head(sidecar, eng, lambda t: emb, signs, 8, k=2, log=lambda *a: None)
    assert isinstance(i8, intel_mtp.I8Head)
    with open(sidecar, "rb") as f:
        assert f.read() == before, "the stored sidecar is the Q4_0 file in both modes"
    monkeypatch.setenv(intel_mtp.MTP_MODE_ENV, "int8")
    with pytest.raises(SystemExit):
        intel_mtp.mtp_mode()
    assert intel_mtp.open_head(sidecar, eng, lambda t: emb, signs, 8, k=2, log=lambda *a: None,
                               mode_name="q40").__class__ is intel_mtp.Head


def test_requant_stays_within_half_lsb(tmp_path):
    """Per weight, the int8 round-trip error never exceeds half its row's step."""
    saved, _f32h, _i8h, _emb, _hin = _i8_pair(tmp_path)
    for key, (rows, cols) in SHAPES.items():
        raw = np.array(saved["q4_" + key])
        w = mtp_cpu.q4_dequant(raw, rows, cols).astype(np.float64)
        codes, scales = intel_mtp.requant_int8(raw, rows, cols)
        assert codes.dtype == np.int8 and scales.dtype == np.float32
        assert codes.min() >= -127 and codes.max() <= 127
        err = np.abs(codes.astype(np.float64) * scales[:, None].astype(np.float64) - w)
        # slack 1e-7: the returned scales are f32, and their own rounding moves
        # the reconstruction by up to ~127 ulps of the scale (~8e-9 here).
        bound = np.broadcast_to(scales[:, None].astype(np.float64) / 2 + 1e-7, err.shape)
        np.testing.assert_array_less(err, bound)


def test_i8_head_matches_f32_head_within_requant_band(tmp_path):
    """Same sidecar, same stub, same inputs: the int8 row lands in the measured band.

    The band (atol 0.05 on D=32 synthetic dims) is ~6x the observed 8.6e-3 max: the
    requant is lossy by construction, so this path carries tolerance, never the f32
    Head's token-identity gate.  The draft list agrees on this input, documented as
    the common case, not a promise.
    """
    _saved, f32h, i8h, emb, hin = _i8_pair(tmp_path)
    itok, iout = i8h.row(emb, hin, 0)
    ftok, fout = f32h.row(emb, hin, 0)
    assert itok == ftok
    np.testing.assert_allclose(iout, fout, rtol=0.5, atol=0.05)
    assert i8h.draft([5, 6], hin, k=3) == f32h.draft([5, 6], hin, k=3)
    assert i8h.stats["rows"] == f32h.stats["rows"]
    i8bytes = sum(v.nbytes for v in i8h.codes.values())
    i8bytes += sum(v.nbytes for v in i8h.scales.values())
    assert i8bytes * 3 < sum(v.nbytes for v in f32h.f32.values())


def _upstream_layout_npz(path, i8h, meta_extra=None):
    out = {}
    for key in i8h.codes:
        out[key + ".w"], out[key + ".s"] = i8h.codes[key], i8h.scales[key]
    for key in i8h.n:
        out[key] = i8h.n[key]
    meta = {"D": 32, "NH": 4, "NHKV": 1, "HD": 8, "NFF": 64,
            "rope_dim": 8, "rope_theta": 10000.0}
    meta.update(meta_extra or {})
    out["meta"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
    np.savez(path, **out)


def test_upstream_layout_roundtrip_and_from_upstream_identity(tmp_path):
    """The loader reads the upstream layout byte-exact, and from_upstream == from_sidecar."""
    _saved, f32h, i8h, emb, hin = _i8_pair(tmp_path)
    path = str(tmp_path / "head_up.npz")
    _upstream_layout_npz(path, i8h)
    head = intel_mtp.load_upstream_head(path)
    for key in i8h.codes:
        np.testing.assert_array_equal(head["codes"][key], i8h.codes[key])
        np.testing.assert_array_equal(head["scales"][key], i8h.scales[key])
    for key in i8h.n:
        np.testing.assert_array_equal(head["norms"][key], i8h.n[key])
    eng = _StubEng()
    rng = np.random.RandomState(21)
    signs = np.where(rng.rand(DIMS["D"]) < 0.5, -1.0, 1.0).astype(np.float32)
    uh = intel_mtp.I8Head.from_upstream(path, i8h.out_w, eng, lambda t: emb, signs, 8,
                                        k=3, log=lambda *a: None)
    utok, uout = uh.row(emb, hin, 0)
    itok, iout = i8h.row(emb, hin, 0)
    assert utok == itok
    np.testing.assert_array_equal(uout, iout)


def test_load_upstream_head_refuses_a_non_head_file(tmp_path):
    path = str(tmp_path / "nope.npz")
    np.savez(path, a=np.zeros(3, dtype=np.int8))
    with pytest.raises(ValueError):
        intel_mtp.load_upstream_head(path)
    path2 = str(tmp_path / "baddtype.npz")
    out = {"meta": np.frombuffer(b"{}", dtype=np.uint8)}
    for key, _sfx in mtp_cpu.MATS:
        out[key + ".w"] = np.zeros((4, 32), dtype=np.float32)
        out[key + ".s"] = np.zeros(4, dtype=np.float32)
    for key, _sfx in mtp_cpu.NORMS:
        out[key] = np.zeros(32, dtype=np.float32)
    np.savez(path2, **out)
    with pytest.raises(ValueError):
        intel_mtp.load_upstream_head(path2)


def test_from_upstream_refuses_a_foreign_checkpoint(tmp_path):
    _saved, _f32h, i8h, emb, _hin = _i8_pair(tmp_path)
    path = str(tmp_path / "head_foreign.npz")
    _upstream_layout_npz(path, i8h, {"base_sha256": "0" * 64})
    eng = _StubEng()
    eng.man = {"source_sha256": "1" * 64}
    rng = np.random.RandomState(21)
    signs = np.where(rng.rand(DIMS["D"]) < 0.5, -1.0, 1.0).astype(np.float32)
    with pytest.raises(ValueError):
        intel_mtp.I8Head.from_upstream(path, i8h.out_w, eng, lambda t: emb, signs, 8,
                                       log=lambda *a: None)


class _MtpEngShim(object):
    """mtp_cpu.Head only needs pack/HB/signs at init plus the projector at row time."""

    def __init__(self, eng, pack):
        self._eng, self.pack, self.HB = eng, pack, 1024
        self.head_name, self.ylog_n, self.head_off = eng.head_name, eng.ylog_n, eng.head_off

    def gemv_rows(self, name, rows, x):
        return self._eng.gemv_rows(name, rows, x)

def _arc_step(pack_dir, eng, embed, signs, residual):
    """The Arc step's draft path with the two hardware boundaries faked - the trunk residual and the
    output projection. The sidecar on disk, which is what this test is about, is real."""
    from kindi import intel_step
    step = intel_step.ArcStep.__new__(intel_step.ArcStep)
    step.pack_dir = str(pack_dir)
    step.D, step.HB = DIMS["D"], 8
    step.signs = {DIMS["D"]: signs}
    step._mtp_eng = lambda: eng
    step._mtp_embed = embed                    # the callable itself, as ArcStep's method is
    step.step = lambda tok, pos, head=True: residual
    return step


def test_mtp_draft_reads_the_sidecar_that_is_on_disk(tmp_path):
    """Requirement: drafts come from the pack's sidecar file, so regenerating it changes the drafts.

    `tools/mtp_arc_extract.py` rewrites `mtp_blk64.npz` in place (same shapes, new weights), and the
    draft path caches the head it builds. The externally visible rule: while the file is unchanged
    the drafts are stable, and after it is regenerated the drafts are exactly what a head built from
    the new file produces. Before 2026-11-28 the cache keyed on the draft length alone, so the second
    half of this test returned the old head's token.
    """
    sidecar = str(tmp_path / intel_mtp.SIDECAR)
    _synthetic_sidecar(sidecar, seed=11)
    rng = np.random.RandomState(5)
    signs = np.where(rng.rand(DIMS["D"]) < 0.5, -1.0, 1.0).astype(np.float32)
    emb = (rng.randn(DIMS["D"]) * 0.2).astype(np.float32)
    residual = (rng.randn(DIMS["D"]) * 0.2).astype(np.float32)
    eng = _StubEng()
    step = _arc_step(tmp_path, eng, lambda t: emb, signs, residual)
    prefix = [7, 9]

    first = step.mtp_draft(prefix, 1, k=1)
    assert first == step.mtp_draft(prefix, 1, k=1), "the same file must give the same draft"
    assert first == intel_mtp.Head(sidecar, eng, lambda t: emb, signs, 8, k=1).draft(prefix, residual, 1)

    _synthetic_sidecar(sidecar, seed=12)                     # regenerated in place: same shapes, new weights
    after = step.mtp_draft(prefix, 1, k=1)
    fresh = intel_mtp.Head(sidecar, eng, lambda t: emb, signs, 8, k=1).draft(prefix, residual, 1)
    assert fresh != first, "the two synthetic heads drafted the same token; pick other seeds"
    assert after == fresh, "the draft did not follow the regenerated sidecar"


def _base_head_reads():
    """Every ``self.<name>`` the base ``mtp_cpu.Head`` reads (load context), from its source."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(mtp_cpu)))
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "Head":
            for sub in ast.walk(node):
                if (isinstance(sub, ast.Attribute) and isinstance(sub.ctx, ast.Load)
                        and isinstance(sub.value, ast.Name) and sub.value.id == "self"):
                    out.add(sub.attr)
    return out


# the base class's GGUF-only state: a file offset, the raw embedding table and its cache. The
# sidecar head carries no GGUF and replaces `_embed`, so it has no use for them.
GGUF_ONLY = {"data0", "_emb", "_emb_cache"}


def test_both_constructors_set_the_same_shared_state(tmp_path):
    """N3: from_arrays must not keep a second hand-written copy of Head.__init__'s fields.

    Only the resident weight form differs between the two heads (`f32` vs `codes`/`scales`); the
    decode mode, window buffers, counters, dims/k/W and the projection plumbing are shared state
    that both constructors take from `Head._init_state`. A field added to one and not the other is
    not a construction error - the inherited row math raises AttributeError for it on the device -
    so compare what the base class reads against what each constructor actually sets.
    """
    _saved, f32h, i8h, _emb, _hin = _i8_pair(tmp_path)
    # class attributes (row, reset, _gemv, ...) are on the class, not the instance: only instance state
    # set by a constructor has to appear in `vars()`
    required = _base_head_reads() - GGUF_ONLY - set(dir(mtp_cpu.Head))
    assert _base_head_reads() - required - set(dir(mtp_cpu.Head)) == GGUF_ONLY,         "the base grew a read the sidecar head lacks"
    assert {"dims", "k", "W", "rope_off", "hb", "K", "V", "kp"} <= required, "the scan missed row()"
    for head in (f32h, i8h):
        missing = sorted(required - set(vars(head)))
        assert not missing, (type(head).__name__, missing)
    assert set(vars(f32h)) - set(vars(i8h)) == {"f32"}
    assert set(vars(i8h)) - set(vars(f32h)) == {"codes", "scales"}
    for name in set(vars(f32h)) & set(vars(i8h)):
        a, b = getattr(f32h, name), getattr(i8h, name)
        assert type(a) is type(b), name
        if hasattr(a, "__len__") and not isinstance(a, (dict, str)):
            assert len(a) == len(b), name
    assert f32h.dims == i8h.dims and (f32h.k, f32h.W) == (i8h.k, i8h.W)
    assert f32h.K.shape == i8h.K.shape and f32h.kp.dtype == i8h.kp.dtype
    assert f32h.stats == i8h.stats == {"rows": 0, "drafts": 0}


def test_the_i8_gemv_local_size_is_read_from_its_kernel():
    """The kernel's `part[256]` and 128-strided tree are only correct at local size 256; the host size used to
    live in a comment, so a launch with any other size would quietly compute a wrong answer."""
    assert intel_mtp.I8GEMV_LOCAL == 256
    assert "__local float part[%d]" % intel_mtp.I8GEMV_LOCAL in intel_mtp.I8GEMV_SRC
    assert "get_local_size(0) != %d" % intel_mtp.I8GEMV_LOCAL in intel_mtp.I8GEMV_SRC
