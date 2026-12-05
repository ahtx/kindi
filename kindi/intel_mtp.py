# SPDX-License-Identifier: AGPL-3.0-only
"""The Bonsai 2.5 MTP head (blk.64) for the Arc path: extraction plus the head forward.

Prism ships the 27B draft head in the same file as the model: one Qwen3.5 decoder block
(``blk.64``: gated attention with q/k norms and a 17,408-wide FFN, stored Q4_0) plus the four
``nextn`` tensors that turn it into a multi-token-prediction head.  ``kindi convert`` leaves
the block out of the pack and records its names under ``mtp_head`` in ``kindi_pack.json``.

This module is the two missing pieces before any drafting on the Arc, and deliberately no
more:

- :func:`extract_blk64` copies the 15 tensors out of the ``-mtp`` GGUF into one sidecar file
  (``mtp_blk64.npz`` next to the pack): the eight Q4_0 matrices as raw blocks plus the seven
  f32 norms, the output norm and the dims.  The Arc has no Q4_0 kernel, so the sidecar keeps
  the bytes and the forward dequantizes once at load; nothing here converts the head into a
  model layer.
- :class:`Head` runs the head forward in host numpy.  It subclasses ``mtp_cpu.Head`` so the
  row math is the same code, not a transcription: the risk this pins is the wiring (shapes,
  the dequant, the embedding source, the output projection), which is what the twin test
  checks.  The trunk residual and the embedding row come from the Arc side (host vectors —
  the residual stream already lives on the host in ``intel_step``); the output projection is
  an injected ``eng``-shaped stub, so the same head runs against the device GEMV, the host
  ternary reference, or a test double.

What this is not: there is no T-token verify loop here (the Arc GEMV path measures verify
at ~= T single steps, so a loop would not pay), no drafting on any serving path, and no
speed claim.  The gate is greedy token identity against ``mtp_cpu.Head`` on the same inputs.
"""

import hashlib
import json
import os
import re

import numpy as np

from . import mtp_cpu, mtp_heads
from .gguf import GGUF

F32 = np.float32

SIDECAR = "mtp_blk64.npz"


def find_block(gguf_path):
    """The head block number of a ``-mtp`` GGUF (``64``), or None without the head."""
    g = GGUF(gguf_path)
    by = {t[0]: t for t in g.tensors}
    for name in by:
        if name.endswith(".nextn.eh_proj.weight"):
            return int(name.split(".")[1])
    return None


def extract_blk64(gguf_path, out_path, log=print):
    """Copy blk.64 out of the ``-mtp`` GGUF into an Arc-usable sidecar file.

    The eight Q4_0 matrices go in as raw blocks (dequantized once at load, since the Arc
    has no Q4_0 kernel); the seven f32 norms, the output norm and the dims go in as they
    are.  Returns the sidecar path.  Refuses a file without the head instead of writing a
    partial sidecar.
    """
    g = GGUF(gguf_path)
    by = {t[0]: t for t in g.tensors}
    block = find_block(gguf_path)
    if block is None:
        raise ValueError("kindi: %s carries no MTP head (no blk.N.nextn.eh_proj.weight)" % gguf_path)
    pre = "blk.%d." % block
    kv = g.kv
    dims = {"D": int(kv["qwen35.embedding_length"]), "NFF": int(kv["qwen35.feed_forward_length"]),
            "NH": int(kv["qwen35.attention.head_count"]),
            "NHKV": int(kv["qwen35.attention.head_count_kv"]),
            "HD": int(kv["qwen35.attention.key_length"]),
            "RD": int(kv["qwen35.rope.dimension_count"]),
            "base": float(kv["qwen35.rope.freq_base"]), "block": int(block)}
    data0 = int(g.data_start)
    out = {}
    with open(gguf_path, "rb") as f:
        for key, suffix in mtp_cpu.MATS:
            name = pre + suffix
            ne, ty, off = by[name][1], by[name][2], by[name][3]
            cols, rows = int(ne[0]), int(np.prod(ne[1:]))
            if ty != mtp_cpu.Q4_0:
                raise ValueError("kindi: %s is GGUF type %d, expected Q4_0" % (name, ty))
            if cols % 32:
                raise ValueError("kindi: %s has %d columns, not a multiple of 32" % (name, cols))
            f.seek(data0 + off)
            raw = np.frombuffer(f.read(rows * (cols // 32) * 18), dtype=np.uint8).copy()
            if raw.size != rows * (cols // 32) * 18:
                raise ValueError("kindi: %s is truncated" % name)
            out["q4_" + key] = raw.reshape(rows, cols // 32, 18)
        for key, suffix in mtp_cpu.NORMS:
            name = pre + suffix
            ne, ty, off = by[name][1], by[name][2], by[name][3]
            cols, rows = int(ne[0]), int(np.prod(ne[1:]))
            if ty != 0 or rows != 1:
                raise ValueError("kindi: %s is GGUF type %d, expected F32" % (name, ty))
            f.seek(data0 + off)
            v = np.frombuffer(f.read(4 * cols), dtype=F32).copy()
            if v.size != cols:
                raise ValueError("kindi: %s is truncated" % name)
            out["n_" + key] = v
        ne = by["output_norm.weight"]
        f.seek(data0 + int(ne[3]))
        out_w = np.frombuffer(f.read(4 * int(ne[1][0])), dtype=F32).copy()
        if out_w.size != int(ne[1][0]):
            raise ValueError("kindi: output_norm.weight is truncated")
        out["out_norm_w"] = out_w
    out["dims_json"] = np.array(json.dumps(dims))
    out["meta_json"] = np.array(json.dumps({"source": os.path.basename(gguf_path), "block": int(block)}))
    if not str(out_path).endswith(".npz"):
        out_path = str(out_path) + ".npz"       # savez appends .npz itself; hash the file it wrote
    np.savez(out_path, **out)
    with open(out_path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    with open(out_path + ".sha256", "w", encoding="ascii") as f:
        f.write("%s  %s\n" % (digest, os.path.basename(out_path)))
    (log or (lambda *a: None))("MTP head sidecar: blk.%d, %d arrays -> %s" % (block, len(out), out_path))
    return out_path


def check_sidecar(path, z=None):
    """Refuse a sidecar that is not an ``extract_blk64`` file.

    The sha256 check runs first (when a ``.sha256`` file exists), so a truncated or foreign
    file is refused before its arrays are parsed; the structural check follows: array set,
    dtype, shape and the dims keys. ``z`` lets a caller hand in the open ``np.load`` it is
    about to read, so a head build parses the sidecar once instead of twice.
    """
    side = str(path) + ".sha256"
    if os.path.exists(side):
        with open(side, encoding="ascii") as f:
            fields = f.read().split()
        if not fields:
            raise ValueError("kindi: %s is empty (no sha256 recorded)" % side)
        recorded = fields[0]
        with open(str(path), "rb") as f:
            actual = hashlib.sha256(f.read()).hexdigest()
        if recorded != actual:
            raise ValueError("kindi: %s fails its sha256 check" % path)
    if z is not None:
        _check_sidecar_arrays(path, z)
    else:
        with np.load(str(path)) as zf:
            _check_sidecar_arrays(path, zf)


def _check_sidecar_arrays(path, z):
    """The structural half of :func:`check_sidecar`, over an open npz."""
    want_q4 = {"q4_" + key for key, _sfx in mtp_cpu.MATS}
    want_n = {"n_" + key for key, _sfx in mtp_cpu.NORMS}
    want = want_q4 | want_n | {"out_norm_w", "dims_json", "meta_json"}
    names = set(z.files)
    if names != want:
        raise ValueError("kindi: %s holds %d arrays, expected the %d sidecar arrays"
                         % (path, len(names), len(want)))
    for key in want_q4 | want_n | {"out_norm_w"}:
        a = z[key]
        want_dtype = np.uint8 if key in want_q4 else F32
        if a.dtype != want_dtype:
            raise ValueError("kindi: %s array %s has dtype %s" % (path, key, a.dtype))
        if a.ndim != (3 if key in want_q4 else 1) or a.size == 0:
            raise ValueError("kindi: %s array %s has shape %s" % (path, key, a.shape))
    for key in want_q4:
        if z[key].shape[1] == 0 or z[key].shape[2] != 18:
            raise ValueError("kindi: %s array %s is not Q4_0 blocks" % (path, key))
    dims = json.loads(str(z["dims_json"]))
    for k in ("D", "NFF", "NH", "NHKV", "HD", "RD", "base", "block"):
        if k not in dims:
            raise ValueError("kindi: %s dims have no %s" % (path, k))

class Head(mtp_cpu.Head):
    """The blk.64 head forward, sharing ``mtp_cpu.Head``'s row math.

    ``sidecar`` is an ``extract_blk64`` file; ``eng`` is the output-projection stub
    (``gemv_rows``/``head_name``/``ylog_n``/``head_off``, as ``mtp_cpu`` expects);
    ``embed`` maps a token id to its raw PTQ1_0 embedding row; ``signs``/``hb`` are the
    pack's fold signs and Hadamard block for the output projection.  Q4_0 matrices are
    dequantized once here with ``mtp_cpu.q4_dequant`` (the Arc has no Q4_0 kernel and
    this host has no C compiler for ``kc_q4gemv``); every row after that is float32
    numpy, and the gate is token identity against the CPU head on the same inputs.
    """

    def __init__(self, sidecar, eng, embed, signs, hb, k=4, window=64, log=print):
        self.path = str(sidecar)
        with np.load(str(sidecar)) as z:
            check_sidecar(sidecar, z)      # the file is hashed and then read through this handle
            dims = json.loads(str(z["dims_json"]))
            raw = {key: np.array(z["q4_" + key]) for key, _sfx in mtp_cpu.MATS}
            norms = {key: np.array(z["n_" + key], dtype=F32) for key, _sfx in mtp_cpu.NORMS}
            out_w = np.array(z["out_norm_w"], dtype=F32)
        self.w = {key: (np.ascontiguousarray(raw[key]),
                        int(raw[key].shape[0]),
                        int(raw[key].shape[1]) * 32)
                  for key in raw}
        # dequantize once: (rows, cols) float32 per matrix, the numpy GEMV input
        self.f32 = {key: mtp_cpu.q4_dequant(arr, rows, cols).astype(F32)
                    for key, (arr, rows, cols) in self.w.items()}
        self.n = norms
        self.out_w = out_w
        self.eng = eng
        self._embed_fn = embed
        self.signs = np.asarray(signs, dtype=F32)
        self.hb = int(hb)
        self._init_state(dims, k, window)
        (log or (lambda *a: None))("Arc MTP head ready: blk.%d sidecar %s, %d heads x %d, window %d" % (
            dims["block"], sidecar, dims["NH"], dims["HD"], self.W))

    def _init_state(self, dims, k, window):
        """The state both constructors share: the decode mode, the window buffers and the counters.

        `I8Head.from_arrays` builds its instance with `cls.__new__`, so it never runs this class's
        `__init__`. A field the inherited row math reads therefore belongs here, beside the row math's
        other inputs - not in a second, hand-maintained list in the subclass (the duplication the
        2026-11-29 12:41 review named N3). `from_arrays` sets only the resident weight form after this.
        """
        self.dims = dims
        self.k, self.W = int(k), int(window)
        self.order = "eh"
        self.hidden = "raw"
        self.emb_mode = "raw"
        self.rope_off = 0
        self.seed_enabled = False
        self.seed_last = False
        self.last_u = None
        self.K = np.zeros((self.W, dims["NHKV"], dims["HD"]), dtype=F32)
        self.V = np.zeros((self.W, dims["NHKV"], dims["HD"]), dtype=F32)
        self.kp = np.full(self.W, -(1 << 30), dtype=np.int64)
        self.stats = {"rows": 0, "drafts": 0}
        self.reset()

    def _gemv(self, key, x):
        return self.f32[key] @ np.asarray(x, dtype=F32)

    def _embed(self, tok):
        return self._embed_fn(int(tok))


# ------------------------------------------------------------------ int8 path
# Upstream's head file (bonsai25_mtp.py) stores each matrix as int8 codes plus one
# fp32 scale per row, and its m_gemv8 kernel computes y[r] = sc[r] * sum_c W[r][c]
# x[c] in fp32 with the scale applied once at the end.  The Arc has no int8 GEMV
# kernel yet either; this section is the integration seam: the requant loop mirrors
# the upstream builder exactly, I8Head keeps codes + scales resident (no f32 expand)
# and computes the same math in numpy, and I8GEMV_SRC is the OpenCL kernel text for
# the later device swap.  I8GEMV_SRC is NOT compiled or run here (no device in the
# turn that adds it); the numpy mirror is the tested contract.  Summation order
# differs between numpy, m_gemv8 and the kernel below, so the contract is a
# tolerance band, never bit identity - unlike the f32 Head's token-identity gate.
I8GEMV_SRC = r"""
__kernel void i8gemv(__global const char *W, __global const float *sc,
                     __global const float *x, __global float *y,
                     const int C){
  /* y[r] = sc[r] * sum_c (float)W[r * C + c] * x[c], one work-group per row.
     Launch with local size 256 and global size R * 256.  The fp32 accumulate with
     the scale applied once at the end is the m_gemv8 math; the strided-then-tree
     summation order is this kernel's own and matches neither numpy nor CUDA. */
  const int r = get_group_id(0);
  /* part[256] and the 128-strided tree below are only correct at local size 256: above it the
     tree reads past the array, below it the upper half is never written. The host launches 256. */
  if(get_local_size(0) != 256) return;
  const int lid = get_local_id(0);
  __local float part[256];
  float acc = 0.f;
  __global const char *Wr = W + (long)r * C;
  for(int c = lid; c < C; c += 256) acc += (float)Wr[c] * x[c];
  part[lid] = acc;
  barrier(CLK_LOCAL_MEM_FENCE);
  for(int s = 128; s; s >>= 1){
    if(lid < s) part[lid] += part[lid + s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if(lid == 0) y[r] = part[0] * sc[r];
}
"""

# The size the host must launch this kernel with.  Read out of the kernel text instead of
# written twice: the part[] array and the 128-strided tree are only correct at this size, and a
# host launch that disagrees is a wrong answer, not a slow one.
_I8GEMV_PART = re.search(r"__local float part\[(\d+)\]", I8GEMV_SRC)
if _I8GEMV_PART is None:
    raise RuntimeError("kindi: I8GEMV_SRC has no part[] size")
I8GEMV_LOCAL = int(_I8GEMV_PART.group(1))


def requant_int8(raw, rows, cols):
    """(rows, cols//32, 18) Q4_0 blocks -> (int8 codes, f32 per-row scales).

    The upstream ``bonsai25_mtp.py`` loop, vectorized: dequantize exactly as the f32
    path does, then one scale per row (``max|row| / 127``, floored at 1e-12) and
    ``clip(rint(w / s), -127, 127)``.  Clipping to -127 (not -128) is upstream's
    choice, kept so bytes built here match bytes built there.
    """
    w = mtp_cpu.q4_dequant(np.asarray(raw, dtype=np.uint8), rows, cols).astype(np.float64)
    s = np.maximum(np.abs(w).max(axis=1), 1e-12) / 127.0
    codes = np.clip(np.rint(w / s[:, None]), -127, 127).astype(np.int8)
    return codes, s.astype(F32)


def load_upstream_head(path):
    """Read an upstream-format head file (``<key>.w`` int8 + ``<key>.s`` f32).

    Returns ``{"codes", "scales", "norms", "meta"}`` with shapes and
    dtypes validated; refuses a file whose matrix set, shape or dtype is not the
    upstream layout instead of running a half-loaded head.
    """
    with np.load(str(path)) as z:
        names = set(z.files)
        want = set()
        for key, _sfx in mtp_cpu.MATS:
            want.add(key + ".w")
            want.add(key + ".s")
        for key, _sfx in mtp_cpu.NORMS:
            want.add(key)
        missing = want - names
        if missing:
            raise ValueError("kindi: %s is not an upstream head file (missing %s)"
                             % (path, sorted(missing)[0]))
        codes, scales = {}, {}
        for key, _sfx in mtp_cpu.MATS:
            c, s = np.array(z[key + ".w"]), np.array(z[key + ".s"])
            if c.dtype != np.int8 or s.dtype != np.float32:
                raise ValueError("kindi: %s has dtype %s/%s, expected int8/float32"
                                 % (key, c.dtype, s.dtype))
            if c.ndim != 2 or s.ndim != 1 or s.shape[0] != c.shape[0]:
                raise ValueError("kindi: %s has shape %s/%s" % (key, c.shape, s.shape))
            codes[key], scales[key] = np.ascontiguousarray(c), np.ascontiguousarray(s)
        norms = {key: np.array(z[key], dtype=F32) for key, _sfx in mtp_cpu.NORMS}
        meta = json.loads(bytes(z["meta"]).decode()) if "meta" in names else {}
    # NOTE: the file's "out_norm" is nextn.shared_head_norm (one of the seven head
    # norms, already in ``norms``), NOT the output projection's output_norm.weight -
    # the caller supplies that from the pack, as extract_blk64 does.
    return {"codes": codes, "scales": scales, "norms": norms, "meta": meta}


class I8Head(Head):
    """The blk.64 head forward over resident int8 codes + per-row fp32 scales.

    Same row math as :class:`Head` except ``_gemv``: ``(codes @ x) * scale``, the
    m_gemv8 arithmetic (fp32 accumulate, scale applied once at the end) in numpy.
    Resident memory is ~1 byte/weight instead of ~4; the stored sidecar stays Q4_0
    (lossless, smaller) and the requant happens once at load, or the head loads an
    upstream-format file directly.  The requant is lossy (small weights in outlier
    rows round to zero), so this path is gated by its own measured band
    (`row_band("i8")`: 0.20 of the row's max, from the measured requant error) and,
    for promotion, by `I8_ACCEPT_SHARE` of the f32 arm's acceptances - not by the f32
    head's token identity.  The measurement behind both constants is in docs/MTP.md.
    """

    # Resident int8 state, set by from_arrays: the only fields this class adds to the shared state that
    # `Head._init_state` sets (declared here so the type checkers see them).
    codes: dict
    scales: dict

    @classmethod
    def from_arrays(cls, codes, scales, norms, out_w, dims, eng, embed, signs, hb,
                    k=4, window=64, log=print):
        self = cls.__new__(cls)
        self.path = "int8-resident"
        self.codes = {key: np.ascontiguousarray(np.asarray(codes[key], dtype=np.int8))
                      for key in codes}
        self.scales = {key: np.ascontiguousarray(np.asarray(scales[key], dtype=F32))
                       for key in scales}
        for key in self.codes:
            if self.scales[key].shape != (self.codes[key].shape[0],):
                raise ValueError("kindi: int8 scales for %s do not match its rows" % key)
        self.w = {key: (self.codes[key], self.codes[key].shape[0], self.codes[key].shape[1])
                  for key in self.codes}
        self.n, self.out_w = dict(norms), np.asarray(out_w, dtype=F32)
        self.eng = eng
        self._embed_fn = embed
        self.signs = np.asarray(signs, dtype=F32)
        self.hb = int(hb)
        self._init_state(dict(dims), k, window)
        d = self.dims
        (log or (lambda *a: None))("Arc MTP int8 head ready: %d matrices, %d heads x %d, window %d" % (
            len(self.codes), d["NH"], d["HD"], self.W))
        return self

    @classmethod
    def from_sidecar(cls, sidecar, eng, embed, signs, hb, k=4, window=64, log=print):
        """Build from our Q4_0 sidecar, requantizing once at load."""
        with np.load(str(sidecar)) as z:
            check_sidecar(sidecar, z)
            dims = json.loads(str(z["dims_json"]))
            norms = {key: np.array(z["n_" + key], dtype=F32) for key, _s in mtp_cpu.NORMS}
            out_w = np.array(z["out_norm_w"], dtype=F32)
            codes, scales = {}, {}
            for key, _sfx in mtp_cpu.MATS:
                raw = np.array(z["q4_" + key])
                c, s = requant_int8(raw, raw.shape[0], raw.shape[1] * 32)
                codes[key], scales[key] = c, s
        return cls.from_arrays(codes, scales, norms, out_w, dims, eng, embed, signs, hb,
                               k=k, window=window, log=log)

    @classmethod
    def from_upstream(cls, path, out_w, eng, embed, signs, hb, k=4, window=64, log=print):
        """Build from an upstream-format head file (``bonsai25_mtp.py`` output).

        ``out_w`` is the pack's output_norm.weight (the upstream file does not
        carry it).  Refuses a file whose ``meta`` carries a ``base_sha256`` that
        does not match the engine manifest's ``source_sha256`` - the guard the f32
        sidecar still lacks - instead of drafting from a foreign checkpoint's head.
        """
        head = load_upstream_head(path)
        meta = head["meta"]
        man = getattr(eng, "man", None) or {}
        mtp_heads.check_base(meta, man, path)
        try:
            # upstream names differ (rope_dim/rope_theta); block is 64 because
            # bonsai25_mtp.py only handles the 27B's blk.64 head.
            dims = {"D": int(meta["D"]), "NH": int(meta["NH"]), "NHKV": int(meta["NHKV"]),
                    "HD": int(meta["HD"]), "NFF": int(meta["NFF"]),
                    "RD": int(meta["rope_dim"]), "base": float(meta["rope_theta"]),
                    "block": 64}
        except KeyError as e:
            msg = "kindi: upstream head meta has no %s" % (e,)
            raise ValueError(msg) from e
        return cls.from_arrays(head["codes"], head["scales"], head["norms"], out_w,
                               dims, eng, embed, signs, hb, k=k, window=window, log=log)

    def _gemv(self, key, x):
        # The resident state is the int8 codes, but numpy has no int8 matmul: each chunk is
        # widened to float32 and dropped again, so the transient is one 4096-row slab
        # instead of the whole matrix (5120 x 17408 is ~356 MB as float32).
        codes, scales = self.codes[key], self.scales[key]
        xv = np.asarray(x, dtype=F32)
        out = np.empty(codes.shape[0], np.float32)
        for r0 in range(0, codes.shape[0], 4096):
            r1 = min(codes.shape[0], r0 + 4096)
            out[r0:r1] = (codes[r0:r1].astype(F32) @ xv) * scales[r0:r1]
        return out


# ------------------------------------------------------------------ mode switch
# D1 keep-both: the sidecar stays the Q4_0 file either way, so the stored format has one
# definition and the switch only decides what the forward keeps resident. KINDI_MTP_MODE is
# read when a head is built, never at import, and the default is the float32 path - the int8
# path carries a tolerance contract (see I8Head) and has not been through the live gate.
MTP_MODE_ENV = "KINDI_MTP_MODE"
MTP_MODES = ("q40", "i8")

# ------------------------------------------------------- the per-mode gate bands
# Two heads are compared against the same recorded rows, but not to the same tolerance.
#
# The f32 head repeats the CPU head's arithmetic, so its band is floating-point noise: 1e-4 +
# 1e-5 * max|row| (measured 2.1e-05 over 45 rounds).
#
# The int8 arm is a requant and cannot reach that band. Measured on the 239 MB 27B blk.64 sidecar
# (2026-11-28; method and table in docs/development/MTP-MODE-GATE-20261128.md):
#   - every Q4_0 row lands within 0.5 step of its own int8 scale, i.e. 3.94e-03 of that row's max
#     (the round-to-nearest bound, hit exactly); 11.7-21.8% of the weights round to zero;
#   - per-matrix Frobenius error is 0.87-1.36% for seven matrices and 12.9% for `fc`, whose rows
#     are the most outlier-dominated;
#   - the head's row output (8 GEMVs, 7 norms) lands within 0.117 of that row's own max over the
#     45 recorded rounds: mean 0.047, p90 0.057, i.e. the row error is ~30x the per-weight error.
#
# I8_ROW_RTOL is that worst row with 1.7x margin, and it is what a replay gate uses when the mode
# is i8 - never the f32 band opened by hand. Token identity is recorded but not required of this
# arm; replacing the f32 path needs the accept share (11/162 vs 13/162 at k=4 on the recorded
# artifact = 0.85), so I8_ACCEPT_SHARE is the floor a promotion run must clear.
F32_ROW_ATOL, F32_ROW_RTOL = 1e-4, 1e-5
I8_ROW_ATOL, I8_ROW_RTOL = 0.0, 0.20
I8_ACCEPT_SHARE = 0.75

def row_band(mode=None):
    """The (atol, rtol) row-vector band for ``mode`` (``None`` follows `KINDI_MTP_MODE`).

    The replay gate adds ``rtol * max|row|`` to ``atol``. The int8 arm gets its own measured band so
    a requant is neither failed against floating-point noise nor excused by an opened f32 band.
    """
    if str(mode or mtp_mode()).strip().lower() == "i8":
        return (I8_ROW_ATOL, I8_ROW_RTOL)
    return (F32_ROW_ATOL, F32_ROW_RTOL)


def mtp_mode(default="q40"):
    """The compute mode for the MTP head: ``q40`` (stored Q4_0, f32 rows) or ``i8`` (int8 + scale)."""
    v = str(os.environ.get("KINDI_MTP_MODE") or default).strip().lower()   # literal: config_reference scans it
    if v not in MTP_MODES:
        raise SystemExit("kindi: %s must be q40 or i8 (got %r)" % (MTP_MODE_ENV, v))
    return v


def open_head(sidecar, eng, embed, signs, hb, k=4, window=64, log=print, mode_name=None):
    """Build the Arc MTP head in ``mode_name`` or ``KINDI_MTP_MODE`` (default q40).

    ``q40`` is :class:`Head` (the token-identity path); ``i8`` is :class:`I8Head` built from the
    same Q4_0 sidecar with one requant at load. The caller passes the same arguments to either,
    so an A/B is one environment variable, not a different call site.
    """
    m = str(mode_name or mtp_mode()).strip().lower()
    if m == "i8":
        return I8Head.from_sidecar(sidecar, eng, embed, signs, hb, k=k, window=window, log=log)
    if m != "q40":
        raise SystemExit("kindi: unknown MTP mode %r (q40 or i8)" % (m,))
    return Head(sidecar, eng, embed, signs, hb, k=k, window=window, log=log)
