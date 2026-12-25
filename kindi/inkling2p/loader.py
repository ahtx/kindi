"""Reading Inkling-2-Mini GGUF files: model geometry (``Spec``), the looped layer plan (``LoopPlan``), a
tensor inventory, and a ``Loader`` that serves tensors as bytes or numpy arrays.

Two file flavours are understood:

* ``general.architecture = inkling2`` (the Unsloth Q4_K_XL export): ``block_count`` is the LOGICAL layer
  count (48), the loop keys are ``num_loops`` and ``loop.core_start/core_end``.
* ``inkling2_loop`` (the GSQ-RCO converter output): ``block_count`` is the STORED block count (24), the loop
  keys are ``loop.start/end/count``, and per-layer lists have one entry per stored block.

Looped layout, from the GGUF metadata: the stored blocks are prefix | core | suffix.  The core blocks run
``n_loops`` times in order, so the logical stack is prefix, core x n_loops, suffix (6 + 12 x 3 + 6 = 48 layers
from 24 stored blocks).  The loop gates and message queries (``loop_*`` tensors) exist only for core blocks.

Written from the GGUF metadata and tensor tables of the two files (key names, shapes and types are facts of
the files) and the format layouts in ``ggml.py``.  See docs/dev/INKLING2P-PROVENANCE.md for the history of
this file, including that an earlier version read llama.cpp's Inkling-2 loader and that this rewrite was made
by an author who had seen that version.
"""
from __future__ import annotations

import mmap
import os
import re
import sys
from dataclasses import dataclass

import numpy as np

from . import ggml as G


@dataclass
class LoopPlan:
    """Stored block -> logical layer mapping of the looped stack."""
    n_stored: int                 # physical blocks in the file
    core_start: int               # first core block (inclusive)
    core_end: int                 # last core block + 1 (exclusive)
    n_loops: int                  # passes through the core

    @property
    def core(self) -> range:
        return range(self.core_start, self.core_end)

    @property
    def n_logical(self) -> int:
        return self.n_stored + (self.n_loops - 1) * (self.core_end - self.core_start)

    def logical_to_stored(self, il: int) -> int:
        """The stored block whose weights logical layer ``il`` runs."""
        width = self.core_end - self.core_start
        past_core = self.core_start + width * self.n_loops          # first logical suffix layer
        if il < self.core_start:
            return il
        if il < past_core:
            return self.core_start + (il - self.core_start) % width
        return self.core_end + (il - past_core)

    def stored_pass(self, ib: int, il: int) -> int:
        """Which pass (0..n_loops-1) logical layer ``il`` is through core block ``ib``; -1 when it is not one."""
        if ib not in self.core:
            return -1
        width = self.core_end - self.core_start
        rel = il - self.core_start
        if not 0 <= rel < width * self.n_loops:
            return -1
        return rel // width if self.logical_to_stored(il) == ib else -1


class Spec:
    """Model dimensions read from the GGUF metadata (``g.kv``)."""

    # bytes of n elements, per ggml type id: F32, F16, Q8_0, BF16 and every standard quant of ggml.TYPES
    GGML_BYTES = {0: lambda n: 4 * n, 1: lambda n: 2 * n, 30: lambda n: 2 * n}
    for _ty in G.TYPES:
        GGML_BYTES[_ty] = (lambda ty: lambda n: G.nbytes(ty, n))(_ty)
    del _ty

    TENSOR_RE = re.compile(r"^blk\.(\d+)\.([a-z_0-9.]+)$")

    def __init__(self, g):
        kv = g.kv
        arch = kv["general.architecture"]
        if arch not in ("inkling2", "inkling2_loop"):
            raise ValueError("not an inkling2 GGUF (architecture %r)" % arch)
        self.arch = arch

        def key(name, cast=None, default=None):
            v = kv[arch + "." + name] if default is None else kv.get(arch + "." + name, default)
            return cast(v) if cast else v

        stored_counts = arch == "inkling2_loop"
        if stored_counts:
            self.n_loops, self.core_start, self.core_end = key("loop.count", int), key("loop.start", int), key("loop.end", int)
            n_stored = key("block_count", int)
            n_logical = n_stored + (self.n_loops - 1) * (self.core_end - self.core_start)
        else:
            self.n_loops, self.core_start, self.core_end = key("num_loops", int), key("loop.core_start", int), key("loop.core_end", int)
            n_logical = key("block_count", int)
            n_stored = n_logical - (self.n_loops - 1) * (self.core_end - self.core_start)
        self.gate_rank = key("loop.gate_rank", int)
        self.loop = plan = LoopPlan(n_stored, self.core_start, self.core_end, self.n_loops)
        assert plan.n_logical == n_logical, (plan.n_logical, n_logical)
        self.n_logical = n_logical

        def per_layer(name):
            """a per-logical-layer list (a scalar is broadcast; stored-length lists are expanded through the loop plan)"""
            v = key(name)
            if not isinstance(v, list):
                return [v] * n_logical
            if stored_counts and len(v) != n_logical:
                return [v[plan.logical_to_stored(il)] for il in range(n_logical)]
            return v

        self.n_embd = key("embedding_length", int)
        self.n_ff = key("feed_forward_length", int)
        self.n_head = per_layer("attention.head_count")
        self.n_head_kv = per_layer("attention.head_count_kv")
        self.n_head_k = key("attention.key_length", int)
        self.n_head_v = key("attention.value_length", int)
        self.n_exp = key("expert_count", int)
        self.n_exp_used = key("expert_used_count", int)
        self.n_ff_exp = key("expert_feed_forward_length", int)
        self.n_vocab = key("vocab_size", int)
        self.n_vocab_unpad = key("vocab_size_unpadded", int)
        self.swa = key("attention.sliding_window", int)
        self.swa_pattern = per_layer("attention.sliding_window_pattern")
        self.l_cache = key("shortconv.l_cache", int)                      # short-convolution taps per channel
        self.n_relative = key("attention.relative_length", int)
        self.relative_extent = key("attention.relative_extent", int)
        self.qk_clip = key("attention.qk_clip", float)
        self.rel_clip = key("attention.relative_clip", float)
        self.log_scale_floor = key("attention.log_scale_floor", int)
        self.log_scale_alpha = key("attention.log_scale_alpha", float)
        self.mlp_gate_softcap = key("activation.situ_beta", float)
        self.mlp_up_softcap = key("activation.situ_linear_beta", float)
        self.attn_res_block = key("attn_res.block_size", int)
        self.softcap = key("final_logit_softcapping", float, 0.0)
        self.exp_scale = key("expert_weights_scale", float, 1.0)

    def inventory(self, g):
        """Classify every tensor: ``(blocks, other)`` where ``blocks[ib][suffix] = (ne, ggml_type, nbytes)`` for
        ``blk.<ib>.<suffix>`` tensors and ``other[name]`` likewise for the rest.

        Sizes follow from the element count for the types in GGML_BYTES.  A tensor of any other type (the fork's
        packed expert stacks) is sized by the gap to the next such weight in file order; nbytes is None when
        there is none."""
        by_offset = sorted(g.tensors, key=lambda t: t[3])
        sizes = {}
        for name, ne, ty, _ in by_offset:
            if ty in self.GGML_BYTES:
                sizes[name] = self.GGML_BYTES[ty](int(np.prod(ne, dtype=object)))
        packed = [t for t in by_offset if t[2] not in self.GGML_BYTES and t[0].endswith(".weight")]
        for cur, nxt in zip(packed, packed[1:] + [None]):
            if nxt is not None and nxt[3] > cur[3]:
                sizes[cur[0]] = nxt[3] - cur[3]
        blocks, other = {}, {}
        for name, ne, ty, _ in by_offset:
            m = self.TENSOR_RE.match(name)
            if not m:
                other[name] = (ne, ty, sizes.get(name))
                continue
            ib = int(m.group(1))
            if ib >= self.loop.n_stored:
                raise ValueError("tensor %s: block %d past stored count %d" % (name, ib, self.loop.n_stored))
            blocks.setdefault(ib, {})[m.group(2)] = (ne, ty, sizes.get(name))
        return blocks, other

    def moe_bytes(self, g):
        """Bytes of ONE expert per stored block (gate_up + down stacks divided by the expert count)."""
        blocks, _ = self.inventory(g)
        out = {}
        for ib, ts in blocks.items():
            total = sum(ts[k][2] for k in ("ffn_gate_up_exps.weight", "ffn_down_exps.weight") if k in ts and ts[k][2])
            if total:
                out[ib] = total // self.n_exp
        return out


def validate(path, file_size=None):
    """Open a GGUF, build its Spec and check the geometry end to end; prints the plan.  Returns (spec, blocks, other)."""
    from ..gguf import GGUF
    g = GGUF(path)
    s = Spec(g)
    blocks, other = s.inventory(g)
    w = sys.stdout.write
    w("arch=%s  logical=%d stored=%d loops=%d core=%d..%d rank=%d\n"
      % (s.arch, s.n_logical, s.loop.n_stored, s.n_loops, s.core_start, s.core_end - 1, s.gate_rank))
    w("embd=%d heads=%d/%d kv-dims=%d/%d swa=%d l_cache=%d rel=%d/%d vocab=%d/%d\n"
      % (s.n_embd, s.n_head[0], s.n_head_kv[0], s.n_head_k, s.n_head_v, s.swa, s.l_cache,
         s.n_relative, s.relative_extent, s.n_vocab_unpad, s.n_vocab))
    w("experts=%d used=%d ff_exp=%d  softcap=%.1f qk_clip=%.2f mlp_softcap=%.1f/%.1f conv=%d taps\n\n"
      % (s.n_exp, s.n_exp_used, s.n_ff_exp, s.softcap, s.qk_clip, s.mlp_gate_softcap, s.mlp_up_softcap, s.l_cache))

    runs = {}
    for il in range(s.n_logical):
        runs.setdefault(s.loop.logical_to_stored(il), []).append(il)
    w("logical->stored: " + " ".join("%d:%s" % (ib, ls) for ib, ls in sorted(runs.items())) + "\n\n")

    total = 0
    for ib in sorted(blocks):
        ts = blocks[ib]
        eb = sum(v[2] or 0 for k, v in ts.items() if k in ("ffn_gate_up_exps.weight", "ffn_down_exps.weight"))
        has_loop = any(k.startswith("loop_") for k in ts)
        if has_loop != (ib in s.loop.core):
            raise ValueError("block %d loop tensors=%s but core=%s" % (ib, has_loop, ib in s.loop.core))
        w("blk.%-2d %s tensors=%2d expbytes=%10d (%5.2f GiB)  %s...\n"
          % (ib, "loop" if has_loop else "----", len(ts), eb, eb / 2**30, " ".join(sorted(ts)[:6])))
        total += sum(v[2] for v in ts.values() if v[2])
    w("\ntensor bytes in blocks: %.2f GiB; non-block tensors: %d\n" % (total / 2**30, len(other)))
    for name, (ne, ty, size) in sorted(other.items()):
        w("  %-28s ne=%-24s ty=%-3d bytes=%s\n" % (name, ne, ty, size))
    mb = s.moe_bytes(g)
    w("\nper-expert bytes: min=%d max=%d (%d experts, %d used/token)\n" % (min(mb.values()), max(mb.values()), s.n_exp, s.n_exp_used))
    return s, blocks, other


if __name__ == "__main__":
    validate(sys.argv[1])


# ------------------------------------------------------------------------------------- NVFP4 (type 40)
# A block is 64 elements in 36 bytes: 4 unsigned E4M3 sub-block scales (one per 16 elements, bias 7) then
# 32 bytes of E2M1 nibbles.  Sub-block s owns bytes 8s..8s+7 of the nibble area: its first 8 elements are
# the low nibbles of those bytes, the next 8 the high nibbles.  ggml stores the E2M1 codes doubled
# (0, 1, 2, 3, 4, 6, 8, 12) and the scale halved; this module keeps the codes as themselves and returns the
# halved scale in _UE4M3, the engine's kernels take the tables that way.
KVALUES = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)


def _halved_ue4m3():
    t = np.zeros(256, np.float32)
    for code in range(256):
        if code in (0, 0x7F):                                    # zero and NaN encode as 0
            continue
        exp, man = (code >> 3) & 15, code & 7
        v = np.ldexp(man, -9) if exp == 0 else np.ldexp(1.0 + man / 8.0, exp - 7)
        t[code] = v * 0.5
    return t


_UE4M3 = _halved_ue4m3()

# element index within a block -> index into the 32 nibble bytes (+32 when it is a high nibble)
_NVFP4_NIB_POS = np.empty(64, np.int64)
for _s in range(4):
    for _r in range(8):
        _NVFP4_NIB_POS[16 * _s + _r] = 8 * _s + _r
        _NVFP4_NIB_POS[16 * _s + 8 + _r] = 32 + 8 * _s + _r


def dequant_nvfp4(raw, n, alpha=1.0):
    """The block bytes of a row-major NVFP4 matrix of n elements (n % 64 == 0) -> float32 (n,)"""
    assert n % 64 == 0
    nb = n // 64
    b = np.frombuffer(raw, np.uint8, 36 * nb, 0).reshape(nb, 36)
    scale = np.repeat(_UE4M3[b[:, :4]], 16, axis=1).reshape(-1)              # one per element
    slot = np.tile(_NVFP4_NIB_POS, nb) + np.repeat(np.arange(nb, dtype=np.int64) * 32, 64)   # nibble slot over all blocks
    packed = b[:, 4:36].reshape(-1)
    high = (np.tile(_NVFP4_NIB_POS, nb) >= 32)
    byte = packed[np.where(high, slot - 32, slot)]
    nib = np.where(high, byte >> 4, byte & 0xF).astype(np.int64)
    return KVALUES[nib] * (2 * scale) * np.float32(alpha)                      # code x full scale


# ------------------------------------------------------------------------------------------- Loader
class Loader:
    """The GGUF mapped read-only: ``raw`` serves one tensor's bytes, ``dequant`` its float32 values.

    ``where[name] = (name, ne, ggml_type, offset)`` is what the engine consults and reports for each tensor.  Types
    without an engine kernel are served as Q8_0 transcoded from their own dequantization (``src_ty`` remembers
    the file's type); expert stacks and dense attention weights of a standard quant type can be kept in their
    ggml type for the native dp4a kernels (``native_experts`` / ``native_dense``)."""

    xp = None               # cupy module for GPU transcoding (set by the engine); numpy otherwise
    native_experts = None   # expert stacks kept in their ggml type (INK2_NATIVE_EXPERTS=0 disables)
    native_dense = None     # dense attention / output tensors kept in their ggml type (INK2_NATIVE_DENSE=0 disables)
    src_ty = None           # name -> the file's ggml type, for tensors served as Q8_0
    override = None         # name -> uint8 array of requantized NVFP4 blocks (INK2_REQ4_EXPERTS)

    # GSQ-RCO gate tensors carry their own names; the engine asks for the Q4_K_XL names
    _GATE_ALIAS = {"q_ctrl": "attn", "k_ctrl": "k", "v_ctrl": "v", "ffn_ctrl": "mlp"}
    _EXPERT_RE = re.compile(r"^blk\.\d+\.ffn_(gate_up|down)_exps\.weight$")
    _DENSE_RE = re.compile(r"^blk\.\d+\.attn_\w+\.weight$")
    _GATE_RE = re.compile(r"^(blk\.\d+\.)loop_(q_ctrl|k_ctrl|v_ctrl|ffn_ctrl)_(down|forget|gain)\.weight$")

    def __init__(self, g):
        self.g = g
        self.f = open(g.path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        self.where = {t[0]: t for t in g.tensors}
        self._classify()

    def _as_q8(self, name):
        t = self.where[name]
        self.where[name] = (t[0], t[1], 8, t[3])

    def _classify(self):
        self.src_ty, self.native_experts, self.native_dense = {}, [], []
        want_experts = os.environ.get("INK2_NATIVE_EXPERTS", "1") != "0"
        want_dense = os.environ.get("INK2_NATIVE_DENSE", "1") != "0"
        for name, t in list(self.where.items()):
            ty, ne = t[2], t[1]
            standard = ty in G.TYPES and ty != 8
            if (want_dense and ty in (12, 13, 14, 23) and len(ne) == 2 and int(ne[0]) % 256 == 0
                    and (name == "output.weight" or self._DENSE_RE.match(name))):
                self.native_dense.append(name)
                continue
            if want_experts and standard and self._EXPERT_RE.match(name):
                self.native_experts.append(name)
            elif standard or (ty == 30 and name == "token_embd.weight"):
                self.src_ty[name] = ty
                self._as_q8(name)
            m = self._GATE_RE.match(name)
            if m:
                self.where["%sloop_%s_%s.weight" % (m.group(1), self._GATE_ALIAS[m.group(2)], m.group(3))] = t
        self._q8_memo = None

    def disable_native_dense(self):
        """CPU (numpy) engines have no native kernels: serve those tensors as transcoded Q8_0 like the others"""
        for name in self.native_dense or ():
            self.src_ty[name] = self.where[name][2]
            self._as_q8(name)
        self.native_dense = []

    def install_override(self, arrays):
        """Serve ``arrays[name]`` (NVFP4 blocks) in place of the file's Q8_0 tensor ``name``."""
        self.override = dict(arrays)
        for name in arrays:
            t = self.where[name]
            self.where[name] = (t[0], t[1], 40, t[3])

    def raw(self, name):
        """(bytes-like, ne, ggml_type, element count) of tensor ``name`` as the engine sees it"""
        _, ne, ty, off = self.where[name]
        n = int(np.prod(ne, dtype=object))
        if self.override and name in self.override:
            return self.override[name], ne, 40, n
        base = self.g.data_start + off
        if self.src_ty and name in self.src_ty:
            if self._q8_memo and self._q8_memo[0] == name:
                return self._q8_memo[1], ne, 8, n
            sty = self.src_ty[name]
            nb = G.nbytes(sty, n) if sty in G.TYPES else 2 * n
            q8 = G.to_q8_0(sty, self.mm[base:base + nb], n, self.xp)
            self._q8_memo = (name, q8) if n < (1 << 28) else None
            return q8, ne, 8, n
        size = {0: 4 * n, 8: (n // 32) * 34, 30: 2 * n, 40: (n // 64) * 36}.get(ty)
        if size is None and name in list(self.native_experts or ()) + list(self.native_dense or ()):
            size = G.nbytes(ty, n)
        assert size, "unsupported ggml type %d for %s" % (ty, name)
        return self.mm[base:base + size], ne, ty, n

    def dequant(self, name, alpha=1.0):
        """float32 array of tensor ``name`` (F32, BF16, Q8_0 or NVFP4 as served by ``raw``), shaped ne reversed"""
        raw, ne, ty, n = self.raw(name)
        shape = ne[::-1]
        if ty == 0:
            return np.frombuffer(raw, np.float32, n).reshape(shape).copy()
        if ty == 30:
            return (np.frombuffer(raw, np.uint16, n).astype(np.uint32) << 16).view(np.float32).reshape(shape).copy()
        if ty == 8:
            b = np.frombuffer(raw, np.uint8, (n // 32) * 34).reshape(-1, 34)
            d = b[:, :2].copy().view(np.float16).astype(np.float32)
            return (b[:, 2:].astype(np.int8).astype(np.float32) * d).reshape(shape).copy()
        if ty == 40:
            return dequant_nvfp4(raw, n, alpha).reshape(shape)
        raise ValueError("type %d" % ty)

    def close(self):
        self.mm.close()
        self.f.close()
