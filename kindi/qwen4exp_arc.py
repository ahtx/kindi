# SPDX-License-Identifier: AGPL-3.0-only
"""Qwen4-35B-A3B routed experts on an Intel Arc GPU.

The Qwen4 reference forward (``kindi.qwen4exp_ref``) normally decodes each routed expert
to float32 and multiplies it on the host.  That is exact but keeps the whole 18.8 GB expert
set busy on the CPU and in host RAM.  This module keeps the file's own Q4_K / IQ4_XS / Q5_K /
Q6_K blocks on the A770 and runs gate, up and down there, with a bounded least-recently-used
hot set: a cold expert is uploaded before use and an old one is evicted to make room.  Routing,
the shared expert, attention and every dense matrix stay in the reference on the host.

It is a **reference path**, not a serving engine: there is no batched prefill, speculative
decode, prompt cache or OpenAI server here.  The gain it is built for is host work and
capacity, not a tok/s claim.  The kernels are the same dequantizing GEMVs as
``kindi.intel_q5k``/``intel_q6k`` and are checked against the repo's exact decoders.

    from kindi.qwen4exp_arc import ArcExperts
    model = qwen4exp_ref.Model(path)
    model.cpu_experts = ArcExperts(model, device_name="Arc", hot_gb=10)
    tokens, t_prompt, times = model.generate(ids, 4)
"""
import os
from collections import OrderedDict

import numpy as np

from . import qwen4exp_quant as Q
from .intel_iq4xs import IQ4XSMatVec
from .intel_q4k import Q4KMatVec
from .intel_q5k import Q5KMatVec
from .intel_q6k import Q6KMatVec

# The routed-expert tensor names of one Qwen4 layer, in the order gate, up, down.
EXPERT_NAMES = ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")
# type id -> the kernel family that reads its blocks
KERNELS = {Q.Q4_K: "q4", Q.IQ4_XS: "iq4xs", Q.Q5_K: "q5", Q.Q6_K: "q6"}
DEFAULT_HOT_GB = 10.0


def _silu(x):
    # A branch on the sign keeps exp out of overflow for large routed activations;
    # 1 / (1 + exp(-x)) and exp(x) / (1 + exp(x)) are the same function.
    e = np.exp(-np.abs(x))
    return (x * np.where(x >= 0, 1.0 / (1.0 + e), e / (1.0 + e))).astype(np.float32, copy=False)


def _validated_ids(ids, n_expert):
    """Expert ids as int64, before any cache lookup or eviction. No silent truncation."""
    raw = np.asarray(ids)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
        raise ValueError("Qwen4 Arc experts: ids must be an integer array, got %s" % raw.dtype)
    ids = raw.astype(np.int64, copy=False)
    if ids.size:
        low, high = int(ids.min()), int(ids.max())
        if low < 0 or high >= int(n_expert):
            bad = low if low < 0 else high
            raise ValueError("Qwen4 Arc experts: expert id %d is outside 0..%d"
                             % (bad, int(n_expert) - 1))
    return ids


class ArcExperts(object):
    """The routed-expert path of a Qwen4 reference model, on one Intel GPU.

    ``hot_gb`` is the device budget for expert weights.  The hot set is an LRU over whole
    experts (gate, up and down together); an expert larger than the budget is uploaded,
    used and released in the same call, so the cache never grows past the budget because
    of one entry.  ``KINDI_QWEN4_HOT_GB`` sets the default when ``hot_gb`` is None.
    """

    def __init__(self, model, device_name=None, device=0, hot_gb=None, log=print):
        self.model = model
        self.W = model.w
        self.log = log or (lambda *a: None)
        if hot_gb is None:
            raw = os.environ.get("KINDI_QWEN4_HOT_GB")
            hot_gb = DEFAULT_HOT_GB if not raw else float(raw)
        try:
            hot_gb = float(hot_gb)
        except (TypeError, ValueError):
            raise ValueError("hot_gb must be a number of gigabytes, got %r" % (hot_gb,)) from None
        if hot_gb < 0:
            raise ValueError("hot_gb must be non-negative, got %r" % hot_gb)
        self.budget = int(hot_gb * (1 << 30))       # GiB, like the VRAM figures
        self._closed = False
        self.q5 = Q5KMatVec(device_name=device_name, device=device)
        self.q4 = Q4KMatVec(share=self.q5)
        self.iq4xs = IQ4XSMatVec(share=self.q5)
        self.q6 = Q6KMatVec(share=self.q5)
        self._kernels = {"q4": self.q4, "iq4xs": self.iq4xs, "q5": self.q5, "q6": self.q6}
        self.cache = OrderedDict()          # (layer, expert) -> (need, ((name, key), ...))
        self.bytes = 0
        self.hits = self.misses = self.uploads = self.evictions = 0
        self._meta = {}                     # (layer, name) -> (rows, cols, type, nbytes, mm, base)
        self.log("Qwen4 Arc experts: %s, hot set %.1f GiB" % (self.q5.device_name, hot_gb))

    # ---- tensor metadata -------------------------------------------------
    def _matrix(self, layer, name):
        """(rows, cols, type, raw nbytes, memmap, base) of one expert matrix of a layer."""
        meta = self._meta.get((layer, name))
        if meta is not None:
            return meta
        tensor = "blk.%d.%s" % (layer, name)
        try:
            mm, base, ne, ty = self.W.t[tensor]
        except KeyError:
            raise ValueError("Qwen4 Arc experts: %s is not in this file" % tensor) from None
        if len(ne) != 3:
            raise ValueError("Qwen4 Arc experts: %s is not a 3-D expert tensor (%s)" % (tensor, ne))
        rows, cols = int(ne[1]), int(ne[0])
        if ty not in KERNELS:
            raise ValueError("Qwen4 Arc experts: %s is %s, which has no Arc expert kernel "
                             "(supported: Q4_K, IQ4_XS, Q5_K, Q6_K)"
                             % (tensor, Q.NAMES.get(ty, ty)))
        n = Q.nbytes(ty, rows * cols)
        meta = (rows, cols, ty, n, mm, base)
        self._meta[(layer, name)] = meta
        return meta

    def _read(self, layer, name, expert):
        rows, cols, ty, n, mm, base = self._matrix(layer, name)
        if not 0 <= int(expert) < self._experts(layer, name):
            raise ValueError("Qwen4 Arc experts: expert %d is outside blk.%d.%s"
                             % (expert, layer, name))
        off = base + int(expert) * n
        return mm[off:off + n], rows, cols, ty

    def _experts(self, layer, name):
        _rows, _cols, _ty, _n, _mm, _base = self._matrix(layer, name)
        return int(self.W.t["blk.%d.%s" % (layer, name)][2][2])

    # ---- the hot set -----------------------------------------------------
    def _drop(self, key):
        need, made = self.cache.pop(key)
        for name, skey in made:
            self._kernels[KERNELS[self._meta[(key[0], name)][2]]].remove(skey)
        self.bytes -= need
        self.evictions += 1

    def _evict_for(self, need):
        while self.cache and self.bytes + need > self.budget:
            self._drop(next(iter(self.cache)))

    def _ensure(self, layer, expert):
        """The cache entry of one expert, uploading gate/up/down together on a miss."""
        n_expert = self._experts(layer, EXPERT_NAMES[0])
        if not 0 <= int(expert) < n_expert:
            raise ValueError("Qwen4 Arc experts: expert %d is outside 0..%d"
                             % (int(expert), n_expert - 1))
        key = (int(layer), int(expert))
        entry = self.cache.get(key)
        if entry is not None:
            self.cache.move_to_end(key)
            self.hits += 1
            return entry[1]
        self.misses += 1
        need = sum(self._matrix(layer, name)[3] for name in EXPERT_NAMES)
        # Evict before the upload: the card must already have room when the
        # first buffer is created.  An expert larger than the whole budget
        # clears the set (it is used once and released below).  If the upload
        # fails, the victims stay evicted (a later miss re-reads them) but the
        # partial upload is released below, so the cache remains consistent.
        self._evict_for(need)
        made = []
        try:
            for name in EXPERT_NAMES:
                raw, rows, cols, ty = self._read(layer, name, expert)
                child = self._kernels[KERNELS[ty]]
                skey = "%d:%d:%s" % (layer, expert, name)
                child.add(skey, raw, rows, cols)
                made.append((name, skey))
        except Exception:
            for name, skey in made:
                self._kernels[KERNELS[self._meta[(layer, name)][2]]].remove(skey)
            raise
        self.uploads += len(made)
        if need <= self.budget:
            self.cache[key] = (need, tuple(made))
            self.bytes += need
        return tuple(made)

    def _run(self, layer, made, x):
        name, skey = made
        _rows, _cols, ty, _n, _mm, _base = self._matrix(layer, name)
        return self._kernels[KERNELS[ty]].matmul(skey, x)

    def _release_once(self, layer, expert, made):
        if (int(layer), int(expert)) in self.cache:
            return
        for name, skey in made:
            self._kernels[KERNELS[self._meta[(layer, name)][2]]].remove(skey)

    # ---- the reference hook ----------------------------------------------
    def forward(self, layer, x, ids, weights):
        """Routed-expert output for ``x`` (T, H), router ``ids`` (T, n_used) and ``weights``.

        This is the interface ``qwen4exp_ref.Model.cpu_experts`` expects.  Every selected
        expert is computed on the card; the weighted sum keeps the reference's per-token
        slot order.
        """
        if self._closed:
            raise RuntimeError("Qwen4 Arc experts: the device is closed")
        x = np.ascontiguousarray(x, dtype=np.float32)
        ids = _validated_ids(ids, self._experts(layer, EXPERT_NAMES[0]))
        weights = np.asarray(weights, dtype=np.float32)
        if x.ndim != 2 or ids.ndim != 2 or ids.shape != weights.shape or x.shape[0] != ids.shape[0]:
            raise ValueError("Qwen4 Arc experts: x, ids and weights must be (T, H) and two (T, n_used)")
        out = np.zeros_like(x)
        for expert in np.unique(ids).tolist():
            tok, slot = np.where(ids == expert)
            xe = np.ascontiguousarray(x[tok])
            made = self._ensure(layer, expert)
            try:
                # gate/up read the stream; down reads the 512-wide expert hidden state.
                gate = self._run(layer, made[0], xe)
                up = self._run(layer, made[1], xe)
                down = self._run(layer, made[2], _silu(gate) * up)
                out[tok] += down * weights[tok, slot][:, None]
            finally:
                self._release_once(layer, expert, made)
        return out

    def stats(self):
        return {
            "device": self.q5.device_name,
            "hot_gb": round(self.budget / (1 << 30), 3),
            "experts": len(self.cache),
            "bytes": self.bytes,
            "hits": self.hits,
            "misses": self.misses,
            "uploads": self.uploads,
            "evictions": self.evictions,
        }

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.cache.clear()
        self.bytes = 0
        self.q5.close()                     # closes the shared children too

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


__all__ = ["ArcExperts", "EXPERT_NAMES", "KERNELS", "DEFAULT_HOT_GB"]
