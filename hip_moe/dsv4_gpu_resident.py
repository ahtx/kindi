"""DeepSeek-V4 K160 resident GPU engine (step 1: pinned expert staging).

The reference engine (test_deepseek4.py) stages the routed experts through pageable
`bytes` + `cp.asarray` every layer: 3.9 s of the 4.53 s token. This engine:

  - keeps the dense (7.7 GB) in VRAM as before;
  - gets the six routed experts from the 36 GB xstore (host RAM, no disk) and stages
    them with one pinned memmove + hipMemcpyAsync per matrix into a persistent
    device slab (gate/up/down each 6 experts contiguous, the layout gate_upT/downT
    index with pslot);
  - reuses the slab and the kernel workspaces across layers/tokens.

Measure: python hip_moe/dsv4_gpu_resident.py --ids 100,200 --xs 28
"""
import argparse
import ctypes
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "hip_moe"))

import numpy as np
import torch

from kindi_hip import install
install()
import cupy as cp

from hip_moe.moe import Kernels
from test_deepseek4 import Engine as BaseEngine
from test_deepseek4_cpu import XStore, CpuModel, build_cpu, pv
from kindi import deepseek4_ref as R
from kindi import qwen4exp_quant as Q

torch.set_grad_enabled(False)


class ResidentEngine(BaseEngine):
    def __init__(self, path, xstore_gb=28.0, verbose=True):
        super().__init__(path)
        self.xs = XStore(self.W, xstore_gb)
        self.slab = {}
        self.slab_ty = {}
        self.nslab = 0
        self.t_up = 0.0
        self.t_exp = 0.0
        self._small = {}
        self._gbuf = {}
        self.plib = ctypes.CDLL(build_cpu())
        self.plib.dsv4_pcopy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        self.plib.dsv4_q8_rows.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                           ctypes.c_void_p, ctypes.c_void_p]
        self.plib.dsv4_mv_batch.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                            ctypes.c_int, ctypes.c_void_p]
        self.plib.dsv4_mv.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                      ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                      ctypes.c_void_p]
        self._qb = {}
        from kindi_hip.rocm import get_runtime, HIP_MEMCPY_HOST_TO_DEVICE
        self.rt = get_runtime()
        self.memcpy_h2d = HIP_MEMCPY_HOST_TO_DEVICE
        sp = ctypes.c_void_p()
        # non-blocking: the H2D must overlap the kernels queued on the legacy null stream
        self.rt.check(self.rt.hip.hipStreamCreateWithFlags(ctypes.byref(sp), 1), "hipStreamCreate")
        self.cp_stream = sp
        self._xc_init()
        self.m._attrs = self._attrs   # the GPU engine only needs the small per-layer tensors
        R.sparse_attn = CpuModel.sparse_attn_fast   # numpy BLAS head loop (same math)
        if verbose:
            print("resident engine: dense in VRAM, xstore %.0f GB" % xstore_gb, flush=True)

    def gmv(self, name, x, rows, cols, byte_off=0):
        """dense matvec with pooled device buffers (the base allocates per call)."""
        w, ne, ty = self.dev(name)
        if byte_off:
            w = w[byte_off:]
        key = (rows, cols)
        b = self._gbuf.get(key)
        if b is None:
            b = {"xf": cp.empty(cols, cp.float32), "y": cp.empty(rows, cp.float32)}
            if ty in (8, 10, 16):
                b["xq"] = cp.empty(cols, cp.int8)
                b["xs"] = cp.empty(cols // 32, cp.float32)
                b["xa"] = cp.empty(cols // 32, cp.int32)
            self._gbuf[key] = b
        xn = x.detach().numpy() if torch.is_tensor(x) else np.asarray(x, np.float32)
        if ty == 8:
            b["xf"][...] = cp.asarray(np.ascontiguousarray(xn, np.float32))
            self.K.q8_into(b["xf"], cols, b["xq"], b["xs"], b["xa"])
            self.K.gemmT8B(w, rows, cols, b["xq"], b["xs"], b["y"], 1, rows)
        elif ty == 1:
            b["xf"][...] = cp.asarray(np.ascontiguousarray(xn, np.float32))
            self.K.gemmF16B(w, rows, cols, b["xf"], b["y"], 1, rows)
        elif ty == 0:
            b["xf"][...] = cp.asarray(np.ascontiguousarray(xn, np.float32))
            self.K.gemmT32B(w, rows, cols, b["xf"], b["y"], 1, rows)
        elif ty == 30:
            b["xf"][...] = cp.asarray(np.ascontiguousarray(xn, np.float32))
            self.K.gemmBF16B(w, rows, cols, b["xf"], b["y"], 1, rows)
        else:
            b["xf"][...] = cp.asarray(np.ascontiguousarray(xn, np.float32))
            self.K.q8_into(b["xf"], cols, b["xq"], b["xs"], b["xa"])
            self.K.gemmKB(ty, w, rows, cols, b["xq"], b["xs"], b["xa"], b["y"], 1, rows)
        return torch.from_numpy(cp.asnumpy(b["y"]))

    def _attrs(self, l):
        if l in self._small:
            return self._small[l]
        p = "blk.%d." % l
        W = self.W
        f32 = torch.float32
        a = dict(
            q_norm=W.dense(p + "attn_q_a_norm.weight", f32), kv_norm=W.dense(p + "attn_kv_a_norm.weight", f32),
            sink=W.dense(p + "attn_sinks.weight", f32), norm=W.dense(p + "attn_norm.weight", f32),
            ffn_norm=W.dense(p + "ffn_norm.weight", f32),
            hc_attn_fn=W.dense(p + "hc_attn_fn.weight", f32), hc_attn_scale=W.dense(p + "hc_attn_scale.weight", f32),
            hc_attn_base=W.dense(p + "hc_attn_base.weight", f32),
            hc_ffn_fn=W.dense(p + "hc_ffn_fn.weight", f32), hc_ffn_scale=W.dense(p + "hc_ffn_scale.weight", f32),
            hc_ffn_base=W.dense(p + "hc_ffn_base.weight", f32),
            gate=W.dense(p + "ffn_gate_inp.weight", f32), ratio=self.c["ratios"][l])
        if l < self.c["hash_layers"]:
            a["tid2eid"] = W.dense(p + "ffn_gate_tid2eid.weight")
            a["gate_bias"] = None
        else:
            a["tid2eid"] = None
            a["gate_bias"] = W.dense(p + "exp_probs_b.bias", f32)
        if a["ratio"]:
            a["c_ape"] = W.dense(p + "attn_compressor_ape.weight", f32)
            a["c_norm"] = W.dense(p + "attn_compressor_norm.weight", f32)
        if a["ratio"] == 4 and self.c.get("indexer_top_k"):
            a["lid_ape"] = W.dense(p + "indexer_compressor_ape.weight", f32)
            a["lid_norm"] = W.dense(p + "indexer_compressor_norm.weight", f32)
        self._small[l] = a
        return a

    def _slab(self, key, ty, rows, cols, n):
        rb = Q.nbytes(ty, cols)
        nbytes = rb * rows * n
        s = self.slab.get(key)
        if s is None or s.nbytes < nbytes or self.slab_ty.get(key) != ty:
            self.slab[key] = cp.empty(nbytes, cp.uint8)
            self.slab_ty[key] = ty
            s = self.slab[key]
        return s

    def _xc_init(self):
        """VRAM expert cache: slots keyed by (layer, expert). A hit is a D2D copy."""
        mb = float(os.environ.get("KINDI_EXPERT_CACHE_MB", "0"))
        self._xcb = None
        if mb <= 0:
            return
        from collections import OrderedDict
        p = "blk.0."
        ne, tyg, _ = self.W.t[p + "ffn_gate_exps.weight"]
        rows, cols = int(ne[1]), int(ne[0])
        ned, tyd, _ = self.W.t[p + "ffn_down_exps.weight"]
        drows, dcols = int(ned[1]), int(ned[0])
        rg = Q.nbytes(tyg, cols) * rows
        rd = Q.nbytes(tyd, dcols) * drows
        per = 2 * rg + rd
        want = int(mb * 1e6)
        # the dense trunk uploads lazily, so init-time "free" is still ~the whole
        # card: reserve what the trunk will take (computed from the GGUF) plus
        # 1 GiB for the KV cache at 64K and kernel workspaces, and never exceed it
        dense = 0
        for name, (ne, ty, _) in self.W.t.items():
            if "_exps.weight" in name:
                continue
            n = 1
            for d in ne:
                n *= int(d)
            try:
                dense += int(Q.nbytes(ty, n))
            except Exception:
                dense += n * 4
        _, total = cp.cuda.runtime.memGetInfo()
        # the KV cache is context-sized (58 MB at 4K, 738 MB at 64K fp32): reserve it
        # explicitly instead of a fixed guess. DevEngine passes maxpos in first.
        kv = 0
        mp = int(getattr(self, "_maxpos_hint", 0) or 0)
        if mp > 0:
            hd = self.c["head_dim"]
            rows = sum(128 + ((mp // r + 16) if r else 0) for r in self.c["ratios"])
            kv = rows * hd * (2 if os.environ.get("KINDI_KV_F16", "0") == "1" else 4)
        budget = int(float(os.environ.get("KINDI_VRAM_BUDGET_MB", "0")) * 1e6)
        if budget > 0:
            # keep the whole process under a total VRAM target: the dense trunk is
            # fixed, 512 MB covers workspaces/chunk buffers, plus the KV cache
            cap = max(per, budget - dense - 512 * 10 ** 6 - kv)
            print("expert VRAM cache: total budget %d MB -> cache %d MB (dense %.2f GB, kv %d MB)"
                  % (budget // 10 ** 6, cap // 10 ** 6, dense / 1e9, kv // 10 ** 6), flush=True)
        else:
            reserve = int(float(os.environ.get("KINDI_EXPERT_CACHE_RESERVE_MB", "0")) * 1e6)
            if reserve <= 0:
                reserve = dense + 1536 * 10 ** 6 + kv
            cap = max(per, int(total) - reserve)
        if want > cap:
            print("expert VRAM cache: capping %d MB -> %d MB (%.1f GB card, %.2f GB dense)"
                  % (want // 10 ** 6, cap // 10 ** 6, total / 1e9, dense / 1e9), flush=True)
            want = cap
        self._xcn = max(1, want // per)
        self._xcb = {"g": cp.zeros(self._xcn * rg, cp.uint8),
                     "u": cp.zeros(self._xcn * rg, cp.uint8),
                     "d": cp.zeros(self._xcn * rd, cp.uint8)}
        self._xcrg, self._xcrd = rg, rd
        self._xcm = OrderedDict()     # (layer, expert) -> slot, admitted (second touch) only
        self._xccnt = {}              # (layer, expert) -> selections seen
        self._xcslot = 0              # next never-used slot
        self._xcfill = 0
        self._xcnoadmit = 0
        self._xchit = self._xcmiss = 0
        # per-layer frequency pinning (KINDI_HOT=1): count real decode selections,
        # then keep each layer's top-N resident for the rest of the run
        self._xpin = {}
        self._xpres = set()
        self._xtok = 0
        self._xrepin = int(os.environ.get("KINDI_HOT_REPIN", "32"))
        self._xhot = os.environ.get("KINDI_HOT", "0") == "1"
        # eviction policy: lru (default) or lfu (KINDI_XC_EVICT=lfu; SpecMD/
        # least-stale line of work - the literature is split, so it is opt-in
        # and must be measured on a real trace before becoming a default)
        self._xclfu = os.environ.get("KINDI_XC_EVICT", "lru") == "lfu"
        print("expert VRAM cache: %d slots (%.0f MB, %s victim)"
              % (self._xcn, self._xcn * per / 1e6, "lfu" if self._xclfu else "lru"), flush=True)

    def _xc_victim(self):
        """The resident key to evict: LRU (default) or LFU (oldest on ties)."""
        if not self._xclfu:
            return next(iter(self._xcm))
        best, bc = None, None
        for key in self._xcm:
            c = self._xccnt.get(key, 0)
            if bc is None or c < bc:
                best, bc = key, c
        return best

    def _xpin_build(self):
        """Pin each layer's most-selected experts to its own slot block."""
        n = self.c["n_layer"]
        per = max(1, self._xcn // n)
        pin = {}
        for l in range(n):
            rows = [(c, e) for (ll, e), c in self._xccnt.items() if ll == l]
            rows.sort(reverse=True)
            for rank, (c, e) in enumerate(rows[:per]):
                pin[(l, e)] = l * per + rank
        self._xpin = pin
        self._xpres = set()
        print("hot set: pinned %d experts (%d/layer) after %d decode steps"
              % (len(pin), per, self._xtok), flush=True)

    def _upload_experts(self, l, ids):
        """six experts (route order) -> gate/up/down device slabs: 3 parallel host copies
        + 3 async H2D (the per-expert upload_pinned path was 18 single-thread memcpys)."""
        p = "blk.%d." % l
        ne, tyg, off = self.W.t[p + "ffn_gate_exps.weight"]
        rows, cols = int(ne[1]), int(ne[0])
        ne, tyd, offd = self.W.t[p + "ffn_down_exps.weight"]
        drows, dcols = int(ne[1]), int(ne[0])
        nt = len(ids)
        wg = self._slab("g", tyg, rows, cols, nt)
        wu = self._slab("u", tyg, rows, cols, nt)
        wd = self._slab("d", tyd, drows, dcols, nt)
        t_acq0 = time.perf_counter()
        ptrs, miss = self.xs.acquire(l, ids)
        self.t_acq = getattr(self, "t_acq", 0.0) + (time.perf_counter() - t_acq0)
        # the slab is reused every layer: wait for the previous layer's kernels to
        # finish reading it before the copies overwrite it
        self.rt.hip.hipStreamSynchronize(ctypes.c_void_p(0))
        rg = Q.nbytes(tyg, cols) * rows
        rd = Q.nbytes(tyd, dcols) * drows
        t0 = time.perf_counter()
        t_cp = t_h2d = t_sy = 0.0
        tot_g = rg * nt
        tot_d = rd * nt
        if self._xcb is not None and nt <= self._xcn:
            slots, state = [], []          # state: "hit" | "fill" | "slab"
            if self._xhot:
                # hot set: count the real decode selections, pin the top-N per
                # layer once, then keep them resident (no cross-layer eviction)
                if l == 0:
                    self._xtok += 1
                if nt <= self.c["topk"]:
                    if len(self._xccnt) > 200000:
                        self._xccnt.clear()
                    for eid in ids:
                        key = (l, eid)
                        self._xccnt[key] = self._xccnt.get(key, 0) + 1
                if not self._xpin and self._xtok >= self._xrepin:
                    self._xpin_build()
                for eid in ids:
                    key = (l, eid)
                    s = self._xpin.get(key)
                    if s is None:
                        slots.append(-1)
                        state.append("slab")
                    elif key in self._xpres:
                        self._xchit += 1
                        slots.append(s)
                        state.append("hit")
                    else:
                        self._xpres.add(key)
                        self._xcfill += 1
                        slots.append(s)
                        state.append("fill")
            else:
              # VRAM expert cache: an expert enters VRAM only on its second selection
              # (one-shot experts go straight into the slab), a hit is a D2D copy, and
              # an eviction reuses the evicted key's own slot.
              for eid in ids:
                key = (l, eid)
                s = self._xcm.get(key)
                if s is not None:
                    self._xcm.move_to_end(key)
                    self._xccnt[key] = self._xccnt.get(key, 0) + 1   # real frequency for the LFU victim
                    self._xchit += 1
                    slots.append(s)
                    state.append("hit")
                    continue
                self._xcmiss += 1
                if len(self._xccnt) > 200000:
                    self._xccnt.clear()
                c = self._xccnt.get(key, 0) + 1
                self._xccnt[key] = c
                if c < 2:
                    self._xcnoadmit += 1
                    slots.append(-1)
                    state.append("slab")
                    continue
                if len(self._xcm) >= self._xcn:
                    s = self._xcm.pop(self._xc_victim())   # reuse the evicted slot
                else:
                    s = self._xcslot
                    self._xcslot = (s + 1) % self._xcn
                self._xcm[key] = s
                self._xcfill += 1
                slots.append(s)
                state.append("fill")
            # stage every host read at its own offset: reusing one pin buffer while
            # the async H2D is still reading it clobbers the in-flight copy
            ptr, cap = self.K._pin(2 * tot_g + tot_d)
            offs = (0, tot_g, 2 * tot_g)
            for m, nb in ((0, rg), (1, rg), (2, rd)):
                o = offs[m]
                for k in range(nt):
                    if state[k] != "hit":
                        self.plib.dsv4_pcopy(ctypes.c_void_p(ptr + o + k * nb),
                                             ctypes.c_void_p(ptrs[3 * k + m]), nb)
            t1 = time.perf_counter()
            for m, nb, nm in ((0, rg, "g"), (1, rg, "u"), (2, rd, "d")):
                buf = self._xcb[nm]
                slab = (wg, wu, wd)[m]
                o = offs[m]
                for k in range(nt):
                    if state[k] == "fill":
                        dst = int(buf.data.ptr) + slots[k] * nb
                    elif state[k] == "slab":
                        dst = int(slab.data.ptr) + k * nb
                    else:
                        continue
                    self.rt.hip.hipMemcpyAsync(
                        ctypes.c_void_p(dst), ctypes.c_void_p(ptr + o + k * nb),
                        ctypes.c_size_t(nb), self.memcpy_h2d, None)
            cp.cuda.Stream.null.synchronize()
            t2 = time.perf_counter()
            for m, (slab, nb) in enumerate(((wg, rg), (wu, rg), (wd, rd))):
                buf = self._xcb["gud"[m]]
                for k in range(nt):
                    if state[k] != "slab":
                        slab[k * nb:(k + 1) * nb] = buf[slots[k] * nb:(slots[k] + 1) * nb]
            t3 = time.perf_counter()
            t_cp += t1 - t0; t_h2d += t2 - t1; t_sy += t3 - t2
        elif os.environ.get("KINDI_STAGE") == "direct" and getattr(self.xs, "mapped", False):
            # DMA straight from the file mapping: no CPU gather, no pinned staging.
            # The driver pins the touched page-cache pages for the copy.
            for m, (slab, nb) in enumerate(((wg, rg), (wu, rg), (wd, rd))):
                for k in range(nt):
                    self.rt.hip.hipMemcpyAsync(
                        ctypes.c_void_p(int(slab.data.ptr) + k * nb),
                        ctypes.c_void_p(ptrs[3 * k + m]),
                        ctypes.c_size_t(nb), self.memcpy_h2d, self.cp_stream)
            self.rt.check(self.rt.hip.hipStreamSynchronize(self.cp_stream), "hipStreamSynchronize")
        elif os.environ.get("KINDI_STAGE", "pinned") == "pageable":
            # gather into a plain (pageable) host buffer, then let the driver's
            # bounce-buffer path do the H2D: measured 9-12 GB/s, where writing
            # our own pinned surface under GPU load runs at ~0.3 GB/s.
            total = 2 * tot_g + tot_d
            hb = getattr(self, "_hbuf", None)
            if hb is None or hb.nbytes < total:
                hb = self._hbuf = np.empty(total, np.uint8)
            hp = hb.ctypes.data
            off = 0
            for m, nb in enumerate((rg, rg, rd)):
                for k in range(nt):
                    self.plib.dsv4_pcopy(ctypes.c_void_p(hp + off + k * nb),
                                         ctypes.c_void_p(ptrs[3 * k + m]), nb)
                off += nb * nt
            t1 = time.perf_counter()
            v = np.frombuffer(hb, np.uint8)
            o = 0
            for slab, tot in ((wg, tot_g), (wu, tot_g), (wd, tot_d)):
                slab[:tot].set(v[o:o + tot])
                o += tot
            t2 = time.perf_counter()
            t_cp += t1 - t0
            t_h2d += t2 - t1
            t0 = t2
        else:
            ptr, cap = self.K._pin(2 * tot_g + tot_d)
            off = 0
            for m, (slab, nb) in enumerate(((wg, rg), (wu, rg), (wd, rd))):
                total = nb * nt
                for k in range(nt):
                    self.plib.dsv4_pcopy(ctypes.c_void_p(ptr + off + k * nb),
                                         ctypes.c_void_p(ptrs[3 * k + m]), nb)
                t1 = time.perf_counter()
                # copy stream: the H2D runs under the layer's attention already queued on stream 0
                self.rt.hip.hipMemcpyAsync(ctypes.c_void_p(int(slab.data.ptr)),
                                           ctypes.c_void_p(ptr + off),
                                           ctypes.c_size_t(total), self.memcpy_h2d, self.cp_stream)
                t2 = time.perf_counter()
                t_cp += t1 - t0
                t_h2d += t2 - t1
                off += total
                t0 = t2
            self.rt.check(self.rt.hip.hipStreamSynchronize(self.cp_stream), "hipStreamSynchronize")
            t3 = time.perf_counter()
            t_sy += t3 - t0
        self.t_up += t_cp + t_h2d + t_sy
        self.t_cp = getattr(self, "t_cp", 0.0) + t_cp
        self.t_h2d = getattr(self, "t_h2d", 0.0) + t_h2d
        self.t_sy = getattr(self, "t_sy", 0.0) + t_sy
        self.xs.release(l)
        return wg, wu, wd, tyg, tyd, miss

    def ffn(self, l, x, tok):
        a = self.m._attrs(l)
        c = self.c
        p = "blk.%d." % l
        logits = x.unsqueeze(0) @ a["gate"].float().T
        w, idx = R.route(logits, a["gate_bias"], a["tid2eid"], torch.tensor([tok]),
                         c["topk"], c["route_scale"])
        ids = [int(e) for e in idx[0]]
        # canonical reduction order: ascending expert id (EXPERT_CACHE INV-7).
        # verify() already sorts its pairs this way, so forward and verify agree.
        order = sorted(range(len(ids)), key=lambda k: ids[k])
        ids = [ids[k] for k in order]
        K = self.K
        n, fd, nt = c["hidden"], c["ff_exp"], c["topk"]
        wg, wu, wd, tyg, tyd, miss = self._upload_experts(l, ids)
        t0 = time.perf_counter()
        xq = cp.zeros(n, cp.int8)
        xs = cp.zeros(n // 32, cp.float32)
        xa = cp.zeros(n // 32, cp.int32)
        K.q8_into(cp.asarray(x.numpy().astype(np.float32)), n, xq, xs, xa)
        pslot = cp.arange(nt, dtype=cp.int32)
        ptok = cp.zeros(nt, cp.int32)
        pwt = cp.asarray(w[0][order].numpy().astype(np.float32))
        he = cp.zeros(nt * fd, cp.float32)
        hq = cp.zeros(nt * fd, cp.int8)
        hs = cp.zeros(nt * fd // 32, cp.float32)
        ha = cp.zeros(nt * fd // 32, cp.int32)
        parts = cp.zeros(nt * n, cp.float32)
        y = cp.zeros(n, cp.float32)
        K.gate_upT(tyg, wg, wu, fd, n, xq, xs, xa, pslot, ptok, nt, he, limit=c["swiglu"])
        K.q8_into(he, nt * fd, hq, hs, ha)
        K.downT(tyd, wd, n, fd, hq, hs, ha, pslot, nt, parts)
        K.combineT(parts, pwt, ptok, nt, n, 1, y)
        sg = self.gmv(p + "ffn_gate_shexp.weight", x, fd, n)
        su = self.gmv(p + "ffn_up_shexp.weight", x, fd, n)
        sg = cp.asarray(sg)
        su = cp.asarray(su)
        K.silu_mul_clamp(sg, su, sg, fd, c["swiglu"])
        shq = cp.zeros(fd, cp.int8)
        shs = cp.zeros(fd // 32, cp.float32)
        sha = cp.zeros(fd // 32, cp.int32)
        K.q8_into(sg, fd, shq, shs, sha)
        wsd, ne, tyd2 = self.dev(p + "ffn_down_shexp.weight")
        sh = cp.zeros(n, cp.float32)
        if tyd2 == 8:
            K.gemmT8B(wsd, n, fd, shq, shs, sh, 1, n)
        elif tyd2 == 1:
            K.gemmF16B(wsd, n, fd, sg, sh, 1, n)
        else:
            K.gemmKB(tyd2, wsd, n, fd, shq, shs, sha, sh, 1, n)
        self.t_exp += time.perf_counter() - t0
        return torch.from_numpy(cp.asnumpy(y)).float() + torch.from_numpy(cp.asnumpy(sh))

    def close(self):
        if self.xs is not None:
            self.xs.close()
        self.W.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get(
        "KINDI_DSV4_MODEL",
        r"E:\DeepSeek-V4-Flash-0731-K160-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf"))
    ap.add_argument("--ids", default="100")
    ap.add_argument("--max", type=int, default=2)
    ap.add_argument("--xs", type=float, default=28.0)
    a = ap.parse_args()
    ids = [int(v) for v in a.ids.split(",") if v.strip()]
    e = ResidentEngine(a.model, xstore_gb=a.xs)
    t0 = time.time()
    for step, tok in enumerate(ids[:a.max]):
        e.pos = step
        e.t_up = e.t_exp = 0.0
        t1 = time.time()
        lg = e.forward(tok)
        dt = time.time() - t1
        top = torch.topk(lg, 5)
        print("pos %d tok %d -> argmax %d top5 %s (%.2f s; upload %.2f, experts %.2f)"
              % (step, tok, int(top.indices[0]), top.indices.tolist(), dt, e.t_up, e.t_exp), flush=True)
    e.close()


if __name__ == "__main__":
    main()
