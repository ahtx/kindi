"""Kindi on Intel Arc: the Ternary-Bonsai models (qwen35 GGUF, PTQ1_0 matrices, Prism's folded Hadamard rotation) on
the qwen35 engine (kindi/arc/qwen35.py): the same graph, ternary products (kindi/arc/ternary.cl) and the rotation of
every folded product's input (y = H (s . x) / sqrt(HB) per block of HB values; the embedding rows s . (H w) /
sqrt(HB)). The GDN beta / alpha projections (fp32) read the normed rows before the rotation.

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import mmap
import os
import time

import numpy as np

from kindi.arc import qwen35 as Q
from kindi.arc import ze
from kindi.arc import fitctx
from kindi.gguf import GGUF

TER_CL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ternary.cl")
PTQ1_0, F32, BF16 = 143, 0, 30
PB = 28
TGEMV = os.environ.get("KINDI_ARC_TGEMV", "2")      # decode products: "2" gemv_ptq2 (default since w12), "1" gemv_ptq
LRF = "-ze-opt-large-register-file"


class PMat(object):
    """PTQ1_0 matrices of the same width, stacked by rows (the file's blocks, row-major)"""

    def __init__(self, dev, mod, parts, K):
        self.ty, self.K, self.mod = PTQ1_0, K, mod
        self.rows = sum(r for _, r in parts)
        self.w = dev.to_dev(np.concatenate([np.frombuffer(raw, np.uint8) for raw, _ in parts]))
        self.nbytes = self.w.nbytes

    def append(self, cl, nc, xq, xs, y, ystride, acc=0, rpw=4):
        k = self.mod.gemv_ptq2 if TGEMV == "2" else self.mod.gemv_ptq
        k.append(cl, ((self.rows + rpw - 1) // rpw,), (16 * rpw,), [
            self.w, self.rows, self.K, nc, xq, xs, y, ystride, acc])

    def gemmp(self, cl, T, xb, st, y, ystride, acc=0):
        self.mod.gemm_ptq.append(cl, ((T + 63) // 64, (self.rows + 127) // 128), (128,), [
            self.w, self.rows, self.K, xb, T, T, st, y, ystride, acc])


class Model(Q.Model):
    def __init__(self, path, ctx=65536, dev=None, mtp=False, log=print):
        t0 = time.time()
        self.dev = dev = dev or ze.Device()
        self.g = g = GGUF(path)
        kv = g.kv
        if kv.get("general.architecture") != "qwen35":
            raise ValueError("not a qwen35 file")
        a = lambda k: kv["qwen35." + k]               # noqa: E731
        self.nextn = int(kv.get("qwen35.nextn_predict_layers", 0) or 0)
        self.L = a("block_count") - self.nextn
        self.H, self.F = a("embedding_length"), a("feed_forward_length")
        self.interval = a("full_attention_interval")
        self.NH, self.NKV, self.HD = a("attention.head_count"), a("attention.head_count_kv"), a("attention.key_length")
        self.RD, self.base = a("rope.dimension_count"), a("rope.freq_base")
        self.eps = float(a("attention.layer_norm_rms_epsilon"))
        self.NK, self.DK, self.NV = a("ssm.group_count"), a("ssm.state_size"), a("ssm.time_step_rank")
        self.DV = a("ssm.inner_size") // self.NV
        self.C = 2 * self.NK * self.DK + self.NV * self.DV
        self.ctx = ctx
        self.fh = open(path, "rb")
        self.mm = mmap.mmap(self.fh.fileno(), 0, access=mmap.ACCESS_READ)
        self.t = {n: (ne, ty, g.data_start + off) for n, ne, ty, off in g.tensors}
        self.k = dev.build(Q.CL, "-DMAXQ=%d" % (Q.TMAX * self.NH // self.NKV))
        self.kqm = dev.build(Q.KQ.KQ_CL)
        self.ka = dev.build(Q.ATTN_CL, Q.attn_options(fax=self._fax()))
        self.kg = dev.build(Q.GDN_CL, "-ze-opt-large-register-file")
        self.kt = dev.build(TER_CL, LRF)          # gemm_ptq keeps two accumulator sets
        # the rotation: block size and one sign vector per folded input width
        self.HB = int(kv["prism.hadamard.block_size"])
        widths = [int(w) for w in kv["prism.hadamard.sign_widths"]]
        vals = np.asarray(kv["prism.hadamard.sign_values"], np.float32)
        assert vals.size == sum(widths), (vals.size, widths)
        self.signs, o = {}, 0
        for w in widths:
            self.signs[w] = dev.to_dev(vals[o:o + w])
            o += w
        ne, ty, _ = self.t["token_embd.weight"]
        assert ty == PTQ1_0, ty
        self.V = ne[1]
        self.embw = dev.to_dev(np.frombuffer(self.raw("token_embd.weight"), np.uint8))
        self.out = self.mat(["output.weight"] if "output.weight" in self.t else ["token_embd.weight"])
        self.out_norm = self.f32("output_norm.weight")
        self.layers = [self.layer(l) for l in range(self.L)]
        self.mtp = None
        self.ctx = fitctx.fit(self, self.ctx, log=log, name=os.path.basename(path))
        self._buffers()
        wide = max(self.F, 2 * self.H, self.NV * self.DV, self.NH * self.HD)
        T = (max(Q.TP, Q.TMAX) + 31) // 32 * 32
        self.xf, self.xr = dev.alloc(4 * T * wide), dev.alloc(4 * T * wide)
        self.st = dev.alloc(4 * (T * wide // 128 + 64))
        self.graphs = {}
        if log:
            log("arc: %s loaded: %.2f GB on the card in %.0f s (ternary, Hadamard block %d)" % (
                os.path.basename(path), dev.allocated / 1e9, time.time() - t0, self.HB))

    # ---------------------------------------------------------------- loading
    def raw(self, name):
        ne, ty, off = self.t[name]
        n = int(np.prod(ne))
        nbytes = n * 4 if ty == F32 else n * 2 if ty == BF16 else n // 128 * PB
        assert ty in (F32, BF16, PTQ1_0), (name, ty)
        return self.mm[off:off + nbytes]

    def f32(self, name):
        ne, ty, _ = self.t[name]
        if ty == BF16:
            return self.dev.to_dev((np.frombuffer(self.raw(name), np.uint16).astype(np.uint32) << 16).view(np.float32))
        return self.dev.to_dev(np.frombuffer(self.raw(name), np.float32))

    def mat(self, names):
        parts = [(self.raw(n), self.t[n][0][1]) for n in names]
        assert all(self.t[n][1] == PTQ1_0 for n in names), names
        m = PMat(self.dev, self.kt, parts, self.t[names[0]][0][0])
        return [(m, 0)] if len(names) > 1 else (m, 0)

    def layer(self, l, attn=None):
        p = "blk.%d." % l
        Lr = {"attn_norm": self.f32(p + "attn_norm.weight"), "ffn_norm": self.f32(p + "post_attention_norm.weight"),
              "attn": (l + 1) % self.interval == 0 if attn is None else attn}
        if Lr["attn"]:
            names = [p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"]
            Lr["qn"], Lr["kn"] = self.f32(p + "attn_q_norm.weight"), self.f32(p + "attn_k_norm.weight")
            Lr["o"] = self.mat([p + "attn_output.weight"])
            Lr["in"] = self.mat(names)
            Lr["ws"] = Lr["in"][0][0].rows
        else:
            names = [p + "attn_qkv.weight", p + "attn_gate.weight"]
            Lr["cw"] = self.f32(p + "ssm_conv1d.weight")
            Lr["ssm_a"], Lr["dtb"] = self.f32(p + "ssm_a"), self.f32(p + "ssm_dt.bias")
            Lr["nw"] = self.f32(p + "ssm_norm.weight")
            Lr["o"] = self.mat([p + "ssm_out.weight"])
            Lr["in"] = self.mat(names)
            beta, alpha = self.f32raw(p + "ssm_beta.weight"), self.f32raw(p + "ssm_alpha.weight")
            Lr["ab"] = self.dev.to_dev(np.concatenate([beta, alpha]))          # [2 NV][H], beta first
            Lr["ws"] = Lr["in"][0][0].rows + 2 * self.NV
        Lr["gu"] = self.mat([p + "ffn_gate.weight", p + "ffn_up.weight"])
        Lr["down"] = self.mat([p + "ffn_down.weight"])
        return Lr

    def f32raw(self, name):
        ne, ty, _ = self.t[name]
        if ty == BF16:
            v = (np.frombuffer(self.raw(name), np.uint16).astype(np.uint32) << 16).view(np.float32)
        else:
            v = np.frombuffer(self.raw(name), np.float32)
        return v.reshape(ne[1], ne[0])

    # ---------------------------------------------------------------- debugging: layer 0's intermediates
    dbg = None                                        # [(name, buffer, nbytes)] while recording a debug graph

    def _tap(self, cl, name, buf, nbytes):
        if self.dbg is not None and getattr(self, "_cur", -1) == 0:
            b = self.dev.alloc(nbytes)
            self.dev.copy(b, buf, nbytes, cl=cl)
            self.dbg.append((name, b, nbytes))

    def _layer(self, cl, Lr, T, h, prm, ai, gi, hist):
        self._cur = self.layers.index(Lr) if Lr in self.layers else -1
        Q.Model._layer(self, cl, Lr, T, h, prm, ai, gi, hist)

    def debug0(self, ids):
        """layer 0's intermediates for tokens ids from position 0: {name: float32 array} (a debugging aid)"""
        T = len(ids)
        self.reset()
        self.dbg = []
        g = self.record(T)
        self.dev.upload(self.prm, np.asarray([0] + list(ids), np.int32))
        g.run()
        out = {"%02d_%s" % (i, n): self.dev.download(b, np.float32, nb // 4) for i, (n, b, nb) in enumerate(self.dbg)}
        for _, b, _ in self.dbg:
            self.dev.free(b)
        self.dbg = None
        self.graphs.clear()
        self.reset()
        return out

    # ---------------------------------------------------------------- the ternary activation path
    def _had(self, cl, T, x, y, n, post=0):
        self.kt.k_had.append(cl, (n // self.HB, T), (256,), [x, y, n, self.signs[n], self.HB, post])

    def _embed(self, cl, T, prm, out):
        self.kt.k_embed_ptq.append(cl, (T,), (256,), [self.embw, self.H, prm, out])
        self._cur = 0
        self._tap(cl, "embed_raw", out, 4 * T * self.H)
        self._had(cl, T, out, out, self.H, post=1)
        self._tap(cl, "embed", out, 4 * T * self.H)

    def _norm_in(self, cl, T, h, w, prompt=True):
        H = self.H
        self.k.k_rmsq.append(cl, (T,), (H // 16,), [h, w, self.eps, H, None, self.xs, self.xf, H, None])  # xq: after the rotation
        self._tap(cl, "norm_x", self.xf, 4 * T * H)
        self._had(cl, T, self.xf, self.xr, H)
        self._tap(cl, "norm_rot", self.xr, 4 * T * H)
        Q.Model._acts(self, cl, T, self.xr, H)

    def _proj_in(self, cl, Lr, T, ws):
        if "ab" in Lr:                                    # beta | alpha from the normed rows before the rotation
            n = 2 * self.NV * T
            self.kt.k_mm_f32.append(cl, ((n + 3) // 4,), (64,), [
                Lr["ab"], 2 * self.NV, self.H, self.xf, self.H, T, self.proj.at(4 * (ws - 2 * self.NV)), ws])
        for m, c0 in Lr["in"]:
            self._mm(cl, m, T, self.proj.at(4 * c0), ws)
        self._tap(cl, "proj", self.proj, 4 * T * ws)

    def _acts(self, cl, T, x, n):
        Lr = self.layers[self._cur] if 0 <= getattr(self, "_cur", -1) < len(self.layers) else None
        if Lr is not None and not Lr["attn"] and self.NV > self.NK and x is self.o:
            # the Bonsai files' ssm_out reads the GDN output in the grouped v-head order (Kindi's CPU engine does
            # the same permutation, kcpu.c)
            m = T * self.NV * self.DV
            self.kt.k_vperm.append(cl, ((m + 255) // 256,), (256,), [x, self.xf, self.NV, self.NK, self.DV, T])
            x = self.xf
        self._had(cl, T, x, self.xr, n)
        self._tap(cl, "mix_rot", self.xr, 4 * T * n)
        Q.Model._acts(self, cl, T, self.xr, n)

    def _swiglu(self, cl, T):
        n = T * self.F
        self._tap(cl, "gu", self.gu, 4 * T * 2 * self.F)
        self.kt.k_swiglu_f.append(cl, ((n + 255) // 256,), (256,), [self.gu, self.F, T, self.xr])
        self._tap(cl, "swiglu", self.xr, 4 * T * self.F)
        self._had(cl, T, self.xr, self.xr, self.F)
        self._tap(cl, "swiglu_rot", self.xr, 4 * T * self.F)
        Q.Model._acts(self, cl, T, self.xr, self.F)
        return True

    def _mm(self, cl, m, T, y, ystride, acc=0):
        if T > Q.TMAX:
            if self._st_fresh != (T, m.K):
                n = T * (m.K // 128)
                self.kt.k_sum128.append(cl, ((n + 255) // 256,), (256,), [self.xb, T, m.K, T, self.st])
                self._st_fresh = (T, m.K)
            m.gemmp(cl, T, self.xb, self.st, y, ystride, acc)
        else:
            m.append(cl, T, self.xq, self.xs, y, ystride, acc)
