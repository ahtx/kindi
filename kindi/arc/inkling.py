"""Inkling 2 Mini (GGUF inkling2_loop) on an Intel Arc card, every weight on the card (first version: calls of
T = 1 .. TMAX tokens through the matrix-vector kernels; prompts in chunks of TMAX).

The model is the one of Kindi's CPU engine (kindi/inkling2_cpu.c) and of the numpy reference
(kindi/arc/inkling_ref.py): 24 physical layers visited 48 times (6, then 6-17 three times, then 18-23), every visit with
its own K / V cache and short-convolution state; passes 2 and 3 of the core get a message from the previous pass.
One call is one recorded Level Zero command list (per T); the position and the token ids are written to a parameter
block before each replay, so the list is replayed at any position. Kernels: kindi/arc/inkling.cl (products, mixes,
controllers, convolutions, router, experts, head) and kindi/arc/ikattn.cl (attention).

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import mmap
import os
import time

import numpy as np

from kindi.arc import ze
from kindi.arc import fitctx
from kindi.arc.inkling_ref import (F32, Q8_0, Q5_K, BF16, NVFP4, D, FF, NH, NKV, HD, NREL, QDIM, GQA, NE, NU, NL,
                                   CORE0, CORE1, NPASS, BLOCK, EPS, EXPS, VU, SWA, FP4, nbytes)
from kindi.gguf import GGUF

HERE = os.path.dirname(os.path.abspath(__file__))
CL, ACL = os.path.join(HERE, "inkling.cl"), os.path.join(HERE, "ikattn.cl")
NVDEC_CL = os.path.join(HERE, "ink_nvdecode.cl")
NVQUANT_CL = os.path.join(HERE, "ink_nvquant.cl")
NVPF_CL = os.path.join(HERE, "ink_nvprompt.cl")
XMX_ATTN_CL = os.path.join(HERE, "ikattn_xmx.cl")
HEAD_CL = os.path.join(HERE, "ikhead.cl")
CONV_CL = os.path.join(HERE, "ikconv.cl")
CONV_ROWS = 32                     # CONV_ROWS in ikconv.cl
LRF = "-ze-opt-large-register-file"     # (ikattn.cl: the 8-query prompt attention keeps 8 x 16 floats per work-item)
TMAX = 8                     # decode / verify calls: the matrix-vector kernels (1 .. 8 columns)
# prompt chunks (T > TMAX): bf16 products on the matrix units (dense: kq.cl gemmb; experts: gathered tiles)
TP = int(os.environ.get("KINDI_ARC_IK_TP", "256"))
SPL = int(os.environ.get("KINDI_ARC_IK_SPL", "256"))     # attention: key positions per split (decode)
SPL_PF = 1024                                             # (prompt chunks)
NVIRT = NL + (NPASS - 1) * (CORE1 - CORE0)                # 48 layer visits
NCOLS = (1, 2, 3, 4, 5, 6, 8)
HEAD_TILE = 1024


def visits():
    """(visit il, physical layer ip, pass) in order"""
    out = [(il, il, 0) for il in range(CORE0)]
    for ps in range(NPASS):
        for ip in range(CORE0, CORE1):
            out.append((ip if ps == 0 else NL + (ps - 1) * (CORE1 - CORE0) + (ip - CORE0), ip, ps))
    out += [(il, il, 0) for il in range(CORE1, NL)]
    return out


class Q8M(object):
    """a Q8_0 matrix [R, K] on the card (planes QS int8 [R][K], DW fp16 [R][K / 32])"""

    def __init__(self, dev, raw, R, K, km):
        b = np.frombuffer(raw, np.uint8).reshape(R * K // 32, 34)
        self.QS, self.DW = dev.to_dev(np.ascontiguousarray(b[:, 2:])), dev.to_dev(np.ascontiguousarray(b[:, :2]))
        self.R, self.K, self.km = R, K, km

    def append(self, cl, T, xq, xs, y, ystride, acc=0):
        nc = T if T in NCOLS else 8
        assert T <= 8
        getattr(self.km, "ik_q80_%d" % nc).append(cl, ((self.R + 3) // 4,), (64,), [
            self.QS, self.DW, self.R, self.K, xq, xs, y, ystride, acc])

    def gemmb(self, cl, T, xb, y, ystride, acc=0):
        """the product on bf16 rows xb [T][K] (moe.cl gemmb_q80, the kq.cl 64-token tiles)"""
        self.km.gemmb_q80.append(cl, ((T + 63) // 64, (self.R + 127) // 128), (128,), [
            self.QS, self.DW, self.R, self.K, xb, T, T, y, ystride, acc])


class Model(object):
    def __init__(self, path, ctx=16384, dev=None, log=print):
        t0 = time.time()
        self.dev = dev = dev or ze.Device()
        g = GGUF(path)
        if g.kv.get("general.architecture") != "inkling2_loop":
            raise ValueError("not an inkling2_loop file")
        self.fh = open(path, "rb")
        self.mm = mmap.mmap(self.fh.fileno(), 0, access=mmap.ACCESS_READ)
        self.t = {n: (ne, ty, g.data_start + off) for n, ne, ty, off in g.tensors}
        self.ctx = ctx
        self.prompt_chunk = TP
        b70 = getattr(dev, "device_id", None) == 0xe223
        self.b70_tuned = b70
        self.situ_gather = os.environ.get("KINDI_ARC_IK_SITU_GATHER", "0") == "1"
        self.khead = None
        head_tiles = os.environ.get("KINDI_ARC_IK_HEAD_TILES", "auto")
        if head_tiles == "1" or (head_tiles == "auto" and b70):
            try:
                self.khead = dev.build(HEAD_CL)
            except ze.ZeError:
                if head_tiles == "1":
                    raise
        self.reuse_layer_inputs = os.environ.get("KINDI_ARC_IK_REUSE_LAYER_INPUTS", "1" if b70 else "0") == "1"
        xmx_mode = os.environ.get("KINDI_ARC_IK_ATTN_XMX", "auto")
        xmx_attention = xmx_mode == "1"
        try:
            self._build_kernels(b70, xmx_attention)
        except ze.ZeError:
            if not b70:
                raise
            self._build_kernels(False, xmx_attention)
            self.b70_tuned = False
        self.kconv = None
        conv_tiles = os.environ.get("KINDI_ARC_IK_CONV_TILES", "auto")
        if conv_tiles == "1" or (conv_tiles == "auto" and self.b70_tuned):
            try:
                self.kconv = dev.build(CONV_CL)
            except ze.ZeError:
                if conv_tiles == "1":
                    raise
        self.kax = None
        auto_xmx = xmx_mode == "auto" and self.b70_tuned and self.block_values
        xmx_values = os.environ.get("KINDI_ARC_IK_ATTN_XMX_V", "1" if auto_xmx else "0") == "1"
        if xmx_attention or (auto_xmx and xmx_values):
            from kindi.arc.qwen4 import Q8_CL
            xmx_options = LRF
            if xmx_values:
                xmx_options += " -DIK_XMX_VALUES=1"
            if self.block_values:
                xmx_options += " -DIK_BLOCK_VALUES=1"
            try:
                self.ksplit = dev.build(Q8_CL, LRF).k_q80_split
                self.kax = dev.build(XMX_ATTN_CL, xmx_options)
            except ze.ZeError:
                if xmx_attention:
                    raise
        k = self.k
        self.embd = Q8M(dev, self.raw("token_embd.weight"), self.t["token_embd.weight"][0][1], D, k)
        self.embd_norm = self.vec("token_embd_norm.weight")
        self.head = Q8M(dev, self.raw("output.weight", VU * D), VU, D, k)
        self.out_norm, self.out_q = self.vec("output_norm.weight"), self.vec("output_res_query.weight")
        self.L = []
        for ip in range(NL):
            self.L.append(self.layer(ip))
            if log and (ip + 1) % 6 == 0:
                log("arc: inkling %d / %d layers, %.2f GB on the card, %.0f s" % (ip + 1, NL, dev.allocated / 1e9,
                                                                                  time.time() - t0))
        self.decode_swa_width = SPL
        if self.b70_tuned and SPL == 256:
            shorter_swa = os.environ.get("KINDI_ARC_IK_DECODE_SWA128")
            if shorter_swa == "1" or (shorter_swa is None and self.block_values):
                default_width = "128" if shorter_swa == "1" else "48"
                self.decode_swa_width = int(os.environ.get("KINDI_ARC_IK_DECODE_SWA_WIDTH", default_width))
                if self.decode_swa_width not in (48, 64, 128):
                    raise ValueError("KINDI_ARC_IK_DECODE_SWA_WIDTH must be 48, 64, or 128")
        if auto_xmx and self.kax is not None and not fitctx.fits_buffers(self):
            self.kax = None
        self.ctx = fitctx.fit(self, self.ctx, log=log, name=os.path.basename(path))
        self.fast_prompt_checkpoint = False
        if b70 and "KINDI_ARC_IK_TP" not in os.environ:
            self.prompt_chunk = fitctx.fit_prompt_chunk(self, 1024)
            if self.b70_tuned:
                self.prompt_chunk = fitctx.fit_prompt_chunk(self, 1536)
            if (self.b70_tuned and self.kax is not None and xmx_values
                    and os.environ.get("KINDI_ARC_IK_EDIT_PREFIX", "1") == "1"
                    and os.environ.get("KINDI_ARC_IK_CAPTURE_MID_CHUNK", "1") == "1"
                    and os.environ.get("KINDI_ARC_IK_SITU_GATHER", "1") == "1"):
                self._fit_fast_prompt()
        if os.environ.get("KINDI_ARC_IK_NV_EXPAND_DOWN", "0") == "1":
            self._expand_nvfp4_down(log)
        self._buffers()
        self.graphs = {}
        self._capture_graph = None
        if log:
            log("arc: %s loaded: %.2f GB on the card in %.0f s (prompt chunk %d)" % (
                os.path.basename(path), dev.allocated / 1e9, time.time() - t0, self.TB))
            if self.khead is not None:
                log("arc: Inkling tiled output-token selection enabled")
            if self.kconv is not None:
                log("arc: Inkling tiled prompt convolution enabled")
            if self.decode_swa_width != SPL:
                log("arc: Inkling %d-key sliding-window decode splits enabled" % self.decode_swa_width)
            if self.kax is not None:
                log("arc: Inkling XMX prompt attention enabled (%s)"
                    % ("scores and values" if xmx_values else "scores"))

    def _fit_fast_prompt(self):
        preferred = 2048
        order = visits()
        swa_visits = sum(self.L[ip]["swa"] for _, ip, _ in order)
        # Two checkpoints, each with FP16 key/value rings and four FP32 convolution histories per visit.
        ring_bytes = swa_visits * 4 * (SWA + preferred) * GQA
        history_bytes = len(order) * 24 * (GQA + D)
        gather = self.situ_gather
        self.situ_gather = True
        self.prompt_chunk = fitctx.fit_prompt_chunk(self, preferred, 2 * (ring_bytes + history_bytes))
        self.fast_prompt_checkpoint = self.prompt_chunk == preferred
        self.situ_gather = self.fast_prompt_checkpoint or gather

    # ---------------------------------------------------------------- loading
    def _build_kernels(self, tuned, xmx_attention):
        dev = self.dev
        default = "1" if tuned else "0"
        self.f32_tile = os.environ.get("KINDI_ARC_IK_F32_TILE", default) == "1"
        self.BTE = 64 if os.environ.get("KINDI_ARC_IK_BTE64", default) == "1" else 32
        expert_options = "-DBTE=64" if self.BTE == 64 else ""
        self.k = dev.build(CL, expert_options)
        attn_options = LRF
        if os.environ.get("KINDI_ARC_IK_BLOCK_KEYS", default) == "1":
            attn_options += " -DIK_BLOCK_KEYS=1"
        if os.environ.get("KINDI_ARC_IK_ATTN_REL_VECTOR", "0") == "1":
            attn_options += " -DIK_PF_REL_VECTOR=1"
        self.block_values = os.environ.get("KINDI_ARC_IK_BLOCK_VALUES", "0" if xmx_attention else default) == "1"
        if self.block_values:
            attn_options += " -DIK_BLOCK_VALUES=1"
        self.ka = dev.build(ACL, attn_options)
        dot = os.environ.get("KINDI_ARC_IK_NV_DOT", default) == "1"
        fused_gu = os.environ.get("KINDI_ARC_IK_NV_FUSED_GU", "0") == "1"
        nvdec_options = "-DIK_NV_PACKED_FP4=1" if os.environ.get("KINDI_ARC_IK_NV_PACKED_FP4", default) == "1" else ""
        nvdec = dev.build(NVDEC_CL, nvdec_options) if dot or fused_gu else None
        self.nvdecode = nvdec.ik_nv_pairs_dot if dot else self.k.ik_nv_pairs
        self.nvgate = nvdec.ik_nv_gate_up_dot if fused_gu else None
        fused_quant = os.environ.get("KINDI_ARC_IK_NV_FUSED_QUANT", "0") == "1"
        self.nvquant = dev.build(NVQUANT_CL, nvdec_options).ik_nv_gate_up_quant if fused_quant else None
        self.nvprompt_rows = 128
        self.nvprompt = self.k.ik_gemmg_nv
        if os.environ.get("KINDI_ARC_IK_NV_PROMPT_VECTOR", default) == "1":
            if os.environ.get("KINDI_ARC_IK_NV_PROMPT_ROWS", "128") == "64":
                self.nvprompt_rows = 64
                expert_options = (expert_options + " -DIK_NV_PROMPT_ROWS=64").lstrip()
            self.nvprompt = dev.build(NVPF_CL, expert_options).ik_gemmg_nv_vector

    def _expand_nvfp4_down(self, log):
        """Keep original prompt weights and expand only the decode down matrices' four-bit codes."""
        total = fitctx.card_bytes(self.dev)
        layers = [(layer, self.t["blk.%d.ffn_down_exps.weight" % ip])
                  for ip, layer in enumerate(self.L) if layer["dn_ty"] == NVFP4]
        extra = sum(int(np.prod(shape)) for _, (shape, _, _) in layers)
        if not layers:
            return
        if total is None or self.dev.allocated + extra + fitctx.buffer_cost(self, self.ctx) + fitctx.reserve_bytes(total) > total:
            if log:
                log("arc: expanded Inkling decode weights do not fit the current context and prompt workspace")
            return
        self.nvdown = self.dev.build(NVDEC_CL).ik_nv_pairs_expanded
        lut = FP4.astype(np.int8)
        for layer, (shape, _, offset) in layers:
            blocks = int(np.prod(shape)) // 64
            data = np.frombuffer(self.mm, np.uint8, 36 * blocks, offset).reshape(blocks, 36)
            expanded = np.empty((blocks, 4, 16), dtype=np.int8)
            for first in range(0, blocks, 1 << 17):
                chunk = data[first:first + (1 << 17), 4:].reshape(-1, 4, 8)
                values = expanded[first:first + len(chunk)]
                values[:, :, :8], values[:, :, 8:] = lut[chunk & 15], lut[chunk >> 4]
            layer["dn_i8"] = self.dev.to_dev(expanded)
        if log:
            log("arc: %.2f GB of expanded Inkling decode weights" % (extra / 1e9))

    def raw(self, name, n=None):
        ne, ty, off = self.t[name]
        return self.mm[off:off + nbytes(ty, int(np.prod(ne)) if n is None else n)]

    def has(self, name):
        return name in self.t

    def vec(self, name):
        """an F32 or BF16 tensor as fp32 on the card"""
        ne, ty, _ = self.t[name]
        a = np.frombuffer(self.raw(name), np.uint8)
        a = a.view(np.float32) if ty == F32 else (a.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        return self.dev.to_dev(np.ascontiguousarray(a))

    def host(self, name):
        """an F32 tensor in host memory (fp32, flat)"""
        assert self.t[name][1] == F32, name
        return np.frombuffer(self.raw(name), np.float32)

    def bf16(self, name):
        ne, ty, _ = self.t[name]
        assert ty == BF16, (name, ty)
        return self.dev.to_dev(np.frombuffer(self.raw(name), np.uint16).copy())

    def q8(self, name):
        ne, ty, _ = self.t[name]
        assert ty == Q8_0, (name, ty)
        return Q8M(self.dev, self.raw(name), ne[1], ne[0], self.k)

    def layer(self, ip):
        p = "blk.%d." % ip
        L = {"swa": ip % BLOCK != 5}
        for n in ("attn_q", "attn_k", "attn_v", "attn_output", "attn_gate", "attn_rel"):
            L[n] = self.q8(p + n + ".weight")
        L["sink"] = self.bf16(p + "attn_sink_proj.weight")
        for n in ("attn_q_clip", "attn_rel_clip", "attn_rel_bias", "attn_k_conv", "attn_v_conv", "attn_post_conv",
                  "ffn_post_conv", "ffn_res_query", "ffn_norm", "ffn_gate_inp"):
            L[n] = self.vec(p + n + ".weight")
        L["bias"] = self.vec(p + "exp_probs_b.bias")
        if L["swa"]:
            L["attn_norm"] = self.vec(p + "attn_norm.weight")
        else:
            for n in ("attn_q_inp_norm", "attn_k_inp_norm", "attn_v_inp_norm"):
                L[n] = self.vec(p + n + ".weight")
            L["kcp"], L["vcp"] = self.bf16(p + "attn_k_conv_proj.weight"), self.bf16(p + "attn_v_conv_proj.weight")
        L["resq"] = self.vec(p + "attn_res_query.weight") if self.has(p + "attn_res_query.weight") else None
        # experts: gate | up [E][2 FF][D], down [E][D][FF]
        ne, ty, off = self.t[p + "ffn_gate_up_exps.weight"]
        L["gu_ty"] = ty
        if ty == NVFP4:
            b = np.frombuffer(self.raw(p + "ffn_gate_up_exps.weight"), np.uint8).reshape(-1, 36)
            L["gu"] = (self.dev.to_dev(np.ascontiguousarray(b[:, :4])), self.dev.to_dev(np.ascontiguousarray(b[:, 4:])))
            L["gu_sc"] = self.vec(p + "ffn_gate_up_exps.scale")
        elif ty == Q5_K:
            L["gu"] = self.dev.to_dev(np.frombuffer(self.raw(p + "ffn_gate_up_exps.weight"), np.uint8).copy())
        else:
            raise ValueError("gate_up type %d" % ty)
        ne, ty, off = self.t[p + "ffn_down_exps.weight"]
        L["dn_ty"] = ty
        if ty == NVFP4:
            b = np.frombuffer(self.raw(p + "ffn_down_exps.weight"), np.uint8).reshape(-1, 36)
            L["dn"] = (self.dev.to_dev(np.ascontiguousarray(b[:, :4])), self.dev.to_dev(np.ascontiguousarray(b[:, 4:])))
            L["dn_sc"] = self.vec(p + "ffn_down_exps.scale")
        elif ty == Q8_0:
            b = np.frombuffer(self.raw(p + "ffn_down_exps.weight"), np.uint8).reshape(-1, 34)
            L["dn"] = (self.dev.to_dev(np.ascontiguousarray(b[:, 2:])), self.dev.to_dev(np.ascontiguousarray(b[:, :2])))
        else:
            raise ValueError("down type %d" % ty)
        if CORE0 <= ip < CORE1:
            L["msgq"] = self.vec(p + "loop_msg_query.weight")
            L["ctrl"] = []
            for c in ("q", "k", "v", "ffn"):
                for part in ("down", "gain", "forget"):
                    assert self.t[p + "loop_%s_ctrl_%s.weight" % (c, part)][1] == F32
                gf = np.concatenate([self.host(p + "loop_%s_ctrl_gain.weight" % c),
                                     self.host(p + "loop_%s_ctrl_forget.weight" % c)])
                L["ctrl"].append((self.vec(p + "loop_%s_ctrl_down.weight" % c), self.dev.to_dev(gf)))
        return L

    def _buffers(self):
        d = self.dev
        self.TB = T = max(TMAX, self.prompt_chunk)
        f = lambda n: d.alloc(4 * n)                  # noqa: E731
        P = T * NU
        self.prm = d.alloc(4 * (T + 8))
        self.cur, self.pre, self.o = f(T * D), f(T * D), f(T * D)
        self.inpsa = self.cur if self.reuse_layer_inputs else f(T * D)
        self.ffninp = self.cur if self.reuse_layer_inputs else f(T * D)
        self.blk, self.blk_pre, self.bank, self.bank_out = f(8 * T * D), f(8 * T * D), f(4 * T * D), f(T * D)
        self.msg = f(T * 4 * D)
        self.insb = f(3 * T * D)                      # the three projection inputs [3][TMAX][D]
        self.ins = [self.insb.at(4 * c * T * D) for c in range(3)]
        self.xq, self.xs = d.alloc(T * 2 * D), f(T * 2 * D // 32)
        self.xq3 = [(d.alloc(T * D), f(T * D // 32)) for _ in range(3)]
        self.q, self.g = f(T * QDIM), f(T * QDIM)
        if self.kax is not None:
            self.qhi, self.qlo = d.alloc(2 * T * QDIM), d.alloc(2 * T * QDIM)
        self.kx, self.vx, self.r = f(T * GQA), f(T * GQA), f(T * NH * NREL)
        if self.kconv is not None:
            self.conv_seeds = f(3 * max(D, GQA) * ((T + CONV_ROWS - 1) // CONV_ROWS))
        self.sinks, self.kd, self.vd = f(T * NH), f(T * NKV * 4), f(T * NKV * 4)
        self.att = f(T * QDIM)
        self.ffnin = f(T * D)
        self.ctrl_in, self.ctrl_g, self.gf = f(T * 2 * D), f(T * 64), f(T * 2 * D)
        self.probs, self.ids, self.wts = f(T * NE), d.alloc(4 * P), f(P)
        self.gu, self.hh, self.ye = f(P * 2 * FF), f(P * FF), f(P * D)
        self.hq, self.hs = d.alloc(P * FF), f(P * FF // 32)
        self.logits = f(TMAX * VU)
        self.top, self.gap = d.alloc(4 * TMAX), f(TMAX)
        if self.khead is not None:
            self.head_tiles = (VU + HEAD_TILE - 1) // HEAD_TILE
            self.head_partial = f(4 * TMAX * self.head_tiles)
        self.nsp_full = (self.ctx + SPL - 1) // SPL
        self.nsp_swa = (SWA + SPL - 1) // SPL
        self.nsp_swa_decode = (SWA + self.decode_swa_width - 1) // self.decode_swa_width
        self.nsp_full_pf = (self.ctx + SPL_PF - 1) // SPL_PF
        partials = max(TMAX * max(self.nsp_full, self.nsp_swa), self.nsp_swa_decode,
                       T * max(2, self.nsp_full_pf))
        self.part = f(partials * NH * (HD + 2))
        # prompt chunks: bf16 rows, the expert tiles
        self.xb = d.alloc(2 * T * max(QDIM, D))
        self.xg = d.alloc(2 * P * D)
        self.exb = None if self.situ_gather else d.alloc(2 * P * FF)
        self.maxtiles = (P + self.BTE - 1) // self.BTE + NE
        self.plist, self.tiles = d.alloc(4 * P), d.alloc(4 * (4 + 4 * self.maxtiles))
        self.kv, self.hist = [], []
        for il, ip, _ in sorted(visits()):
            cap = (SWA + T) if self.L[ip]["swa"] else self.ctx
            self.kv.append((cap, d.alloc(2 * cap * GQA), d.alloc(2 * cap * GQA)))
            self.hist.append((f(3 * GQA), f(3 * GQA), f(3 * D), f(3 * D)))
        self.reset()

    def reset(self):
        for h in self.hist:
            for b in h:
                self.dev.fill(b, 0)
        for _, kb, vb in self.kv:
            self.dev.fill(kb, 0)
            self.dev.fill(vb, 0)
        self.dev.sync()
        self.pos = 0

    # ---------------------------------------------------------------- recording
    def _quant(self, cl, x, n, xq, xs):
        self.k.ik_quant32.append(cl, ((n // 32 + 3) // 4,), (64,), [x, n // 32, xq, xs])

    def _rms(self, cl, T, x, w, y):
        self.k.ik_rms.append(cl, (T,), (256,), [x, D, w, EPS, y, D])

    def _mix(self, cl, T, B, nblk, cur, q, nq, out, sq=0, st=1):
        """out row q * sq + t * st: the mix of token t with query q"""
        self.k.ik_mix.append(cl, (T,), (256,), [B, nblk, self.TB, cur, q, nq, EPS, out, sq, st])

    def _f32(self, cl, W, R, K, x, xstride, T, y, ystride):
        if self.f32_tile and T >= 32 and xstride == K:
            self.k.k_gemv_f32r.append(cl, ((R + 31) // 32, (T + 7) // 8), (64,), [W, R, K, x, T, y, ystride])
        else:
            self.k.ik_gemv_f32.append(cl, ((R + 3) // 4, (T + 7) // 8), (64,), [W, R, K, x, xstride, T, y, ystride])

    def _control(self, cl, T, x, msg, ctrl):
        k = self.k
        down, gainforget = ctrl
        k.ik_ctrl_in.append(cl, (T,), (256,), [x, msg, 4 * D, EPS, self.ctrl_in])
        self._f32(cl, down, 64, 2 * D, self.ctrl_in, 2 * D, T, self.ctrl_g, 64)
        self._f32(cl, gainforget, 2 * D, 64, self.ctrl_g, 64, T, self.gf, 2 * D)
        k.ik_ctrl_apply.append(cl, ((T * D + 255) // 256,), (256,), [x, msg, 4 * D, self.gf, T])

    def _conv(self, cl, x, C, T, weights, history, dyn, offset, saved):
        if saved is not None:
            # The three raw input rows are the history after processing offset tokens.
            self.dev.copy(saved, x, 4 * 3 * C, src_off=4 * (offset - 3) * C, cl=cl)
        if self.kconv is not None and T > CONV_ROWS:
            grid = ((C + 127) // 128, (T + CONV_ROWS - 1) // CONV_ROWS)
            self.kconv.ik_conv_seed.append(cl, grid, (128,), [x, C, history, self.conv_seeds])
            self.kconv.ik_conv_tile.append(cl, grid, (128,), [x, C, T, weights, history, dyn, self.conv_seeds])
        else:
            self.k.ik_conv.append(cl, ((C + 255) // 256,), (256,), [x, C, C, T, weights, history, dyn])

    def _layer(self, cl, T, il, ip, nblk, msg, capture=None):
        """visit il of layer ip; nblk blocks before it; returns the block count after it"""
        k, ka, L, dev = self.k, self.ka, self.L[ip], self.dev
        swa = L["swa"]
        shared_qkv = self.reuse_layer_inputs and swa and not msg
        input_rows = (0,) if shared_qkv else range(3)
        if not self.reuse_layer_inputs:
            dev.copy(self.inpsa, self.cur, 4 * T * D, cl=cl)
        if L["resq"] is not None:
            nq = 1 if swa else 3
            self._mix(cl, T, self.blk, nblk, self.cur, L["resq"], nq, self.insb, sq=self.TB, st=1)
            if swa and not shared_qkv:
                dev.copy(self.ins[1], self.ins[0], 4 * T * D, cl=cl)
                dev.copy(self.ins[2], self.ins[0], 4 * T * D, cl=cl)
        else:
            for c in input_rows:
                dev.copy(self.ins[c], self.cur, 4 * T * D, cl=cl)
        if msg:
            for c in range(3):
                self._control(cl, T, self.ins[c], self.msg.at(4 * c * D), L["ctrl"][c])
        norms = [L["attn_norm"]] * 3 if swa else [L["attn_q_inp_norm"], L["attn_k_inp_norm"], L["attn_v_inp_norm"]]
        pf = T > TMAX
        for c in input_rows:
            self._rms(cl, T, self.ins[c], norms[c], self.ins[c])
        projs = [(0, "attn_q", self.q, QDIM), (0, "attn_gate", self.g, QDIM), (0, "attn_rel", self.r, NH * NREL),
                 (1, "attn_k", self.kx, GQA), (2, "attn_v", self.vx, GQA)]
        for c in input_rows:
            if pf:
                self._bf16(cl, self.ins[c], T * D, self.xb)
            else:
                self._quant(cl, self.ins[c], T * D, *self.xq3[c])
            for cc, name, y, ys in projs:
                if not shared_qkv and cc != c:
                    continue
                if pf:
                    L[name].gemmb(cl, T, self.xb, y, ys)
                else:
                    L[name].append(cl, T, self.xq3[c][0], self.xq3[c][1], y, ys)
        tg = (T + 7) // 8
        k.ik_gemv_bf16.append(cl, ((NH + 3) // 4, tg), (64,), [L["sink"], NH, D, self.ins[0], D, T, self.sinks, NH])
        kd = vd = None
        if not swa:
            k.ik_gemv_bf16.append(cl, ((NKV * 4 + 3) // 4, tg), (64,), [L["kcp"], NKV * 4, D, self.ins[1], D, T,
                                                                          self.kd, NKV * 4])
            k.ik_gemv_bf16.append(cl, ((NKV * 4 + 3) // 4, tg), (64,), [L["vcp"], NKV * 4, D, self.ins[2], D, T,
                                                                          self.vd, NKV * 4])
            kd, vd = self.kd, self.vd
        hk, hv, ha, hf = self.hist[il]
        offset, saves = capture if capture is not None else (0, (None,) * 4)
        self._conv(cl, self.kx, GQA, T, L["attn_k_conv"], hk, kd, offset, saves[0])
        self._conv(cl, self.vx, GQA, T, L["attn_v_conv"], hv, vd, offset, saves[1])
        cap, kc, vc = self.kv[il]
        ka.ik_prep.append(cl, (T, NH + NKV + 1), (HD,), [self.q, self.kx, GQA, self.vx, GQA, self.r, L["attn_q_clip"],
                                             L["attn_rel_clip"], 0 if swa else 1, self.prm, cap, kc, vc])
        if pf:                                       # 8 queries per sub-group (K / V read once for them)
            nsp = 2 if swa else self.nsp_full_pf
            args = [self.r, self.sinks, L["attn_rel_bias"], kc, vc, cap, int(swa), self.prm, T, SPL_PF, nsp, self.part]
            grid = ((T + 7) // 8 * NH, nsp)
            if self.kax is None:
                ka.ik_attn_pf.append(cl, grid, (16,), [self.q] + args)
            else:
                n = T * QDIM
                self.ksplit.append(cl, ((n + 255) // 256,), (256,), [self.q, n, self.qhi, self.qlo])
                self.kax.ik_attn_pf_xmx.append(cl, grid, (16,), [self.qhi, self.qlo] + args)
        else:
            nsp = self.nsp_swa if swa else self.nsp_full
            split_width = SPL
            if swa and T == 1 and self.decode_swa_width != SPL:
                split_width = self.decode_swa_width
                nsp = self.nsp_swa_decode
            args = [self.q, self.r, self.sinks, L["attn_rel_bias"], kc, vc, cap, int(swa), self.prm,
                    split_width, nsp, self.part]
            ka.ik_attn.append(cl, (T * NH, nsp), (16,), args)
        ka.ik_attn_merge.append(cl, (T * NH,), (HD,), [self.part, nsp, self.g, self.att])
        if pf:
            self._bf16(cl, self.att, T * QDIM, self.xb)
            L["attn_output"].gemmb(cl, T, self.xb, self.o, D)
        else:
            self._quant(cl, self.att, T * QDIM, self.xq, self.xs)
            L["attn_output"].append(cl, T, self.xq, self.xs, self.o, D)
        self._conv(cl, self.o, D, T, L["attn_post_conv"], ha, None, offset, saves[2])
        n = T * D
        if ip % BLOCK == 0:
            dev.copy(self.blk, self.inpsa, 4 * n, dst_off=4 * nblk * self.TB * D, cl=cl)
            nblk += 1
            dev.copy(self.cur, self.o, 4 * n, cl=cl)
        else:
            k.ik_add.append(cl, ((n + 255) // 256,), (256,), [self.cur, self.inpsa, self.o, np.int64(n)])
        if not self.reuse_layer_inputs:
            dev.copy(self.ffninp, self.cur, 4 * n, cl=cl)
        self._mix(cl, T, self.blk, nblk, self.cur, L["ffn_res_query"], 1, self.ffnin)
        if msg:
            self._control(cl, T, self.ffnin, self.msg.at(4 * 3 * D), L["ctrl"][3])
        self._rms(cl, T, self.ffnin, L["ffn_norm"], self.ffnin)
        self._f32(cl, L["ffn_gate_inp"], NE, D, self.ffnin, D, T, self.probs, NE)
        k.ik_route.append(cl, (T,), (NE,), [self.probs, L["bias"], NE, NU, EXPS, self.ids, self.wts])
        P = T * NU
        if pf:
            self._experts_pf(cl, T, L)
        else:
            self._experts(cl, T, L)
        k.ik_comb.append(cl, ((n + 255) // 256,), (256,), [self.ye, self.wts, NU, T, self.o])
        self._conv(cl, self.o, D, T, L["ffn_post_conv"], hf, None, offset, saves[3])
        k.ik_add.append(cl, ((n + 255) // 256,), (256,), [self.cur, self.ffninp, self.o, np.int64(n)])
        return nblk

    def _bf16(self, cl, x, n, xb):
        self.k.ik_tobf16.append(cl, ((n + 255) // 256,), (256,), [x, np.int64(n), xb])

    def _experts_pf(self, cl, T, L):
        """a prompt chunk's experts: the pairs sorted into per-expert tiles, their rows gathered (bf16), the tiles
        on the matrix units"""
        k = self.k
        P = T * NU
        mt = (P + self.BTE - 1) // self.BTE + NE
        rows = self.nvprompt_rows
        k.k_moe_tiles.append(cl, (1,), (NE,), [self.ids, P, NE, self.plist, self.tiles])
        self._bf16(cl, self.ffnin, T * D, self.xb)
        k.k_moe_gather.append(cl, (P,), (128,), [self.plist, P, NU, self.xb, D, self.xg])
        if L["gu_ty"] == NVFP4:
            sc, qb = L["gu"]
            self.nvprompt.append(cl, (mt, (2 * FF + rows - 1) // rows), (rows,), [sc, qb, 2 * FF, D, self.tiles,
                                    self.plist, self.xg, self.gu, 2 * FF, L["gu_sc"]])
        else:
            k.ik_gemmg_q5k.append(cl, (mt, (2 * FF + 127) // 128), (128,), [L["gu"], 2 * FF, D, self.tiles, self.plist,
                                                                            self.xg, self.gu, 2 * FF])
        if self.situ_gather:
            k.ik_situ_bf16_gather.append(cl, (P,), (128,), [self.gu, FF, self.plist, self.xg])
        else:
            k.ik_situ.append(cl, ((P * FF + 255) // 256,), (256,), [self.gu, FF, P, self.hh])
            self._bf16(cl, self.hh, P * FF, self.exb)
            k.k_moe_gather.append(cl, (P,), (128,), [self.plist, P, 1, self.exb, FF, self.xg])
        if L["dn_ty"] == NVFP4:
            sc, qb = L["dn"]
            self.nvprompt.append(cl, (mt, (D + rows - 1) // rows), (rows,), [sc, qb, D, FF, self.tiles, self.plist,
                                    self.xg, self.ye, D, L["dn_sc"]])
        else:
            qs, dw = L["dn"]
            k.ik_gemmg_q80.append(cl, (mt, (D + 127) // 128), (128,), [qs, dw, D, FF, self.tiles, self.plist, self.xg,
                                                                       self.ye, D])

    def _experts(self, cl, T, L):
        """decode / verify: per (token, slot) pair, the int8 / 32 matrix-vector kernels"""
        k = self.k
        P = T * NU
        self._quant(cl, self.ffnin, T * D, self.xq, self.xs)
        quantized = L["gu_ty"] == NVFP4 and self.nvquant is not None
        fused = L["gu_ty"] == NVFP4 and self.nvgate is not None
        if quantized:
            sc, qb = L["gu"]
            self.nvquant.append(cl, (FF // 32, P), (256,), [sc, qb, FF, D, self.ids, NU, L["gu_sc"],
                                                           self.xq, self.xs, self.hq, self.hs])
        elif fused:
            sc, qb = L["gu"]
            self.nvgate.append(cl, ((FF + 3) // 4, P), (64,), [sc, qb, FF, D, self.ids, NU, L["gu_sc"],
                                                               self.xq, self.xs, self.hh])
        elif L["gu_ty"] == NVFP4:
            sc, qb = L["gu"]
            self.nvdecode.append(cl, ((2 * FF + 3) // 4, P), (64,), [sc, qb, 2 * FF, D, self.ids, NU, L["gu_sc"],
                                                                     self.xq, self.xs, self.gu, 2 * FF])
        else:
            k.ik_q5k_pairs.append(cl, ((2 * FF + 3) // 4, P), (64,), [L["gu"], 2 * FF, D, self.ids, NU, self.xq,
                                                                      self.xs, self.gu, 2 * FF])
        if not quantized:
            if not fused:
                k.ik_situ.append(cl, ((P * FF + 255) // 256,), (256,), [self.gu, FF, P, self.hh])
            self._quant(cl, self.hh, P * FF, self.hq, self.hs)
        if L["dn_ty"] == NVFP4:
            sc, qb = L["dn"]
            if "dn_i8" in L:
                self.nvdown.append(cl, ((D + 3) // 4, P), (64,), [sc, L["dn_i8"], D, FF, self.ids, L["dn_sc"],
                                                               self.hq, self.hs, self.ye, D])
            else:
                self.nvdecode.append(cl, ((D + 3) // 4, P), (64,), [sc, qb, D, FF, self.ids, 1, L["dn_sc"], self.hq,
                                                                   self.hs, self.ye, D])
        else:
            qs, dw = L["dn"]
            k.ik_q80_pairs.append(cl, ((D + 3) // 4, P), (64,), [qs, dw, D, FF, self.ids, 1, self.hq, self.hs, self.ye,
                                                                 D])

    def record(self, T, taps=None, head=True, capture=None):
        """one call: tokens prm[1 ..] at positions prm[0] ..; logits of every row, argmax and top-2 gap. taps (a
        buffer [49][T][D]): the rows before every visit and the head's input (the reference's taps)"""
        dev, k = self.dev, self.k
        g = dev.graph()
        cl = g.cl
        k.ik_embed.append(cl, (T,), (256,), [self.embd.QS, self.embd.DW, self.prm, self.embd_norm, EPS, self.cur])
        nblk = 0
        nblk_pre = None
        n = T * D
        self._visit = 0
        for il, ip, ps in visits():
            if ip == CORE0 and nblk_pre is None:          # the state before the core
                nblk_pre = nblk
                dev.copy(self.pre, self.cur, 4 * n, cl=cl)
                dev.copy(self.blk_pre, self.blk, 4 * nblk * self.TB * D, cl=cl) if nblk else None
            msg = False
            if ps > 0 and ip == CORE0:                    # a new pass: the bank, then the state before the core
                nbank = nblk - (nblk_pre + 1)
                assert nbank == 1, nbank
                dev.copy(self.bank, self.blk, 4 * nbank * self.TB * D, src_off=4 * (nblk_pre + 1) * self.TB * D,
                         cl=cl)
                dev.copy(self.bank_out, self.cur, 4 * n, cl=cl)
                dev.copy(self.cur, self.pre, 4 * n, cl=cl)
                if nblk_pre:
                    dev.copy(self.blk, self.blk_pre, 4 * nblk_pre * self.TB * D, cl=cl)
                nblk = nblk_pre
                self._nbank = nbank
            if ps > 0:
                self._mix(cl, T, self.bank, self._nbank, self.bank_out, self.L[ip]["msgq"], 4, self.msg, sq=1, st=4)
                msg = True
            if taps is not None:
                dev.copy(taps, self.cur, 4 * n, dst_off=4 * self._visit * n, cl=cl)
            self._visit += 1
            layer_capture = None if capture is None else (capture[0], capture[1][4 * il:4 * il + 4])
            nblk = self._layer(cl, T, il, ip, nblk, msg, layer_capture)
        if not head:
            g.end()
            return g
        if T > TMAX:                                      # a prompt chunk: the last row's logits only
            r0 = T - 1
            k.ik_mix.append(cl, (1,), (256,), [self.blk.at(4 * r0 * D), nblk, self.TB, self.cur.at(4 * r0 * D),
                                               self.out_q, 1, EPS, self.ffnin, 0, 1])
            Th = 1
        else:
            self._mix(cl, T, self.blk, nblk, self.cur, self.out_q, 1, self.ffnin)
            Th = T
        self._rms(cl, Th, self.ffnin, self.out_norm, self.ffnin)
        if taps is not None:
            dev.copy(taps, self.ffnin, 4 * Th * D, dst_off=4 * self._visit * n, cl=cl)
        self._quant(cl, self.ffnin, Th * D, self.xq, self.xs)
        self.head.append(cl, Th, self.xq, self.xs, self.logits, VU)
        if self.khead is not None:
            self.khead.ik_head_tiles.append(cl, (self.head_tiles, Th), (128,),
                                           [self.logits, VU, VU, HEAD_TILE, self.head_partial])
            self.khead.ik_head_finish.append(cl, (Th,), (128,),
                                            [self.head_partial, self.head_tiles, self.top, self.gap])
        else:
            k.ik_head_argmax.append(cl, (Th,), (1024,), [self.logits, VU, VU, self.top, self.gap])
        g.end()
        return g

    # ---------------------------------------------------------------- calls
    def forward(self, ids, logits=False, head=True, capture=None):
        """tokens ids at the current position: the argmax and top-2 gap of every row (decode / verify, at most TMAX)
        or of the last row (a prompt chunk of more than TMAX tokens)"""
        T = len(ids)
        assert 1 <= T <= self.TB
        if self.pos + T > self.ctx:
            raise ValueError("context full")
        if capture is None:
            key = (T, head)
            g = self.graphs.get(key)
            if g is None:
                g = self.graphs[key] = self.record(T, head=head)
        else:
            key = (T, head, capture)
            if self._capture_graph is None or self._capture_graph[0] != key:
                self._capture_graph = (key, self.record(T, head=head, capture=capture))
            g = self._capture_graph[1]
        self.dev.upload(self.prm, np.asarray([self.pos] + list(ids), np.int32))
        g.run()
        self.pos += T
        if not head:
            return None
        Th = T if T <= TMAX else 1
        top = self.dev.download(self.top, np.int32, Th)
        gap = self.dev.download(self.gap, np.float32, Th)
        if logits:
            return top, gap, self.dev.download(self.logits, np.float32, Th * VU).reshape(Th, VU)
        return top, gap

    def taps(self, ids):
        """[49, len(ids), D]: the rows before every visit and the head input, from position 0"""
        NV = len(visits()) + 1
        out = np.zeros((NV, len(ids), D), np.float32)
        self.reset()
        for i in range(0, len(ids), TMAX):
            ch = ids[i:i + TMAX]
            T = len(ch)
            buf = self.dev.alloc(4 * NV * T * D)
            g = self.record(T, taps=buf)
            self.dev.upload(self.prm, np.asarray([self.pos] + list(ch), np.int32))
            g.run()
            self.pos += T
            out[:, i:i + T] = self.dev.download(buf, np.float32, NV * T * D).reshape(NV, T, D)
            self.dev.free(buf)
        self.reset()
        return out

    def prefill(self, ids):
        """the prompt in chunks of TP (the last row's argmax and gap)"""
        out = None
        for i in range(0, len(ids), self.TB):
            out = self.forward(ids[i:i + self.TB], head=i + self.TB >= len(ids))
        return out
