"""Kindi on Vulkan (experimental): the Ternary-Bonsai models (qwen35 GGUF, PTQ1_0 matrices, Prism's folded Hadamard
rotation) on any Vulkan 1.1 compute device. The graph is the one of the Arc engine (kindi/arc/bonsai.py): per layer the
rms norm, the rotation, int8 activations (one fp32 scale per 256 values), the ternary products, and either the Gated
DeltaNet (conv, state step, gated norm) or the gated attention (Q / K norms, rotary, fp16 K / V cache, split attention
and its merge), then the SwiGLU FFN. A token is one recorded command buffer (shaders in kindi/vk/shaders); a prompt
goes through the same buffer one token at a time.

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import mmap
import os
import struct
import time

import numpy as np

from kindi.gguf import GGUF
from kindi.vk import vkc

SH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shaders")
PTQ1_0, F32, BF16 = 143, 0, 30
PB = 28
CH = 128
HD, DK, DV = 256, 128, 128
NCH = 1                  # token steps in one chained submission (chaining 8..64 gave no speed-up on NVIDIA or AMD in tests)


class PMat(object):
    """PTQ1_0 matrices of the same width stacked by rows, on the device"""

    def __init__(self, dev, parts, K):
        self.K = K
        self.rows = sum(r for _, r in parts)
        self.w = dev.upload(np.concatenate([np.frombuffer(raw, np.uint8) for raw, _ in parts]))
        self.nbytes = self.rows * (K // 128) * PB


class Model(object):
    def __init__(self, path, ctx=8192, device=None, dot=None, log=print):
        t0 = time.time()
        self.g = g = GGUF(path)
        kv = g.kv
        if kv.get("general.architecture") != "qwen35" or "prism.hadamard.block_size" not in kv:
            raise ValueError("not a Ternary-Bonsai file")
        a = lambda k: kv["qwen35." + k]               # noqa: E731
        if int(kv.get("qwen35.nextn_predict_layers", 0) or 0):
            self.L = a("block_count") - int(kv["qwen35.nextn_predict_layers"])
        else:
            self.L = a("block_count")
        self.H, self.F = a("embedding_length"), a("feed_forward_length")
        self.interval = a("full_attention_interval")
        self.NH, self.NKV = a("attention.head_count"), a("attention.head_count_kv")
        if a("attention.key_length") != HD or a("ssm.state_size") != DK:
            raise ValueError("unsupported head sizes")
        self.RD, self.base = a("rope.dimension_count"), a("rope.freq_base")
        self.eps = float(a("attention.layer_norm_rms_epsilon"))
        self.NK, self.NV = a("ssm.group_count"), a("ssm.time_step_rank")
        if a("ssm.inner_size") // self.NV != DV or self.NH // self.NKV > 8:
            raise ValueError("unsupported head sizes")
        self.C = 2 * self.NK * DK + self.NV * DV
        self.HB = int(kv["prism.hadamard.block_size"])
        self.ctx = ctx
        self.dev = dev = vkc.Device(device, want_dot="auto" if dot is None else dot)
        need = self.need_bytes(os.path.getsize(path), ctx)
        if dev.props.deviceType == vkc.vk.VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU and need > dev.vram():  # iGPUs: system memory
            fit = max(0, (dev.vram() - self.need_bytes(os.path.getsize(path), 0)) // self.need_bytes(0, 1, 0))
            raise vkc.OutOfMemory("%s has %.2f GB of device memory; %s with a %d-token context needs about %.2f GB%s" % (
                dev.name, dev.vram() / 2 ** 30, os.path.basename(path), ctx, need / 2 ** 30,
                ": use --ctx %d or less" % (fit // 256 * 256) if fit >= 256 else ": this model does not fit on the card"))
        self.fh = open(path, "rb")
        self.mm = mmap.mmap(self.fh.fileno(), 0, access=mmap.ACCESS_READ)
        self.t = {n: (ne, ty, g.data_start + off) for n, ne, ty, off in g.tensors}
        self._pipes()
        widths = [int(w) for w in kv["prism.hadamard.sign_widths"]]
        vals = np.asarray(kv["prism.hadamard.sign_values"], np.float32)
        self.signs, o = {}, 0
        for w in widths:
            self.signs[w] = dev.upload(vals[o:o + w])
            o += w
        ne, ty, _ = self.t["token_embd.weight"]
        assert ty == PTQ1_0, ty
        self.V = ne[1]
        self.out = self.mat(["output.weight"] if "output.weight" in self.t else ["token_embd.weight"])
        self.embw = self.out.w if "output.weight" not in self.t else self.mat(["token_embd.weight"]).w
        self.out_norm = self.f32("output_norm.weight")
        self.layers = [self.layer(l) for l in range(self.L)]
        self._buffers()
        self.graphs = {}
        self.pos = 0
        if log:
            log("vulkan: %s loaded on %s: %.2f GB in %.0f s (ternary, Hadamard block %d, %s)" % (
                os.path.basename(path), dev.name, self.wbytes / 1e9, time.time() - t0, self.HB,
                "int dot product" if self.dotv else "plain integer"))

    def need_bytes(self, wbytes, ctx, fixed=96 << 20):
        """device memory estimate: the weights (at most the file), fp16 K and V caches of the attention layers, the
        rotary table, plus a fixed allowance for activations, state and the logits"""
        nA = self.L // self.interval
        return wbytes + ctx * (2 * nA * 2 * self.NKV * HD + self.RD * 4) + fixed

    # ---------------------------------------------------------------- loading
    def _pipes(self):
        d = self.dev
        self.dotv = d.dot
        mk = lambda name, nbuf, push, spec=(): d.pipeline(os.path.join(SH, name + ".spv"), nbuf, push, spec)  # noqa: E731
        self.p = {
            "embed": mk("embed", 3, 4), "had": mk("had", 3, 8), "rms": mk("rms", 3, 8), "quant": mk("quant", 4, 0),
            "mmf32": mk("mmf32", 3, 8), "swiglu": mk("swiglu", 2, 4), "vperm": mk("vperm", 2, 12),
            "conv": mk("conv", 4, 4), "gdn": mk("gdn", 7, 24), "attn_prep": mk("attn_prep", 8, 24),
            "attn_split": mk("attn_split", 5, 12), "attn_merge": mk("attn_merge", 4, 4), "argmax": mk("argmax", 3, 4), "adv": mk("adv", 3, 0), "hq": mk("hq", 5, 4),
            "gemv": mk("ptq_gemv_dot" if self.dotv else "ptq_gemv", 5, 24, (1,)),
        }
        for k, v in self.p.items():
            v.name = k

    def raw(self, name):
        ne, ty, off = self.t[name]
        n = int(np.prod(ne))
        nbytes = n * 4 if ty == F32 else n * 2 if ty == BF16 else n // 128 * PB
        assert ty in (F32, BF16, PTQ1_0), (name, ty)
        return self.mm[off:off + nbytes]

    def f32raw(self, name):
        ne, ty, _ = self.t[name]
        if ty == BF16:
            return (np.frombuffer(self.raw(name), np.uint16).astype(np.uint32) << 16).view(np.float32)
        return np.frombuffer(self.raw(name), np.float32)

    def f32(self, name):
        return self.dev.upload(self.f32raw(name))

    def mat(self, names):
        assert all(self.t[n][1] == PTQ1_0 for n in names), names
        return PMat(self.dev, [(self.raw(n), self.t[n][0][1]) for n in names], self.t[names[0]][0][0])

    def layer(self, l):
        p = "blk.%d." % l
        Lr = {"attn_norm": self.f32(p + "attn_norm.weight"), "ffn_norm": self.f32(p + "post_attention_norm.weight"),
              "attn": (l + 1) % self.interval == 0}
        if Lr["attn"]:
            Lr["qn"], Lr["kn"] = self.f32(p + "attn_q_norm.weight"), self.f32(p + "attn_k_norm.weight")
            Lr["o"] = self.mat([p + "attn_output.weight"])
            Lr["in"] = self.mat([p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"])
            Lr["ws"] = Lr["in"].rows
        else:
            Lr["cw"] = self.f32(p + "ssm_conv1d.weight")
            Lr["ssm_a"], Lr["dtb"] = self.f32(p + "ssm_a"), self.f32(p + "ssm_dt.bias")
            Lr["nw"] = self.f32(p + "ssm_norm.weight")
            Lr["o"] = self.mat([p + "ssm_out.weight"])
            Lr["in"] = self.mat([p + "attn_qkv.weight", p + "attn_gate.weight"])
            Lr["ab"] = self.dev.upload(np.concatenate([self.f32raw(p + "ssm_beta.weight"),
                                                       self.f32raw(p + "ssm_alpha.weight")]))      # beta first
            Lr["ws"] = Lr["in"].rows + 2 * self.NV
        Lr["gu"] = self.mat([p + "ffn_gate.weight", p + "ffn_up.weight"])
        Lr["down"] = self.mat([p + "ffn_down.weight"])
        return Lr

    def _buffers(self):
        d, H = self.dev, self.H
        mats = [Lr[k] for Lr in self.layers for k in ("in", "o", "gu", "down")] + [self.out]
        self.wbytes = sum(m.nbytes for m in mats) + self.out.nbytes * (self.embw is not self.out.w)
        f = lambda n: vkc.Buf(d, 4 * n)                 # noqa: E731
        wide = max(self.F, 2 * H, self.NV * DV, self.NH * HD)
        self.h, self.xf, self.xr = f(H), f(wide), f(wide)
        self.xq, self.xs, self.xm = vkc.Buf(d, wide), f(wide // 256), f(wide // 128)
        self.proj = f(max(Lr["ws"] for Lr in self.layers))
        self.gu, self.conv, self.o, self.qr = f(2 * self.F), f(self.C), f(max(self.NV * DV, self.NH * HD)), f(self.NH * HD)
        self.maxch = (self.ctx + CH - 1) // CH
        self.part = f(self.maxch * self.NH * (HD + 2))
        self.logits = f(self.V)
        self.prm, self.ids = vkc.Buf(d, 32, host=True), vkc.Buf(d, 4 * (NCH + 8), host=True)
        self.chunk = vkc.Buf(d, 4 * (NCH + 8), host=True)
        self.lgh = vkc.Buf(d, 4 * self.V, host=True)
        nG = sum(1 for Lr in self.layers if not Lr["attn"])
        nA = len(self.layers) - nG
        self.S = [f(self.NV * DK * DV) for _ in range(nG)]
        self.cs = [f(3 * self.C) for _ in range(nG)]
        kvb = 2 * self.ctx * self.NKV * HD
        self.Kc = [vkc.Buf(d, kvb) for _ in range(nA)]
        self.Vc = [vkc.Buf(d, kvb) for _ in range(nA)]
        half = self.RD // 2
        inv = 1.0 / (self.base ** (np.arange(0, self.RD, 2, dtype=np.float64) / self.RD))
        ang = (np.arange(self.ctx, dtype=np.float64)[:, None] * inv[None, :]).astype(np.float32)
        self.rope = d.upload(np.stack([np.cos(ang), np.sin(ang)], -1).astype(np.float32))
        assert self.rope.nbytes == self.ctx * half * 8
        self.zero = [d.upload(np.zeros(b.nbytes // 4, np.float32)) for b in self.S + self.cs]    # for reset
        self.reset()

    def reset(self):
        self.dev.copy_bufs(list(zip(self.zero, self.S + self.cs)))
        self.pos = 0

    def save_states(self, snap=None):
        """a copy of the Gated DeltaNet and conv states (snap: an earlier copy's buffers, reused)"""
        if snap is None:
            snap = [vkc.Buf(self.dev, b.nbytes) for b in self.S + self.cs]
        self.dev.copy_bufs(list(zip(self.S + self.cs, snap)))
        return snap

    def load_states(self, snap):
        self.dev.copy_bufs(list(zip(snap, self.S + self.cs)))

    # ---------------------------------------------------------------- recording
    def _gemv(self, gr, m, y, yoff, acc=0):
        gr.dispatch(self.p["gemv"], [m.w, self.xq, self.xs, self.xm, y], struct.pack("6i", m.rows, m.K, 1, m.rows, acc, yoff),
                    ((m.rows + 3) // 4,))

    def _acts(self, gr, x, n):
        """the rows x [n] rotated, quantized: xq / xs / xm"""
        gr.dispatch(self.p["hq"], [x, self.signs[n], self.xq, self.xs, self.xm], struct.pack("i", self.HB), (n // self.HB,))

    def _norm_in(self, gr, w):
        H = self.H
        gr.dispatch(self.p["rms"], [self.h, w, self.xf], struct.pack("if", H, self.eps), (1,))
        self._acts(gr, self.xf, H)

    def record(self, logits, gr=None):
        """the dispatches of one token step (into gr, or a new graph that is ended and returned)"""
        d, H, P = self.dev, self.H, self.p
        own = gr is None
        if own:
            gr = vkc.Graph(d)
        gr.dispatch(P["embed"], [self.embw, self.prm, self.xf], struct.pack("i", H), (1,))
        gr.dispatch(P["had"], [self.xf, self.h, self.signs[H]], struct.pack("2i", self.HB, 1), (H // self.HB,))
        gi = ai = 0
        for Lr in self.layers:
            self._norm_in(gr, Lr["attn_norm"])
            ws = Lr["ws"]
            if Lr["attn"]:
                self._gemv(gr, Lr["in"], self.proj, 0)
                koff = self.NH * 2 * HD
                voff = koff + self.NKV * HD
                gr.dispatch(P["attn_prep"], [self.proj, Lr["qn"], Lr["kn"], self.rope, self.prm, self.qr, self.Kc[ai], self.Vc[ai]],
                            struct.pack("5if", koff, voff, self.NH, self.NKV, self.RD, self.eps),
                            (self.NH + 2 * self.NKV,))
                gr.dispatch(P["attn_split"], [self.qr, self.Kc[ai], self.Vc[ai], self.prm, self.part],
                            struct.pack("2if", self.NH, self.NKV, 1.0 / np.sqrt(HD)), (self.maxch, self.NKV))
                gr.dispatch(P["attn_merge"], [self.part, self.proj, self.prm, self.o], struct.pack("i", self.NH), (self.NH,))
                no = self.NH * HD
                x = self.o
                ai += 1
            else:
                C, NVDV, NV = self.C, self.NV * DV, self.NV
                gr.dispatch(P["mmf32"], [Lr["ab"], self.xf, self.proj], struct.pack("2i", H, ws - 2 * NV), (2 * NV,))
                self._gemv(gr, Lr["in"], self.proj, 0)
                gr.dispatch(P["conv"], [self.proj, self.cs[gi], Lr["cw"], self.conv], struct.pack("i", C), ((C + 255) // 256,))
                gr.dispatch(P["gdn"], [self.conv, self.proj, self.S[gi], Lr["ssm_a"], Lr["dtb"], Lr["nw"], self.o],
                            struct.pack("5if", self.NK, NV, C, C + NVDV, C + NVDV + NV, self.eps), (NV,))
                no = NVDV
                x = self.o
                if NV > self.NK:
                    gr.dispatch(P["vperm"], [self.o, self.xf], struct.pack("3i", NV, self.NK, DV), ((NVDV + 255) // 256,))
                    x = self.xf
                gi += 1
            self._acts(gr, x, no)
            self._gemv(gr, Lr["o"], self.h, 0, acc=1)
            # FFN
            self._norm_in(gr, Lr["ffn_norm"])
            self._gemv(gr, Lr["gu"], self.gu, 0)
            gr.dispatch(P["swiglu"], [self.gu, self.xf], struct.pack("i", self.F), ((self.F + 255) // 256,))
            self._acts(gr, self.xf, self.F)
            self._gemv(gr, Lr["down"], self.h, 0, acc=1)
        self._norm_in(gr, self.out_norm)
        self._gemv(gr, self.out, self.logits, 0)
        gr.dispatch(P["argmax"], [self.logits, self.ids, self.prm], struct.pack("i", self.V), (1,))
        if logits:
            gr.copy(self.logits, self.lgh, 4 * self.V)
        if own:
            gr.end()
        return gr

    # ---------------------------------------------------------------- calls
    def _prm(self, pos, tok, count=1):
        """prm: position, token, first position of the chunk, chunk length, step counter"""
        self.prm.map()[0:20] = struct.pack("5i", pos, tok, pos, count, 0)

    def _chain(self, n):
        """a command buffer of n token steps (the step buffer executed n times, each followed by adv)"""
        gr = self.graphs.get(("chain", n))
        if gr is None:
            gr = vkc.Graph(self.dev)
            for _ in range(n):
                self.record(False, gr)
                gr.dispatch(self.p["adv"], [self.prm, self.chunk, self.ids], b"", (1,))
            gr.end()
            self.graphs[("chain", n)] = gr
        return gr

    def _run_chain(self, ids, first):
        """run the tokens ids (at most NCH) from position self.pos; with first = False the chunk is just ids[0] and the
        steps after it take their own picks (free-running greedy decode of len(ids) steps)"""
        n = len(ids)
        self.chunk.map()[0:4 * n] = struct.pack("%di" % n, *[int(t) for t in ids])
        self._prm(self.pos, int(ids[0]), n if first else 1)
        self._chain(n).run()
        self.pos += n
        return np.frombuffer(bytes(self.ids.map()[0:4 * n]), np.int32).copy()

    def forward(self, ids, logits=False):
        """run the tokens ids at the current position, one after the other; returns their argmax ids (and, with
        logits, the logits [T, V] of every token: one submission each)"""
        if self.pos + len(ids) > self.ctx:
            raise ValueError("context full")
        if not logits:
            out = [self._run_chain(ids[i:i + NCH], True) for i in range(0, len(ids), NCH)]
            return np.concatenate(out) if len(out) > 1 else out[0]
        gr = self.graphs.get("logits")
        if gr is None:
            gr = self.graphs["logits"] = self.record(True)
        top, lg = [], []
        for t in ids:
            self._prm(self.pos, int(t))
            gr.run()
            self.pos += 1
            top.append(struct.unpack("i", bytes(self.ids.map()[0:4]))[0])
            lg.append(np.frombuffer(self.lgh.map(), np.float32, self.V).copy())
        return np.asarray(top, np.int32), np.stack(lg)

    def generate(self, tok, n):
        """n greedy tokens after the token tok (the engine's own picks, chained on the card)"""
        if self.pos + n > self.ctx:
            raise ValueError("context full")
        out = []
        while len(out) < n:
            k = min(NCH, n - len(out))
            ids = self._run_chain([tok] * k, False)
            out += [int(x) for x in ids]
            tok = out[-1]
        return out

    def prefill(self, ids, logits_last=False):
        """the prompt; returns the argmax ids (and the logits) of the last token"""
        if len(ids) > 1:
            self.forward(ids[:-1])
        out = self.forward(ids[-1:], logits=logits_last)
        return out
