"""DFlash 2 draft model for Inkling 2 Mini on the GPU (Kindi 1.0).

The weights are inco.ai's Inkling-2-Mini-DFlash2 (Apache-2.0): a 5-layer block drafter that reads four target layers
(5/23/41/48), drafts a block of 8 positions (the anchor and 7 mask tokens) in one pass, and picks one path through
each position's 16 best candidates with a small bilinear selector. Kindi's kernels follow the model's math (Z Lab's
DFlash, MIT reference model); no engine code is used.

This module reads the safetensors folder (config.json + model.safetensors), turns the big BF16 matrices into Q8_0
rows (the drafter only proposes tokens, the target verifies them, so the rounding cannot change an answer), and
fills the ctypes spec that ik_gpu_df2_init uploads."""
import ctypes
import json
import mmap
import os
import struct

import numpy as np

DF2_NL = 5
DF2_D = 2304
DF2_NH = 32
DF2_NKV = 8
DF2_HD = 128
DF2_FF = 6912
DF2_GROUPS = 144          # 2304 / conv_group_size 16
DF2_RANK = 256


class _Df2Layer(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in (
        "q", "k", "v", "o", "gate", "up", "down", "kpa", "kpm",
        "in_ln", "post_ln", "qn", "kn", "base_a", "base_m")]


class _Df2Spec(ctypes.Structure):
    _fields_ = [("fc", ctypes.c_void_p), ("hproj", ctypes.c_void_p),
                ("hidden_norm", ctypes.c_void_p), ("norm", ctypes.c_void_p),
                ("pred_cb", ctypes.c_void_p), ("succ_cb", ctypes.c_void_p),
                ("vocab", ctypes.c_int), ("block", ctypes.c_int), ("window", ctypes.c_int),
                ("mask_token", ctypes.c_int), ("top_k", ctypes.c_int),
                ("rope_theta", ctypes.c_float), ("softcap", ctypes.c_float),
                ("layers", _Df2Layer * DF2_NL)]


def _bf16_to_f32(a):
    return (a.astype(np.uint32) << 16).view(np.float32)


def q8_rows(w):
    """[rows, K] float32 -> Q8_0 bytes (per 32 values: an fp16 scale, then 32 int8), the GGUF layout"""
    rows, k = w.shape
    b = w.reshape(rows, k // 32, 32)
    amax = np.abs(b).max(axis=2)
    d = (amax / 127.0).astype(np.float32)
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0).astype(np.float32)
    q = np.clip(np.rint(b * inv[:, :, None]), -127, 127).astype(np.int8)
    out = np.empty((rows, k // 32, 34), dtype=np.uint8)
    out[:, :, 0:2] = d.astype(np.float16).view(np.uint8).reshape(rows, k // 32, 2)
    out[:, :, 2:] = q.view(np.uint8)
    return np.ascontiguousarray(out.reshape(-1))


class DFlash2(object):
    def __init__(self, folder):
        self.folder = os.path.abspath(folder)
        cfg = json.load(open(os.path.join(folder, "config.json")))
        dc = cfg.get("dflash_config", {})
        self.target_layers = [int(x) for x in dc.get("target_layer_ids", [5, 23, 41, 48])]
        self.block = int(dc.get("block_size", 8))
        self.top_k = int(dc.get("selector_top_k", 16))
        self.mask_token = int(dc["mask_token_id"])
        self.softcap = float(dc.get("final_logit_softcapping", 30.0))
        # "after_correction": the selector adds its pair score to the raw logits and caps the sum, so with greedy
        # selection (the cap is monotonic) the candidates are ranked by raw logit + pair score, uncapped.
        # "before": cap the logits first, then add (the published reference's order). KINDI_DF2_SCMODE overrides.
        mode = os.environ.get("KINDI_DF2_SCMODE", "").strip().lower() or str(dc.get("selector_softcap_mode", "before"))
        self.softcap_mode = "after" if mode.startswith("after") else "before"
        self.unary_cap = 0.0 if self.softcap_mode == "after" else self.softcap
        self.window = int(cfg.get("sliding_window", 2048))
        self.theta = float((cfg.get("rope_parameters") or {}).get("rope_theta", cfg.get("rope_theta", 10000.0)))
        shape = (int(cfg["hidden_size"]), int(cfg["num_attention_heads"]), int(cfg["num_key_value_heads"]),
                 int(cfg["head_dim"]), int(cfg["intermediate_size"]), int(cfg["num_hidden_layers"]),
                 int(dc.get("selector_rank", 256)), int(dc.get("conv_group_size", 16)), int(dc.get("conv_kernel_size", 2)))
        if shape != (DF2_D, DF2_NH, DF2_NKV, DF2_HD, DF2_FF, DF2_NL, DF2_RANK, 16, 2) or self.block != 8 or self.top_k != 16:
            raise ValueError("unsupported DFlash 2 shape %r (block %d, top-k %d)" % (shape, self.block, self.top_k))
        path = os.path.join(folder, "model.safetensors")
        self._fh = open(path, "rb")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        n = struct.unpack("<Q", self._mm[:8])[0]
        hdr = json.loads(self._mm[8:8 + n])
        hdr.pop("__metadata__", None)
        self._hdr, self._base = hdr, 8 + n
        self.vocab = int(hdr["candidate_selector.predecessor_codebook"]["shape"][0])
        self._keep = []
        self.spec = _Df2Spec()
        s = self.spec
        s.fc = self._q8("fc.weight")
        s.hproj = self._q8("candidate_selector.hidden_projection.weight")
        s.hidden_norm = self._f32("hidden_norm.weight")
        s.norm = self._f32("norm.weight")
        s.pred_cb = self._raw("candidate_selector.predecessor_codebook")
        s.succ_cb = self._raw("candidate_selector.successor_codebook")
        s.vocab, s.block, s.window, s.mask_token, s.top_k = self.vocab, self.block, self.window, self.mask_token, self.top_k
        s.rope_theta, s.softcap = self.theta, self.unary_cap   # (the cap the top-k applies to the unary scores)
        for i in range(DF2_NL):
            p = "layers.%d." % i
            L = s.layers[i]
            L.q, L.k, L.v, L.o = (self._q8(p + "self_attn.%s_proj.weight" % x) for x in "qkvo")
            L.gate, L.up, L.down = (self._q8(p + "mlp.%s_proj.weight" % x) for x in ("gate", "up", "down"))
            L.kpa = self._q8(p + "attention_conv.kernel_projection.weight")
            L.kpm = self._q8(p + "mlp_conv.kernel_projection.weight")
            L.in_ln, L.post_ln = self._f32(p + "input_layernorm.weight"), self._f32(p + "post_attention_layernorm.weight")
            L.qn, L.kn = self._f32(p + "self_attn.q_norm.weight"), self._f32(p + "self_attn.k_norm.weight")
            L.base_a = self._f32(p + "attention_conv.base_kernel")      # [2 (prepare/finish), 2 (tap), 2304]
            L.base_m = self._f32(p + "mlp_conv.base_kernel")

    def _arr(self, name):
        t = self._hdr[name]
        if t["dtype"] != "BF16":
            raise ValueError("%s: expected BF16, got %s" % (name, t["dtype"]))
        a, b = t["data_offsets"]
        return np.frombuffer(self._mm, dtype=np.uint16, count=(b - a) // 2, offset=self._base + a).reshape(t["shape"])

    def _hold(self, a):
        self._keep.append(a)
        return int(a.ctypes.data)

    def _q8(self, name):
        return self._hold(q8_rows(_bf16_to_f32(self._arr(name))))

    def _f32(self, name):
        return self._hold(np.ascontiguousarray(_bf16_to_f32(self._arr(name)).reshape(-1)))

    def _raw(self, name):
        return self._hold(np.ascontiguousarray(self._arr(name)))

    def close(self):
        self._keep = []
        for a in ("_mm", "_fh"):
            o = getattr(self, a, None)
            if o is not None:
                try:
                    o.close()
                except Exception:  # noqa: BLE001
                    pass
                setattr(self, a, None)
