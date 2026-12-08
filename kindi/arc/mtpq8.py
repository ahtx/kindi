"""The MTP head of Qwen3.6-35B-A3B for the Arc engine: the official release's BF16 tensors (fetched with
tools/qwen4exp_mtp_fetch.py --repo https://huggingface.co/Qwen/Qwen3.6-35B-A3B/resolve/main) -> one GGUF in the layout
of an in-file MTP block (Ornith-1.5's): the decoder layer as blk.40.*, the head's norms and its input projection as
blk.40.nextn.{enorm, hnorm, shared_head_norm, eh_proj}. Every matrix (dense and the 256 experts) is Q8_0 (d =
amax / 127 per 32 values, fp16), vectors F32; the norms the release stores as w - 1 get + 1 (as in
kindi/qwen35moe_mtp_import.py). The Arc engine reads it as an extra file (qwen35moe.Model(mtp_file=...)).

python -m kindi.arc.mtpq8 SRC_DIR OUT.gguf

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import json
import os
import sys

import numpy as np

from kindi import qwen4exp_quant as QT
from kindi.qwen35moe_mtp_import import LAYER, LAYER_MAP
from kindi.qwen4exp_mtp_import import _bf16, _f32, write_gguf

Q8_0 = 8
NEXTN = {"mtp.pre_fc_norm_embedding.weight": "nextn.enorm.weight",
         "mtp.pre_fc_norm_hidden.weight": "nextn.hnorm.weight",
         "mtp.norm.weight": "nextn.shared_head_norm.weight"}
PLUS_ONE = {"nextn.enorm.weight", "nextn.hnorm.weight", "nextn.shared_head_norm.weight", "attn_norm.weight",
            "post_attention_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight"}


def q8_0(m):
    """[rows, K] float32 -> Q8_0 bytes (rows * K / 32 blocks of 34: fp16 d, 32 int8)"""
    b = np.asarray(m, np.float32).reshape(-1, 32)
    amax = np.abs(b).max(1)
    d = (amax / 127.0).astype(np.float16)
    df = d.astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(df[:, None] > 0, np.rint(b / df[:, None]), 0).clip(-127, 127).astype(np.int8)
    out = np.empty((len(b), 34), np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def convert(src, out, log=print):
    info = json.load(open(os.path.join(src, "tensors.json"), encoding="utf-8"))
    raw = lambda k: _bf16(os.path.join(src, k + ".bin"), info[k]["shape"])   # noqa: E731
    p = "blk.%d." % LAYER
    tensors = []

    def add(name, a16):
        short = name[len(p):]
        if a16.ndim == 1 or a16.shape[0] == 1:
            v = _f32(a16.reshape(-1)) + (1.0 if short in PLUS_ONE else 0.0)
            tensors.append((name, [v.size], QT.F32, v.astype(np.float32).tobytes()))
        elif short == "ffn_gate_inp.weight":                      # the router stays F32 (as in the main file)
            v = _f32(a16)
            tensors.append((name, list(v.shape[::-1]), QT.F32, np.ascontiguousarray(v, np.float32).tobytes()))
        else:
            m = _f32(a16)
            tensors.append((name, list(m.shape[::-1]), Q8_0, q8_0(m)))

    for k, g in NEXTN.items():
        add(p + g, raw(k))
    add(p + "nextn.eh_proj.weight", raw("mtp.fc.weight"))        # [H, 2H]: [embedding | hidden]
    H = info["mtp.fc.weight"]["shape"][0]
    lp = "mtp.layers.0."
    for k, g in LAYER_MAP.items():
        add(p + g, raw(lp + k))
    gu_shape, dn_shape = info[lp + "mlp.experts.gate_up_proj"]["shape"], info[lp + "mlp.experts.down_proj"]["shape"]
    E = gu_shape[0]
    gu = np.memmap(os.path.join(src, lp + "mlp.experts.gate_up_proj.bin"), np.uint16, "r", shape=tuple(gu_shape))
    dn = np.memmap(os.path.join(src, lp + "mlp.experts.down_proj.bin"), np.uint16, "r", shape=tuple(dn_shape))
    two_f = gu_shape[1] if gu_shape[2] == H else gu_shape[2]
    Fd = two_f // 2
    gate, up, down = bytearray(), bytearray(), bytearray()
    for e in range(E):
        m = _f32(np.asarray(gu[e]))
        if m.shape != (two_f, H):
            m = m.T
        gate += q8_0(m[:Fd])
        up += q8_0(m[Fd:])
        d_ = _f32(np.asarray(dn[e]))
        if d_.shape != (H, Fd):
            d_ = d_.T
        down += q8_0(d_)
        if log and e % 64 == 63:
            log("  experts %d/%d" % (e + 1, E))
    tensors.append((p + "ffn_gate_exps.weight", [H, Fd, E], Q8_0, bytes(gate)))
    tensors.append((p + "ffn_up_exps.weight", [H, Fd, E], Q8_0, bytes(up)))
    tensors.append((p + "ffn_down_exps.weight", [Fd, H, E], Q8_0, bytes(down)))
    kv = {"general.architecture": "qwen35moe-mtp", "general.name": "Qwen3.6-35B-A3B MTP head (Q8_0, nextn layout)",
          "general.license": "apache-2.0", "general.source.repo": "Qwen/Qwen3.6-35B-A3B",
          "qwen35moe-mtp.layer": LAYER, "qwen35moe-mtp.expert_type": "Q8_0", "qwen35moe-mtp.layout": "nextn"}
    write_gguf(out, kv, tensors)
    return out


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2])
    print("wrote %s (%.2f GB)" % (sys.argv[2], os.path.getsize(sys.argv[2]) / 1e9))
