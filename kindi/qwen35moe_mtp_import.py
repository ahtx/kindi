"""The MTP head of Qwen3.6-35B-A3B for Kindi: the BF16 tensors of the official release (Qwen/Qwen3.6-35B-A3B,
Apache-2.0), fetched by byte range with tools/qwen4exp_mtp_fetch.py --repo, into one small GGUF file next to the model
(qwen35moe-mtp.gguf), read by kindi.qwen4exp_ref.Weights as an extra file.

The head is one decoder layer (gated full attention + the 256-expert MoE with its shared expert) after
  h = fc([norm_emb(embedding of token t + 1); norm_hid(hidden state at t)])
and a final norm; the output head is the main model's. In the file:
  - the layer under the main model's names with layer number L (40): blk.40.attn_norm, attn_q (q and its gate per
    head, as the main model's attn_q), attn_k, attn_v, attn_output, attn_q_norm, attn_k_norm, post_attention_norm,
    ffn_gate_inp, ffn_{gate,up,down}_shexp, ffn_gate_inp_shexp, ffn_{gate,up,down}_exps
  - mtp.norm_emb, mtp.norm_hid, mtp.fc_emb and mtp.fc_hid (the two column halves of fc: embedding first), and
    mtp.output_norm (the final norm)
  - dense matrices BF16, vectors F32 (RMS norm weights +1: the release stores w - 1, checked against the main model's
    GGUF norms 11-28), routed experts IQ4_NL (kindi.qwen4exp_mtp_import.iq4nl).
usage: python -m kindi.qwen35moe_mtp_import SRC_DIR OUT.gguf"""
import json
import os

import numpy as np

from . import qwen4exp_quant as Q
from .qwen4exp_mtp_import import _bf16, _f32, iq4nl, write_gguf

LAYER = 40
LAYER_MAP = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "post_attention_norm.weight",
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.v_proj.weight": "attn_v.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "self_attn.q_norm.weight": "attn_q_norm.weight",
    "self_attn.k_norm.weight": "attn_k_norm.weight",
    "mlp.gate.weight": "ffn_gate_inp.weight",
    "mlp.shared_expert.gate_proj.weight": "ffn_gate_shexp.weight",
    "mlp.shared_expert.up_proj.weight": "ffn_up_shexp.weight",
    "mlp.shared_expert.down_proj.weight": "ffn_down_shexp.weight",
    "mlp.shared_expert_gate.weight": "ffn_gate_inp_shexp.weight",
}
TOP_MAP = {"pre_fc_norm_embedding.weight": "mtp.norm_emb.weight", "pre_fc_norm_hidden.weight": "mtp.norm_hid.weight",
           "norm.weight": "mtp.output_norm.weight"}
NORM_PLUS_ONE = ("mtp.norm_emb.weight", "mtp.norm_hid.weight", "mtp.output_norm.weight",
                 "blk.%d.attn_norm.weight" % LAYER, "blk.%d.post_attention_norm.weight" % LAYER,
                 "blk.%d.attn_q_norm.weight" % LAYER, "blk.%d.attn_k_norm.weight" % LAYER)


def convert(src, out, log=print):
    info = json.load(open(os.path.join(src, "tensors.json"), encoding="utf-8"))
    raw = lambda k: _bf16(os.path.join(src, k + ".bin"), info[k]["shape"])   # noqa: E731
    tensors = []

    def add(name, a16):
        if a16.ndim == 1 or a16.shape[0] == 1:
            v = _f32(a16.reshape(-1))
            if name in NORM_PLUS_ONE:
                v = v + 1.0
            tensors.append((name, [v.size], Q.F32, v.astype(np.float32).tobytes()))
        else:
            tensors.append((name, list(a16.shape[::-1]), Q.BF16, np.ascontiguousarray(a16).tobytes()))

    for k, g in TOP_MAP.items():
        add(g, raw("mtp." + k))
    fc = raw("mtp.fc.weight")                                     # [H, 2H]: [embedding | hidden]
    H = fc.shape[0]
    add("mtp.fc_emb.weight", fc[:, :H])
    add("mtp.fc_hid.weight", fc[:, H:])
    p = "mtp.layers.0."
    for k, g in LAYER_MAP.items():
        add("blk.%d.%s" % (LAYER, g), raw(p + k))
    gu_shape, dn_shape = info[p + "mlp.experts.gate_up_proj"]["shape"], info[p + "mlp.experts.down_proj"]["shape"]
    E = gu_shape[0]
    gu = np.memmap(os.path.join(src, p + "mlp.experts.gate_up_proj.bin"), np.uint16, "r", shape=tuple(gu_shape))
    dn = np.memmap(os.path.join(src, p + "mlp.experts.down_proj.bin"), np.uint16, "r", shape=tuple(dn_shape))
    two_f = gu_shape[1] if gu_shape[2] == H else gu_shape[2]
    Fd = two_f // 2
    gate, up, down = bytearray(), bytearray(), bytearray()
    for e in range(E):
        m = _f32(np.asarray(gu[e]))
        if m.shape != (two_f, H):
            m = m.T
        gate += iq4nl(np.ascontiguousarray(m[:Fd]).reshape(-1)).tobytes()
        up += iq4nl(np.ascontiguousarray(m[Fd:]).reshape(-1)).tobytes()
        d_ = _f32(np.asarray(dn[e]))
        if d_.shape != (H, Fd):
            d_ = d_.T
        down += iq4nl(np.ascontiguousarray(d_).reshape(-1)).tobytes()
        if log and e % 64 == 63:
            log("  experts %d/%d" % (e + 1, E))
    tensors.append(("blk.%d.ffn_gate_exps.weight" % LAYER, [H, Fd, E], Q.IQ4_NL, bytes(gate)))
    tensors.append(("blk.%d.ffn_up_exps.weight" % LAYER, [H, Fd, E], Q.IQ4_NL, bytes(up)))
    tensors.append(("blk.%d.ffn_down_exps.weight" % LAYER, [Fd, H, E], Q.IQ4_NL, bytes(down)))
    kv = {"general.architecture": "qwen35moe-mtp", "general.name": "Qwen3.6-35B-A3B MTP head",
          "general.license": "apache-2.0", "general.source.repo": "Qwen/Qwen3.6-35B-A3B",
          "qwen35moe-mtp.layer": LAYER, "qwen35moe-mtp.expert_type": "IQ4_NL"}
    write_gguf(out, kv, tensors)
    return out


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="the fetched MTP tensors (tools/qwen4exp_mtp_fetch.py) -> qwen35moe-mtp.gguf")
    ap.add_argument("src")
    ap.add_argument("out")
    a = ap.parse_args(argv)
    convert(a.src, a.out)
    print("wrote %s (%.2f GB)" % (a.out, os.path.getsize(a.out) / 1e9))


if __name__ == "__main__":
    main()
