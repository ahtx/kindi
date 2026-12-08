"""kindi convert: supported Ternary-Bonsai-2 / 2.5 PTQ1_0 / PQ2_0 / Q2_0 GGUF -> Kindi weight pack. Exact (same
information, new layout).

Ternary tensors (GGUF type 143 = PTQ1_0: per 128 weights, qs[24] | qh[2] | fp16 scale d; 5 trits per byte;
142 = PQ2_0: per 128 weights, fp16 scale d then 32 bytes of 2-bit slots; 42 = Q2_0: the same 2-bit slots in
64-weight blocks) are re-coded 4 trits per byte by default (byte = t0 + 3 t1 + 9 t2 + 27 t3, t in {0,1,2},
weight = (t-1) * d); `trit_pack=5` writes 24 five-trit bytes plus two four-trit bytes per 128 weights instead
(26 code bytes rather than 32). Both are laid out slot-major ([slot][row]); the scales are transposed to
[phase][row]. The 4-trit layout is repacked by the CUDA/ROCm engine at load time (layout.py); the 5-trit
layout is decoded directly by `pack_gemv5` on the Arc and re-encoded only by the CPU oracle. The Hadamard rotation Prism ML folded into the weights stays folded: the engine applies the
matching transform to the activations, using the sign vectors stored in the GGUF (prism.hadamard.*).
Float32 tensors are copied verbatim; BF16, FP8 E4M3 and FP8 E5M2 tensors are widened exactly to float32.
Vocabulary and BPE merges come from the GGUF tokenizer metadata.

Pack files: bcodes.bin, dpm.bin, f32.bin, signs_2048.f32, signs_6144.f32, vocab.json, merges.txt, index.json,
bcodes_index.json, kindi_pack.json."""
import contextlib
import glob
import hashlib
import json
import os
import shutil
import time
import uuid

import numpy as np

from . import __version__
from .dtypes import BF16, FP8_E4M3, FP8_E5M2, bf16_to_f32, fp8_to_f32
from .gguf import GGUF
from .trit5 import BYTES_PER_PHASE as TRIT5_BYTES
from .trit5 import phase_bytes5

PTQ1_0, PQ2_0, Q2_0, F32 = 143, 142, 42, 0
# ternary tensor type -> (weights per scale group, block bytes, name). The pack keeps one fp16 scale per 128
# weights, so a Q2_0 file (upstream type 42, groups of 64) is folded two groups at a time.
TERNARY = {PTQ1_0: (128, 28, "PTQ1_0"), PQ2_0: (128, 34, "PQ2_0"), Q2_0: (64, 18, "Q2_0")}
# One code byte -> its trits, in ggml's staged order. The old decoder ran 14 block-wide
# multiply/mask stages per chunk; a table turns the same arithmetic into one gather.
POW3 = np.array([1, 3, 9, 27, 81, 243], dtype=np.uint32)
_POW3 = POW3[:5]                            # the five trits in a PTQ1_0 code byte
_TRIT5 = np.empty((256, 5), dtype=np.uint8)
for _b in range(256):
    for _n in range(5):
        _TRIT5[_b, _n] = (((_b * _POW3[_n]) & 0xFF) * 3) >> 8
_TRIT4 = np.empty((256, 4), dtype=np.uint8)
for _b in range(256):
    for _n in range(4):
        _TRIT4[_b, _n] = (_b >> (2 * _n)) & 3
PROFILES = {
    (24, 2048, 6144, 8, 2, 16): "Ternary-Bonsai-2-2B",
    (32, 2560, 9216, 16, 4, 16): "Ternary-Bonsai-2-4B",
    (32, 4096, 12288, 16, 4, 16): "Ternary-Bonsai-2-9B",
    # Bonsai 2 and Bonsai 2.5 27B share this geometry (verified from the 2.5 GGUF header, 2026-11-24)
    (64, 5120, 17408, 24, 4, 16): "Ternary-Bonsai-2-27B / 2.5-27B",
}

def mtp_head_block(profile, names):
    """The extra block of a Ternary-Bonsai ``-mtp`` GGUF, or None.

    Prism ML ships the 2.5 27B draft head in the same file: a 65th block (``blk.64``) holding one
    decoder layer plus ``nextn.{eh_proj,enorm,hnorm,shared_head_norm}``. Everything before it is the
    64-layer language model, so the pack is built from those blocks and the head is recorded in the
    manifest instead of being converted into a model layer.
    """
    if not profile or profile[0] is None:
        return None
    n = int(profile[0]) - 1
    if (n,) + tuple(profile[1:]) not in PROFILES:
        return None
    names = set(names)
    if "blk.%d.nextn.eh_proj.weight" % n not in names:
        return None
    if any(x.startswith("blk.%d." % (n + 1)) for x in names):
        return None
    return n


PACK_FORMAT = 1


def trits_from_raw(raw):
    """raw (nb, 28) uint8 PTQ1_0 blocks -> (nb, 128) trits in {0,1,2} (ggml's staged element order).

    One 256-entry table holds the five trits of every code byte, so the decoder is one gather and
    three transposes rather than 14 block-wide multiply/mask stages. The table is built from the same
    scalar arithmetic a byte-at-a-time decoder uses; `tests/test_convert.py` checks every byte value.
    """
    if raw.ndim != 2 or raw.shape[1] != 28:
        raise SystemExit("kindi convert: PQ1_0 blocks must be 28 bytes (got shape %r)"
                         % (tuple(raw.shape),))
    raw = np.asarray(raw, dtype=np.uint8)      # the block format is bytes; tolerate a wider integer view
    nb = raw.shape[0]
    dec = _TRIT5[raw[:, :26]]
    out = np.empty((nb, 128), dtype=np.uint8)
    out[:, :80] = dec[:, :16].transpose(0, 2, 1).reshape(nb, 80)
    out[:, 80:120] = dec[:, 16:24].transpose(0, 2, 1).reshape(nb, 40)
    out[:, 120:] = dec[:, 24:26, :4].transpose(0, 2, 1).reshape(nb, 8)
    return out


def trits_from_slots(raw, group, label="Q2_0"):
    """raw (nb, 2 + group/4) uint8 Q2_0 / PQ2_0 blocks -> (nb, group) trits in {0,1,2}.

    Both types use the same 2-bit codec: element j is byte 2 + j/4, bits 2*(j%4), and the code is
    round(w/d) + 1, so 0 = -d, 1 = 0, 2 = +d. Code 3 (+2d) has no ternary value: the pack stores
    ternary weights only, so it is refused instead of being folded in.
    """
    if group <= 0 or group % 4:
        raise SystemExit("kindi convert: %s group size must be a positive multiple of 4 (got %r)"
                         % (label, group))
    want = 2 + group // 4
    if raw.ndim != 2 or raw.shape[1] != want:
        raise SystemExit("kindi convert: %s blocks must be %d bytes for a group of %d (got shape %r)"
                         % (label, want, group, tuple(raw.shape)))
    raw = np.asarray(raw, dtype=np.uint8)      # the block format is bytes; tolerate a wider integer view
    q = _TRIT4[raw[:, 2:]].reshape(raw.shape[0], group)
    if q.size and int(q.max()) > 2:
        raise SystemExit("kindi convert: a %s block uses code 3 (+2*scale); the pack stores ternary weights only"
                         % label)
    return q


def q2_groups(tr, d, rows, spr):
    """Q2_0's two 64-weight groups -> one 128-weight group: (rows*spr*2, 64) trits and (rows*spr*2,) fp16 scale
    bits -> (rows, spr*128) trits and (rows, spr) scale bits, where spr = ne0/128 is the pack's scale groups per
    row. The pack keeps one scale per 128 weights, so the two halves must carry the same fp16 scale; a file that
    does not (a legacy 128-group Q2_0 read as 64) is refused here."""
    tr = tr.reshape(rows, spr, 128)
    d = d.reshape(rows, spr, 2)
    if not np.array_equal(d[:, :, 0], d[:, :, 1]):
        bad = int(np.count_nonzero(d[:, :, 0] != d[:, :, 1]))
        raise SystemExit("kindi convert: %d Q2_0 128-groups hold two different 64-group scales; the pack keeps "
                         "one scale per 128 weights (legacy group-128 file?)" % bad)
    return tr.reshape(rows, spr * 128), np.ascontiguousarray(d[:, :, 0])


def phase_bytes(tr):
    """(nb, N) trits -> (nb, N/4) bytes, byte s = t0 + 3 t1 + 9 t2 + 27 t3 of elements 4s .. 4s+3."""
    tr = np.asarray(tr, dtype=np.uint8)
    if tr.shape[0] == 0 and tr.shape[1] % 4 == 0:
        return np.empty((0, tr.shape[1] // 4), dtype=np.uint8)
    g = tr.reshape(tr.shape[0], -1, 4)
    # The largest byte is 2 + 3*2 + 9*2 + 27*2 = 80, so uint8 arithmetic is exact and does not wrap.
    # Keeping every stage in uint8 avoids the full int32 copy the old expression made for a 27B file.
    return g[:, :, 0] + 3 * g[:, :, 1] + 9 * g[:, :, 2] + 27 * g[:, :, 3]


def phase_bytes_for(tr, trit_pack):
    """The pack's code bytes: 4-trit by default, or the 5-trit layout when asked for."""
    if trit_pack == 4:
        return phase_bytes(tr)
    if trit_pack == 5:
        return phase_bytes5(tr)
    raise ValueError("trit_pack must be 4 or 5, got %r" % (trit_pack,))


def selftest():
    rng = np.random.RandomState(7)
    tr = rng.randint(0, 3, size=(4096, 128)).astype(np.uint8)
    b = phase_bytes(tr).astype(np.int32)
    back = np.stack([b % 3, (b // 3) % 3, (b // 9) % 3, (b // 27) % 3], axis=2).reshape(-1, 128)
    assert np.array_equal(back, tr), "trit/byte round trip failed"
    b5 = phase_bytes5(tr)
    assert b5.shape == (4096, 26), "5-trit pack must use 26 bytes per 128 weights"
    five, tail = b5[:, :24].astype(np.int32), b5[:, 24:26].astype(np.int32)
    back5 = np.concatenate((
        np.stack([(five // p) % 3 for p in (1, 3, 9, 27, 81)], axis=2).reshape(-1, 120),
        np.stack([(tail // p) % 3 for p in (1, 3, 9, 27)], axis=2).reshape(-1, 8)), axis=1)
    assert np.array_equal(back5, tr), "5-trit trit/byte round trip failed"


def sha256(path, bufsize=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            c = f.read(bufsize)
            if not c:
                break
            h.update(c)
    return h.hexdigest()


def _refusal_for(g):
    """The refusal a recognized-but-unconvertible file gets, else None (looped first)."""
    try:
        from .looped import refusal as looped_refusal
    except ImportError:                     # 0.9.6 has no looped-transformer refusal module
        looped_refusal = None
    reason = looped_refusal(g) if looped_refusal is not None else None
    if reason:
        return reason
    from .dory import refusal as dory_refusal
    return dory_refusal(g)


def file_refusal(gguf_path):
    """The file type decides: what this GGUF is worth a refusal, else None.

    `kindi convert` asked the destination for permission first, so a Dory file pointed at a
    directory that already held a pack answered "already holds a pack" and never reached the
    Dory refusal in `kindi/dory.py`. The caller runs this before any destination check.
    """
    return _refusal_for(GGUF(gguf_path))


def convert(gguf_path, out_dir, log=print, trit_pack=4):
    t0 = time.time()
    if trit_pack not in (4, 5):
        raise SystemExit("kindi convert: --trit-pack must be 4 or 5, got %r" % (trit_pack,))
    selftest()
    g = GGUF(gguf_path)
    arch = g.kv.get("general.architecture")
    if trit_pack == 5 and arch != "qwen35":
        raise SystemExit("kindi convert: --trit-pack 5 is implemented for the qwen35 Bonsai "
                         "path only, not %r" % (arch,))
    reason = _refusal_for(g)
    if reason:
        raise SystemExit("kindi convert: " + reason)
    try:
        from .moe_compat import unsupported_reason
    except ImportError:                     # 0.9.6 has no small-MoE refusal module
        unsupported_reason = lambda _g: None
    if arch == "gemma4":
        from .gemma4 import inspect_model
        try:
            info = inspect_model(gguf_path)
        except ValueError:
            # The 26B-A4B MoE has the gemma4 architecture key but a different geometry and
            # expert tensors. Name that explicitly instead of leaking the E4B shape error.
            reason = unsupported_reason(g)
            if reason:
                raise SystemExit("kindi convert: " + reason) from None
            raise
        os.makedirs(out_dir, exist_ok=True)
        manifest = {
            "kindi_version": __version__, "pack_format": PACK_FORMAT, "backend": "kindi_gemma4",
            "model": info["name"], "model_id": "nemotron-bolt-e4b" if "Nemotron" in info["name"] else "gemma4",
            "source_file": os.path.basename(gguf_path), "model_path": os.path.abspath(gguf_path),
            "source_sha256": sha256(gguf_path), "context_length": info["context_length"],
            "dimensions": info["dimensions"], "tensor_count": info["tensor_count"],
            "tensor_types": info["tensor_types"], "native_status": "Kindi Gemma 4 CUDA decoder",
        }
        with open(os.path.join(out_dir, "kindi_pack.json"), "w") as f:
            json.dump(manifest, f, indent=2)
        log("recognized Gemma 4 GGUF: %d tensors, %s quantization; Kindi native CUDA decoder" %
            (info["tensor_count"], info["tensor_types"]))
        return manifest
    from . import cascade, inkling2_cli, lightning_cli, nanbeige_cli, qwen4exp_cli
    if cascade.is_cascade(g):
        return cascade.convert(g, gguf_path, out_dir, __version__, PACK_FORMAT, sha256, log=log)
    if inkling2_cli.is_inkling(g):            # Inkling 2 Mini: the weights stay in the GGUF file
        return inkling2_cli.convert(g, gguf_path, out_dir, __version__, PACK_FORMAT, sha256, log=log)
    if qwen4exp_cli.is_qwen4exp(g):           # Qwen3.8-Flash-Next: the weights stay in the GGUF shards
        return qwen4exp_cli.convert(g, gguf_path, out_dir, __version__, PACK_FORMAT, log=log)
    moe_reason = unsupported_reason(g)
    if moe_reason:
        raise SystemExit("kindi convert: " + moe_reason)
    if lightning_cli.is_lightning(g):
        return lightning_cli.convert(g, gguf_path, out_dir, __version__, PACK_FORMAT, sha256, log=log)
    if nanbeige_cli.is_llama_iq(g):
        return nanbeige_cli.convert(g, gguf_path, out_dir, __version__, PACK_FORMAT, sha256, log=log)
    if arch != "qwen35":
        raise SystemExit("kindi convert: expected a qwen35, Gemma 4, llama (K / I-quant) or nemotron_h_moe GGUF, got %r" % arch)
    profile = (g.kv.get("qwen35.block_count"), g.kv.get("qwen35.embedding_length"),
               g.kv.get("qwen35.feed_forward_length"), g.kv.get("qwen35.attention.head_count"),
               g.kv.get("qwen35.attention.head_count_kv"), g.kv.get("qwen35.ssm.group_count"))
    mtp_block = None
    if profile not in PROFILES:
        mtp_block = mtp_head_block(profile, [t[0] for t in g.tensors])
        if mtp_block is None:
            raise SystemExit("kindi convert: unsupported Ternary-Bonsai-2/2.5 dimensions %r" % (profile,))
        # the file is the same language model plus one head block: convert the model, not the head
        profile = (mtp_block,) + tuple(profile[1:])
        log("MTP head: blk.%d is the draft head, not a model layer; converting the %d-layer language model"
            % (mtp_block, profile[0]))
    # the draft head carries its own types (the 2.5 -mtp file stores blk.64 as Q4_0); it is not converted,
    # so it must not decide whether the language model's formats are supported
    types = {t[2] for t in g.tensors
             if mtp_block is None or not t[0].startswith("blk.%d." % mtp_block)}
    if not types <= {PTQ1_0, PQ2_0, Q2_0, F32, BF16, FP8_E4M3, FP8_E5M2}:
        raise SystemExit("kindi convert: needs a PTQ1_0, PQ2_0 or Q2_0 GGUF (found tensor types %s)" % sorted(types))
    hd = {k.split("prism.hadamard.")[-1]: v for k, v in g.kv.items() if k.startswith("prism.hadamard.")}
    sv = np.array(hd["sign_values"], dtype=np.float32)
    signs, off = {}, 0
    for w in hd["sign_widths"]:
        signs[int(w)] = sv[off:off + int(w)]
        off += int(w)
    folded = set(hd.get("weight_names", []))
    if hd.get("tied_output"):
        folded |= set(hd.get("inverse_weight_names", []))
    os.makedirs(out_dir, exist_ok=True)
    for width, values in signs.items():
        values.astype("<f4").tofile(os.path.join(out_dir, "signs_%d.f32" % width))
    with open(os.path.join(out_dir, "vocab.json"), "w") as f:
        json.dump(g.kv["tokenizer.ggml.tokens"], f)
    with open(os.path.join(out_dir, "merges.txt"), "w", encoding="utf-8") as f:
        for m in g.kv["tokenizer.ggml.merges"]:
            f.write(m + "\n")

    index = {"tensors": {}, "base": g.data_start, "trit_pack": trit_pack,
             "hadamard": {"tied_output": bool(hd.get("tied_output")), "sign_widths": [int(x) for x in hd["sign_widths"]]}}
    bindex = {"tensors": {}, "trit_pack": trit_pack}
    code_bytes_per_phase = TRIT5_BYTES if trit_pack == 5 else 32
    # the ExitStack closes the four multi-GB files even when a bad tensor raises mid-conversion
    stack = contextlib.ExitStack()
    fb = stack.enter_context(open(os.path.join(out_dir, "bcodes.bin"), "wb"))
    fd = stack.enter_context(open(os.path.join(out_dir, "dpm.bin"), "wb"))
    ff = stack.enter_context(open(os.path.join(out_dir, "f32.bin"), "wb"))
    src = stack.enter_context(open(gguf_path, "rb"))
    bc_off = dpm_off = f32_off = 0
    n_t = 0
    head_names = []
    n_total = sum(1 for t in g.tensors
                  if mtp_block is None or not t[0].startswith("blk.%d." % mtp_block))
    for name, ne, ty, toff in g.tensors:
        if mtp_block is not None and name.startswith("blk.%d." % mtp_block):
            head_names.append(name)               # the draft head: recorded below, never a model layer
            continue
        ne0 = ne[0]
        rows = 1
        for x in ne[1:]:
            rows *= x
        rec = {"dims": list(reversed(ne)), "type": ty, "folded": name in folded, "rows": rows, "ne0": ne0}
        src.seek(g.data_start + toff)
        if ty in TERNARY:
            group, bsize, label = TERNARY[ty]
            bpr = ne0 // group                       # scale groups in the file per row
            spr = ne0 // 128                         # scale groups in the pack per row
            if ne0 % group:
                raise SystemExit("kindi convert: %s tensor %s has %d columns, not a multiple of %d"
                                 % (label, name, ne0, group))
            out = np.empty((rows, (ne0 // 128) * code_bytes_per_phase), dtype=np.uint8)
            dm = np.empty((rows, spr), dtype=np.uint16)
            RC = 16384
            for c0 in range(0, rows, RC):
                c1 = min(rows, c0 + RC)
                raw = np.frombuffer(src.read(bsize * (c1 - c0) * bpr), dtype=np.uint8).reshape((c1 - c0) * bpr, bsize)
                if ty == PTQ1_0:
                    tr = trits_from_raw(raw)
                    d = np.frombuffer(raw[:, 26:28].tobytes(), dtype=np.uint16).reshape(c1 - c0, bpr)
                else:
                    tr = trits_from_slots(raw, group, label)
                    d = np.frombuffer(raw[:, 0:2].tobytes(), dtype=np.uint16).reshape(c1 - c0, bpr)
                    if ty == Q2_0:
                        tr, d = q2_groups(tr, d, c1 - c0, spr)
                out[c0:c1] = phase_bytes_for(tr.reshape(c1 - c0, ne0), trit_pack)
                dm[c0:c1] = d
            fb.write(np.ascontiguousarray(out.T).tobytes())          # [slot][row]
            fd.write(np.ascontiguousarray(dm.T).tobytes())           # [phase][row]
            rec.update({"bc_off": bc_off, "dpm_off": dpm_off})
            bindex["tensors"][name] = {"bc_off": bc_off, "dpm_off": dpm_off, "rows": rows, "ne0": ne0}
            # 32 code bytes per 128 weights for 4-trit, 26 for 5-trit, whatever the source group size
            bc_off += rows * (ne0 // 128) * code_bytes_per_phase
            dpm_off += rows * spr * 2           # and keeps one fp16 scale per 128 weights
        else:
            n = rows * ne0
            if ty == BF16:                      # the 27B stores ssm_alpha / ssm_beta in bf16: widen exactly to f32
                v = bf16_to_f32(np.frombuffer(src.read(2 * n), dtype="<u2"))
                ff.write(v.astype("<f4").tobytes())
            elif ty in (FP8_E4M3, FP8_E5M2):    # FP8 auxiliary tensors: exact decode, then the ordinary f32 path
                v = fp8_to_f32(np.frombuffer(src.read(n), dtype=np.uint8), ty)
                ff.write(v.astype("<f4").tobytes())
            else:
                ff.write(np.frombuffer(src.read(4 * n), dtype="<f4").tobytes())
            rec.update({"f32_off": f32_off, "nfloats": n})
            f32_off += 4 * n
        index["tensors"][name] = rec
        n_t += 1
        if n_t % 40 == 0:
            log("  %d / %d tensors" % (n_t, n_total))
    stack.close()
    with open(os.path.join(out_dir, "index.json"), "w") as f:
        json.dump(index, f)
    with open(os.path.join(out_dir, "bcodes_index.json"), "w") as f:
        json.dump(bindex, f)
    log("hashing the source file ...")
    fmt = sorted({TERNARY[t][2] for t in types if t in TERNARY})
    manifest = {"kindi_version": __version__, "pack_format": PACK_FORMAT, "trit_pack": trit_pack,
                "model": g.kv.get("general.name"),
                "source_format": fmt[0] if len(fmt) == 1 else ("mixed " + "+".join(fmt) if fmt else "f32"),
                "source_file": os.path.basename(gguf_path), "source_sha256": sha256(gguf_path),
                "tensors": n_t, "bcodes_bytes": bc_off, "dpm_bytes": dpm_off, "f32_bytes": f32_off,
                "vocab": len(g.kv["tokenizer.ggml.tokens"]), "context_length": g.kv.get("qwen35.context_length"),
                "dimensions": {"layers": profile[0], "width": profile[1], "ffn": profile[2],
                               "heads": profile[3], "kv_heads": profile[4], "groups": profile[5],
                               "head_dim": g.kv["qwen35.attention.key_length"],
                               "rope_dim": g.kv["qwen35.rope.dimension_count"],
                               "state_size": g.kv["qwen35.ssm.state_size"],
                               "gdn_inner": g.kv["qwen35.ssm.inner_size"],
                               "rope_base": g.kv["qwen35.rope.freq_base"],
                               "full_attention_interval": g.kv["qwen35.full_attention_interval"]},
                # Hadamard block of the folded inputs (prism v2: 512, v1: e.g. 4096) and the output head tensor
                "hadamard_block": int(hd.get("block_size", 512)),
                "head": "output.weight" if any(t[0] == "output.weight" for t in g.tensors) else "token_embd.weight",
                # the chat template: the 27B's differs from the 2B/4B/9B one (chat.template_variant)
                "chat_template": g.kv.get("tokenizer.chat_template", "")}
    if mtp_block is not None:
        manifest["mtp_head"] = {
            "block": mtp_block, "tensors": head_names,
            "note": "the file's MTP draft head, left out of the pack: Kindi runs the base language model "
                    "and does not draft with the 27B head (docs/MTP.md)"}

    # B16: each pack file's size, fast hash and sha256, checked before the pack is used (kindi.packcheck)
    from .packcheck import record
    manifest["files"] = record(out_dir, log)
    with open(os.path.join(out_dir, "kindi_pack.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    log("pack written to %s (%.0f MB) in %.0fs" % (out_dir, (bc_off + dpm_off + f32_off) / 1e6, time.time() - t0))
    return manifest


def _remove_path(path):
    """Best-effort removal of a file, symlink or tree; a recovered pack must not fail on cleanup."""
    if not os.path.lexists(path):
        return
    try:
        if os.path.islink(path) or not os.path.isdir(path):
            os.remove(path)
        else:
            shutil.rmtree(path)
    except OSError:
        pass


@contextlib.contextmanager
def _pack_lock(out):
    """One converter per output directory, across threads and processes.

    Recovery deletes stale `<out>.tmp-*` trees, so two simultaneous conversions would otherwise
    delete each other's work. The lock file stays beside the pack; it carries no state.
    """
    fd = os.open(out + ".kindi-lock", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        if os.name == "nt":
            import msvcrt
            if os.fstat(fd).st_size == 0:
                os.write(fd, b"\0")
            os.lseek(fd, 0, os.SEEK_SET)
            while True:                    # LK_LOCK gives up after ~10 s; a pack can take minutes
                try:
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    break
                except OSError as e:
                    if e.errno not in (11, 13, 35) and getattr(e, "winerror", None) != 33:
                        raise                  # a real permission/filesystem failure must not hang
                    time.sleep(0.1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        if os.name == "nt":
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                import msvcrt
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
        os.close(fd)


def _recover_pack(out):
    """Finish or roll back an interrupted swap before building a new pack.

    `<out>.kindi-swap` marks the only window in which `<out>` may be absent: the old pack has been
    renamed to `<out>.kindi-old` and the new one is not in place yet. A process killed there is
    recovered on the next conversion. Without the marker the backup is not ours, so it is left
    alone rather than deleted. Stale build directories are discarded.
    """
    old = out + ".kindi-old"
    marker = out + ".kindi-swap"
    if os.path.lexists(marker):
        if os.path.lexists(old):
            if os.path.lexists(out):
                _remove_path(old)      # the new pack won the race; the backup is stale
                if os.path.lexists(old):
                    raise SystemExit("kindi convert: could not remove %s; retry after fixing its permissions" % old)
            else:
                os.replace(old, out)   # the process died between the two renames
        _remove_path(marker)
    elif os.path.lexists(old):
        raise SystemExit("kindi convert: %s exists without a swap marker; remove it before rebuilding" % old)
    for tmp in glob.glob(glob.escape(out) + ".tmp-*"):
        _remove_path(tmp)


def convert_atomic(gguf_path, out_dir, log=print, trit_pack=4):
    """Build into a sibling temporary directory, then swap it in as one unit.

    A failed conversion used to leave newly written files beside the old manifest, so the directory
    still looked like a valid pack. The old pack is kept until the new one is complete; the swap is
    two same-volume renames, and the backup is removed only after the new pack is in place. A hard
    crash between those renames is recovered by `_recover_pack` on the next conversion.
    """
    out = os.path.abspath(out_dir)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with _pack_lock(out):
        _recover_pack(out)
        tmp = "%s.tmp-%s" % (out, uuid.uuid4().hex[:8])
        backup = out + ".kindi-old"
        marker = out + ".kindi-swap"
        moved_old = False
        try:
            # keep the historical three-argument call for the default pack, so existing
            # monkeypatched converters and embedders keep working unchanged
            if trit_pack == 4:
                manifest = convert(gguf_path, tmp, log=log)
            else:
                manifest = convert(gguf_path, tmp, log=log, trit_pack=trit_pack)
            if os.path.lexists(out):
                with open(marker, "w", encoding="ascii") as f:
                    f.write("swap\n")      # the content is never read; a path here breaks non-ASCII roots
                    f.flush()
                    os.fsync(f.fileno())
                try:
                    os.replace(out, backup)
                except BaseException:
                    _remove_path(marker)
                    raise
                moved_old = True
            try:
                os.replace(tmp, out)
            except BaseException:
                if moved_old and not os.path.lexists(out):
                    os.replace(backup, out)
                    _remove_path(marker)
                raise
            if moved_old:
                _remove_path(backup)
                if not os.path.lexists(backup):   # keep the marker if cleanup failed, so recovery retries
                    _remove_path(marker)
            return manifest
        finally:
            _remove_path(tmp)
