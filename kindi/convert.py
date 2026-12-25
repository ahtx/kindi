"""kindi convert: supported Ternary-Bonsai PTQ1_0 GGUF -> Kindi weight pack. Exact (same information, new layout).

Ternary tensors (GGUF type 143 = PTQ1_0: per 128 weights, qs[24] | qh[2] | fp16 scale d; 5 trits per byte) are
re-coded 4 trits per byte (byte = t0 + 3 t1 + 9 t2 + 27 t3, t in {0,1,2}, weight = (t-1) * d) and laid out
slot-major ([slot][row]); the scales are transposed to [phase][row]. The engine repacks this at load time into its
own layout (layout.py). The Hadamard rotation Prism ML folded into the weights stays folded: the engine applies the
matching transform to the activations, using the sign vectors stored in the GGUF (prism.hadamard.*).
Float32 tensors are copied verbatim. Vocabulary and BPE merges come from the GGUF tokenizer metadata.

Pack files: bcodes.bin, dpm.bin, f32.bin, signs_2048.f32, signs_6144.f32, vocab.json, merges.txt, index.json,
bcodes_index.json, kindi_pack.json."""
import hashlib
import json
import os
import time

import numpy as np

from . import __version__
from .catalog_id import catalog_id
from .gguf import GGUF

PTQ1_0, F32, BF16 = 143, 0, 30
BONSAI25_27B = "bonsai25-27b"
BONSAI25_27B_NAME = "Ternary-Bonsai-2.5-27B"
POW3 = np.array([1, 3, 9, 27, 81, 243], dtype=np.uint32)
PROFILES = {
    (24, 2048, 6144, 8, 2, 16): "Ternary-Bonsai-2-2B",
    (32, 2560, 9216, 16, 4, 16): "Ternary-Bonsai-2-4B",
    (32, 4096, 12288, 16, 4, 16): "Ternary-Bonsai-2-9B",
    (64, 5120, 17408, 24, 4, 16): "Ternary-Bonsai-2-27B",
}
PACK_FORMAT = 1


def trits_from_raw(raw):
    """raw (nb, 28) uint8 PTQ1_0 blocks -> (nb, 128) trits in {0,1,2} (ggml's staged element order)."""
    nb = raw.shape[0]
    out = np.empty((nb, 128), dtype=np.uint8)
    for n in range(5):
        q = (raw[:, 0:16].astype(np.uint32) * POW3[n]) & 0xFF
        out[:, n * 16:(n + 1) * 16] = (q * 3) >> 8
    for n in range(5):
        q = (raw[:, 16:24].astype(np.uint32) * POW3[n]) & 0xFF
        out[:, 80 + n * 8:88 + n * 8] = (q * 3) >> 8
    for n in range(4):
        q = (raw[:, 24:26].astype(np.uint32) * POW3[n]) & 0xFF
        out[:, 120 + n * 2:122 + n * 2] = (q * 3) >> 8
    return out


def phase_bytes(tr):
    """(nb, 128) trits -> (nb, 32) bytes, byte s = t0 + 3 t1 + 9 t2 + 27 t3 of elements 4s .. 4s+3."""
    g = tr.reshape(-1, 32, 4).astype(np.uint8, copy=False)
    # All terms and their sum (at most 80) fit in uint8.
    return g[:, :, 0] + 3 * g[:, :, 1] + 9 * g[:, :, 2] + 27 * g[:, :, 3]


def selftest():
    rng = np.random.RandomState(7)
    tr = rng.randint(0, 3, size=(4096, 128)).astype(np.uint8)
    b = phase_bytes(tr).astype(np.int32)
    back = np.stack([b % 3, (b // 3) % 3, (b // 9) % 3, (b // 27) % 3], axis=2).reshape(-1, 128)
    assert np.array_equal(back, tr), "trit/byte round trip failed"


_SHA = {}


def sha256(path, bufsize=1 << 22):
    st = os.stat(path)
    key = (os.path.abspath(path), st.st_size, st.st_mtime_ns)
    if key not in _SHA:
        _SHA[key] = _sha256(path, bufsize)
    return _SHA[key]


def _sha256(path, bufsize=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            c = f.read(bufsize)
            if not c:
                break
            h.update(c)
    return h.hexdigest()


BACKENDS = ("gemma4", "inkling", "qwen4exp", "lightning", "nanbeige", "ternary", "dense")


# Measured on an RTX 3080 (10 GB), greedy, same file and context: (read tokens/s at 2048, write tokens/s). Where a specialized
# engine and the dense-family engine can both load a file, the faster one is the route (choose_backend asks FASTEST).
MEASURED = {
    "llama-8b-q4_k_m": {"nanbeige": (4088, 131.2), "dense": (2576, 108.7)},      # Llama 3.1 8B Instruct Q4_K_M
}
FASTEST = {name: max(engines, key=lambda e: engines[e][0] * engines[e][1]) for name, engines in MEASURED.items()}


def both_accept(g):
    """a file that the K / I-quant engine and the dense engine can each load and serve (a llama-architecture K-quant file
    with its own output head)"""
    from . import dense_cli, nanbeige_cli
    return nanbeige_cli.is_llama_iq(g) and dense_cli.is_dense(g)


_CARDS = []


def _cards():
    """[(compute capability, total bytes)] of the CUDA cards this process sees, in CUDA order (CUDA_VISIBLE_DEVICES
    applies); [] without a driver or a card. Asked through the driver library itself, so it needs neither CuPy nor
    PyTorch."""
    import ctypes
    try:
        cu = ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
    except OSError:
        return []
    try:
        if cu.cuInit(0) != 0:
            return []
        n = ctypes.c_int()
        if cu.cuDeviceGetCount(ctypes.byref(n)) != 0:
            return []
        out = []
        for i in range(n.value):
            d, a, b, mem = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_size_t()
            if cu.cuDeviceGet(ctypes.byref(d), i) != 0:
                continue
            cu.cuDeviceGetAttribute(ctypes.byref(a), 75, d)    # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR
            cu.cuDeviceGetAttribute(ctypes.byref(b), 76, d)    # ... _MINOR
            cu.cuDeviceTotalMem_v2(ctypes.byref(mem), d)
            out.append((a.value * 10 + b.value, mem.value))
        return out
    except (AttributeError, OSError):
        return []


def _seen():
    if not _CARDS:
        _CARDS.append(_cards())
    return _CARDS[0]


def dense_runs_here():
    """False where the dense-family engine cannot run: a card before Maxwell (Kepler, sm_3x) among the visible cards.
    PyTorch and the dense kernels start at sm_50. No card, or no driver, answers True: the CPU and the file decide.
    Asked once per process."""
    return all(cc >= 50 for cc, _ in _seen())


DENSE_ROOM = 4 << 30            # the dense engine's K/V cache, prompt buffers and workspace next to the weights


def dense_fits(g):
    """the dense engine runs on one card (the first visible one): False when the file's weights and DENSE_ROOM do not fit
    in it (a 14B Q4_K_M, about 9 GB, on a 10 GB card); the K-quant engine splits the layers over the cards instead.
    No card answers True."""
    cards = _seen()
    if not cards:
        return True
    end = max((off + _nbytes(ne, ty) for _, ne, ty, off in g.tensors), default=0)
    return end + DENSE_ROOM <= cards[0][1]


KQ_BLOCK = {12: 144, 13: 176, 14: 210, 18: 98, 21: 110, 22: 82}   # file bytes per 256 weights (nanbeige.BLOCK)


def _nbytes(ne, ty):
    n = 1
    for x in ne:
        n *= int(x)
    return 4 * n if ty == 0 else n // 256 * KQ_BLOCK.get(ty, 0)


def choose_backend(g, gguf_path=None, force=None):
    """The engine that runs this GGUF. In this order: (1) a catalog model, found by the sha256 of its file, goes to its
    engine whatever its metadata says; (2) the specialized engines by architecture (Gemma 4, Inkling, the Qwen
    Flash-Next family, Nemotron-H Lightning, the llama K / I-quant engines of Nanbeige, MiniCPM5 and LFM3, the ternary
    Bonsai files); (3) the dense-family engine, only for a file no specialized engine accepts, except a qwen2 K-quant
    file (Qwen2.5, DeepSeek-R1-Distill-Qwen) on a card the dense engine cannot run on (Kepler) or too large for its one
    card: the K-quant engine. force: a name from
    BACKENDS (kindi convert --backend). A file that no engine takes raises SystemExit."""
    from . import dense_cli, inkling2_cli, lightning_cli, nanbeige_cli, qwen4exp_cli
    if force:
        if force not in BACKENDS:
            raise SystemExit("kindi convert: --backend is one of %s" % ", ".join(BACKENDS))
        return force
    if gguf_path and os.path.isfile(gguf_path):
        from .catalog import engine_for_sha
        hit = engine_for_sha(sha256(gguf_path))
        if hit:
            return hit[1]
    arch = g.kv.get("general.architecture")
    if arch == "gemma4":
        return "gemma4"
    if inkling2_cli.is_inkling(g):
        return "inkling"
    if qwen4exp_cli.is_qwen4exp(g):
        return "qwen4exp"
    if lightning_cli.is_lightning(g):
        return "lightning"
    if nanbeige_cli.is_llama_iq(g):
        if dense_cli.is_dense(g) and FASTEST["llama-8b-q4_k_m"] == "dense":
            return "dense"
        return "nanbeige"        # (measured faster where both load the file: Llama 3 and Mistral K-quants)
    if arch == "qwen35":
        return "ternary"
    if nanbeige_cli.is_qwen2_kq(g) and not (dense_runs_here() and dense_fits(g)):
        # Qwen2.5 / R1-Distill-Qwen K-quants on Kepler, or too large for the dense engine's one card (14B on 10-12 GB):
        # the K-quant engine (layers split over the cards; on Kepler CuPy, fp32-exact)
        return "nanbeige"
    if dense_cli.is_dense(g):
        return "dense"
    raise SystemExit("kindi convert: expected a qwen35, Gemma 4, llama (K / I-quant), nemotron_h_moe or dense-family "
                     "(Llama, Mistral, Qwen2, Qwen3, Gemma 2/3, Phi-3) GGUF")


def convert(gguf_path, out_dir, log=print, force=None, inkling_engine="upstream"):
    t0 = time.time()
    selftest()
    g = GGUF(gguf_path)
    if inkling_engine == "p4":                # the small-card Inkling-2 engine (kindi/inkling2p): its own pack and file-type checks
        from .inkling2p import cli as p4_cli
        if not p4_cli.is_inkling2(g):
            raise SystemExit("kindi convert: --inkling-engine p4 expects an Inkling-2-Mini GGUF (architecture inkling2 or inkling2_loop)")
        return p4_cli.convert(g, gguf_path, out_dir, __version__, PACK_FORMAT, sha256, log=log)
    from .fingerprint import check_convert
    check_convert(gguf_path, log=log)         # the family and the kernel check: a missing kernel stops here
    if choose_backend(g, gguf_path, force) == "gemma4":
        from .gemma4 import inspect_model
        info = inspect_model(gguf_path)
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
    from . import dense_cli, inkling2_cli, lightning_cli, nanbeige_cli, qwen4exp_cli
    which = choose_backend(g, gguf_path, force)
    if which == "inkling":                    # Inkling 2 Mini: the weights stay in the GGUF file
        return inkling2_cli.convert(g, gguf_path, out_dir, __version__, PACK_FORMAT, sha256, log=log)
    if which == "qwen4exp":                   # Qwen3.8-Flash-Next: the weights stay in the GGUF shards
        return qwen4exp_cli.convert(g, gguf_path, out_dir, __version__, PACK_FORMAT, log=log)
    if which == "lightning":
        return lightning_cli.convert(g, gguf_path, out_dir, __version__, PACK_FORMAT, sha256, log=log)
    if which == "nanbeige":
        return nanbeige_cli.convert(g, gguf_path, out_dir, __version__, PACK_FORMAT, sha256, log=log)
    if which == "dense":                      # Llama, Mistral, Qwen2, Qwen3, Gemma 2/3, Phi-3: the weights stay in the GGUF file
        return dense_cli.convert(g, gguf_path, out_dir, __version__, PACK_FORMAT, sha256, log=log)
    if which != "ternary":
        raise SystemExit("kindi convert: --backend %s does not apply to this file" % which)
    profile = (g.kv.get("qwen35.block_count"), g.kv.get("qwen35.embedding_length"),
               g.kv.get("qwen35.feed_forward_length"), g.kv.get("qwen35.attention.head_count"),
               g.kv.get("qwen35.attention.head_count_kv"), g.kv.get("qwen35.ssm.group_count"))
    if profile not in PROFILES:
        raise SystemExit("kindi convert: unsupported Ternary-Bonsai dimensions %r" % (profile,))
    types = {t[2] for t in g.tensors}
    if not types <= {PTQ1_0, F32, BF16}:
        raise SystemExit("kindi convert: needs the PTQ1_0 GGUF (found tensor types %s)" % sorted(types))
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

    index = {"tensors": {}, "base": g.data_start,
             "hadamard": {"tied_output": bool(hd.get("tied_output")), "sign_widths": [int(x) for x in hd["sign_widths"]]}}
    bindex = {"tensors": {}}
    fb = open(os.path.join(out_dir, "bcodes.bin"), "wb")
    fd = open(os.path.join(out_dir, "dpm.bin"), "wb")
    ff = open(os.path.join(out_dir, "f32.bin"), "wb")
    src = open(gguf_path, "rb")
    bc_off = dpm_off = f32_off = 0
    n_t = 0
    for name, ne, ty, toff in g.tensors:
        ne0 = ne[0]
        rows = 1
        for x in ne[1:]:
            rows *= x
        rec = {"dims": list(reversed(ne)), "type": ty, "folded": name in folded, "rows": rows, "ne0": ne0}
        src.seek(g.data_start + toff)
        if ty == PTQ1_0:
            bpr = ne0 // 128
            out = np.empty((rows, bpr * 32), dtype=np.uint8)
            dm = np.empty((rows, bpr), dtype=np.uint16)
            RC = 16384
            for c0 in range(0, rows, RC):
                c1 = min(rows, c0 + RC)
                raw = np.frombuffer(src.read(28 * (c1 - c0) * bpr), dtype=np.uint8).reshape((c1 - c0) * bpr, 28)
                out[c0:c1] = phase_bytes(trits_from_raw(raw)).reshape(c1 - c0, bpr * 32)
                dm[c0:c1] = np.frombuffer(raw[:, 26:28].tobytes(), dtype=np.uint16).reshape(c1 - c0, bpr)
            fb.write(np.ascontiguousarray(out.T).tobytes())          # [slot][row]
            fd.write(np.ascontiguousarray(dm.T).tobytes())           # [phase][row]
            rec.update({"bc_off": bc_off, "dpm_off": dpm_off})
            bindex["tensors"][name] = {"bc_off": bc_off, "dpm_off": dpm_off, "rows": rows, "ne0": ne0}
            bc_off += rows * bpr * 32
            dpm_off += rows * bpr * 2
        else:
            n = rows * ne0
            if ty == BF16:                      # the 27B stores ssm_alpha / ssm_beta in bf16: widen exactly to f32
                v = np.frombuffer(src.read(2 * n), dtype="<u2").astype(np.uint32) << 16
                ff.write(v.astype("<u4").tobytes())
            else:
                ff.write(np.frombuffer(src.read(4 * n), dtype="<f4").tobytes())
            rec.update({"f32_off": f32_off, "nfloats": n})
            f32_off += 4 * n
        index["tensors"][name] = rec
        n_t += 1
        if n_t % 40 == 0:
            log("  %d / %d tensors" % (n_t, len(g.tensors)))
    for h in (fb, fd, ff, src):
        h.close()
    with open(os.path.join(out_dir, "index.json"), "w") as f:
        json.dump(index, f)
    with open(os.path.join(out_dir, "bcodes_index.json"), "w") as f:
        json.dump(bindex, f)
    log("hashing the source file ...")
    manifest = {"kindi_version": __version__, "pack_format": PACK_FORMAT, "model": g.kv.get("general.name"),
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
    if manifest["model"] == BONSAI25_27B_NAME:
        manifest["model_id"] = BONSAI25_27B
    # the release file this is, by its sha256 (kindi.catalog_id): verify and the served model name use it, so a
    # renamed GGUF still gets its own llama.cpp reference and name
    cid = catalog_id(manifest["source_sha256"])
    if cid:
        manifest["catalog_id"] = cid
    # B16: each pack file's size, fast hash and sha256, checked before the pack is used (kindi.packcheck)
    from .packcheck import record
    manifest["files"] = record(out_dir, log)
    with open(os.path.join(out_dir, "kindi_pack.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    log("pack written to %s (%.0f MB) in %.0fs" % (out_dir, (bc_off + dpm_off + f32_off) / 1e6, time.time() - t0))
    return manifest
