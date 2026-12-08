# SPDX-License-Identifier: AGPL-3.0-only
"""What each model family can do on one Intel Arc card, and what it costs.

This is the model side of the Arc backend, next to the device probe in
:mod:`kindi.intel_caps`.  It reads only metadata and tensor headers: no weight is
loaded, no kernel is compiled and no support claim is made.  The three paths it
names are the ones the tree actually has:

* **Bonsai dense packs** - ``KINDI_DEVICE=intel`` builds ``ArcEngine`` for the
  measured 2.5 27B and Bonsai 2 2B packs; the other packs (including a
  same-shaped Bonsai 2 27B and a 2B pack from another source quantization)
  remain ``intel-step`` probes.  The report
  prices the resident ternary weights and the host K/V cache, including the q8_0
  and k8v4 sizes, so a context can be chosen before the card runs out.
* **Dory 1.0** - ``tools/dory_reference.py --device Arc`` keeps the Q5_K and
  Q6_K matrices in their GGUF blocks on the card.  It is a reference forward,
  not a serving engine; the KV envelope comes from ``kindi.dory``.
* **Qwen4-35B-A3B** - ``tools/qwen4_arc_reference.py --device Arc`` keeps a
  bounded hot set of the routed experts' Q4_K / IQ4_XS / Q5_K blocks on the card,
  with the dense path, attention and the shared expert in the fp32 reference.
  It is a reference forward, not a serving engine.
* **Inkling 2 Mini** - the CPU engine is the only path.  ``inkling2_gpu.cu`` is
  CUDA/NVRTC, so the report says why Arc is not available instead of presenting
  the CUDA modes as a card path.

The fit arithmetic is deliberately conservative and reports the pieces, not a
single verdict: a model can fit the card yet still exceed one allocation (the
Bonsai code blob is chunked), or fit the device while its host K/V is the real
limit at a long context.

    python -m kindi intel-support ~/.kindi/packs/bonsai-2.5-27b --ctx 8192
    python -m kindi intel-support dory-q5_k_m.gguf --device-name Arc --json
"""
import json
import math
import os
import shlex
import subprocess
import sys

from .jsonio import load_json

SCHEMA = 1
PROBE = "intel-support"
RESERVE_MIB = 512
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _pasteable(argv):
    """Quote one command for the host shell (cmd.exe on Windows, POSIX elsewhere)."""
    argv = [str(a) for a in argv]
    return subprocess.list2cmdline(argv) if os.name == "nt" else shlex.join(argv)


def _intel_prefix():
    """The env prefix for a printed command, in the host shell's own syntax."""
    return 'set "KINDI_DEVICE=intel" && ' if os.name == "nt" else "KINDI_DEVICE=intel "


def _dory_command(path, loops):
    """The Dory reference command, with an absolute tool path so any cwd works."""
    return _pasteable([sys.executable, os.path.join(_REPO_ROOT, "tools", "dory_reference.py"),
                       "--model", os.path.abspath(path), "--device", "Arc",
                       "--loops", str(loops), "--n-new", "1"])


def _gib(n):
    return None if n is None else round(float(n) / (1 << 30), 3)


def _device(device_name=None, caps=None):
    """The selected Intel GPU, or a report-shaped None when the probe cannot run."""
    if caps is not None:
        report = caps
    else:
        from . import intel_caps
        try:
            report = intel_caps.run_probe(device_name=device_name)
        except Exception as exc:  # noqa: BLE001 - a probe failure is a report line
            return {"available": False, "name": None, "error": str(exc)}
    if not report or report.get("result") != "pass" or not report.get("device"):
        return {"available": False, "name": None,
                "error": (report or {}).get("error") or "no Intel GPU visible"}
    raw = report["device"]
    name = raw.get("name") or ""
    return {
        "available": True,
        "arc": "arc" in name.lower(),
        "index": report.get("device_index"),
        "name": raw.get("name"),
        "driver": raw.get("driver_version"),
        "opencl_c": raw.get("opencl_c_version"),
        "global_mem_mib": raw.get("global_mem_mib"),
        "max_alloc_mib": raw.get("max_alloc_mib"),
        "local_mem_kib": raw.get("local_mem_kib"),
        "max_work_group": raw.get("max_work_group_size"),
        "error": None,
    }


def _fit(device, resident_bytes):
    """(fits, headroom bytes) against the card's total memory, or (None, None)."""
    if not device.get("available") or not device.get("global_mem_mib"):
        return None, None
    budget = max(0, int(device["global_mem_mib"]) - RESERVE_MIB) * 1024 * 1024
    return int(resident_bytes) <= budget, int(budget - int(resident_bytes))


def _kv_sizes(n_attn, ctx, kv_heads, head_dim):
    """Host K/V bytes for the three supported cache layouts.

    The formula is the one ``intel_step._kv_bytes`` uses: f16 is two values of
    two bytes per position and KV head, q8_0 is one int8 plus one fp16 scale
    per 32 values, and k8v4 is q8_0 K with a symmetric 4-bit V.
    """
    values = int(n_attn) * int(ctx) * int(kv_heads) * int(head_dim)
    return {
        "f16": 2 * values * 2,
        "q8_0": 2 * values * (1 + 2 / 32),
        "k8v4": values * (1 + 2 / 32) + values * (0.5 + 2 / 32),
    }


def _int_bytes(value):
    if value is None:
        return None
    return int(math.ceil(float(value)))


def _bonsai(path, ctx, device):
    from .intel_gate import server_name

    man = load_json(os.path.join(path, "kindi_pack.json"))
    dims = man.get("dimensions") or {}
    layers = int(dims.get("layers") or 0)
    width = int(dims.get("width") or 0)
    interval = int(dims.get("full_attention_interval") or 0)
    n_attn = max(1, layers // interval) if interval else 0
    kv_heads = int(dims.get("kv_heads") or 0)
    head_dim = int(dims.get("head_dim") or 0)
    parts = {name: int(man.get(name) or 0)
             for name in ("bcodes_bytes", "dpm_bytes", "f32_bytes")}
    weights = sum(parts.values())
    if weights <= 0:
        raise ValueError("%s: kindi_pack.json does not carry the weight byte counts" % path)
    kv = _kv_sizes(n_attn, ctx, kv_heads, head_dim)
    max_ctx = int(man.get("context_length") or 0)
    measured = server_name(man)
    server = measured is not None
    max_alloc = device.get("max_alloc_mib")
    chunked = bool(max_alloc and parts["bcodes_bytes"] > int(max_alloc) * 1024 * 1024)
    # The host-attention server path no longer reserves the unused device K/V
    # vectors; the opt-in device path still does, at two f16 values per cell.
    device_kv = 0
    resident = weights + device_kv
    fits, headroom = _fit(device, resident)
    warnings = []
    if server and kv["f16"] > (1 << 30):
        warnings.append("f16 K/V at this context is %.2f GiB per request; q8_0 is %.2f GiB "
                        "but saved openings/turns do not store its scale rows yet"
                        % (kv["f16"] / (1 << 30), kv["q8_0"] / (1 << 30)))
    if max_ctx and ctx > max_ctx:
        warnings.append("requested context %d exceeds the pack's declared %d" % (ctx, max_ctx))
    return {
        "family": "bonsai",
        "id": man.get("model") or os.path.basename(os.path.normpath(path)),
        "path": os.path.abspath(path),
        "architecture": man.get("source_format") or "dense ternary",
        "geometry": {"layers": layers, "width": width, "attention_layers": n_attn,
                     "kv_heads": kv_heads, "head_dim": head_dim, "context_length": max_ctx},
        "weights": {"stored_bytes": weights, **parts},
        "kv": {key: _int_bytes(value) for key, value in kv.items()},
        "resident_bytes": resident,
        "device_kv_bytes": device_kv,
        "max_ctx": max_ctx,
        "fits": fits,
        "headroom_bytes": headroom,
        "path_kind": "server" if server else "probe",
        "reason": ("ArcEngine serves the measured %s pack" % measured if server else
                   "ArcEngine is gated to the measured Bonsai 2.5 27B and Bonsai 2 2B "
                   "packs; use intel-step for this pack"),
        "command": (_intel_prefix() + _pasteable(
                         [sys.executable, "-m", "kindi", "--pack", os.path.abspath(path),
                          "--ctx", str(ctx), "serve"])
                    if server else
                    _pasteable([sys.executable, "-m", "kindi", "intel-step", "--pack",
                                os.path.abspath(path), "--device-name", "Arc", "--steps", "1"])),
        "warnings": warnings,
        "chunked_codes": chunked,
    }


def _gguf(path):
    from .gguf import GGUF
    return GGUF(path)


def _tensor_values(info):
    ne = info[1]
    n = 1
    for dim in ne:
        n *= int(dim)
    return n


def _dory(path, g, ctx, loops, device):
    from . import dory
    from .qwen4exp_quant import nbytes as quant_nbytes

    if int(loops) > dory.MAX_LOOPS:
        raise ValueError("Dory loops must be 1..%d, got %d" % (dory.MAX_LOOPS, int(loops)))
    spec = dory.spec_from_gguf(g)
    if spec is None:
        raise ValueError("%s: Dory metadata does not satisfy the pinned contract: %s"
                         % (path, "; ".join(dory.problems(g)) or "unknown"))
    total = os.path.getsize(path) if os.path.isfile(path) else 0
    q5 = q6_down = q6_v = wide = 0
    q5_n = q6_down_n = q6_v_n = 0
    for info in g.tensors:
        name, _ne, ty, _off = info
        n = _tensor_values(info)
        role = name[:-7].rsplit(".", 1)[-1] if name.endswith(".weight") else name.rsplit(".", 1)[-1]
        if ty in (13, 14):
            size = quant_nbytes(ty, n)
            if ty == 13:
                q5 += size
                q5_n += 1
            elif role == "ffn_down":
                q6_down += size
                q6_down_n += 1
            elif role == "attn_v":
                q6_v += size
                q6_v_n += 1
        elif ty in (0, 1, 30):
            wide += quant_nbytes(ty, n)
    kv = dory.kv_envelope(spec, loops, "per_loop", ctx)
    resident = q5 + q6_down
    fits, headroom = _fit(device, resident)
    warnings = ["the fit line covers the %.2f GiB of device weights only; the host K/V is "
                "separate and is not counted against card memory" % (resident / (1 << 30))]
    if ctx > spec.context:
        warnings.append("requested context %d exceeds the file's declared %d; the KV envelope "
                        "and the run are not valid at this size" % (ctx, spec.context))
    if total and total < (1 << 30):
        warnings.append("the model file is only %.2f GiB; this looks truncated for a 4B file"
                        % (total / (1 << 30)))
    return {
        "family": "dory",
        "id": dory.NAME,
        "path": os.path.abspath(path),
        "architecture": g.kv.get("general.architecture"),
        "geometry": {"input": spec.n_input, "recurrent": spec.n_recurrent,
                     "output": spec.n_output, "loops": loops, "embd": spec.embd,
                     "heads": spec.heads, "kv_heads": spec.heads_kv, "key_len": spec.key_len,
                     "context_length": spec.context},
        "weights": {"stored_bytes": total, "device_q5k_bytes": q5,
                    "device_q6k_ffn_down_bytes": q6_down, "host_wide_bytes": wide,
                    "q6k_attn_v_host_bytes": q6_v},
        "tensors": {"q5k": q5_n, "q6k_ffn_down": q6_down_n, "q6k_attn_v": q6_v_n},
        "kv": {"per_loop_bytes": kv.total_bytes,
               "bytes_per_token": kv.total_bytes // max(1, int(ctx)),
               "per_layer_token_bytes": kv.bytes_per_token},
        "resident_bytes": resident,
        "max_ctx": spec.context,
        "fits": fits,
        "headroom_bytes": headroom,
        "path_kind": "reference",
        "reason": ("Dory has the Q5_K/Q6_K reference forward on the card; there is no "
                   "serving engine or KV-cached decode yet"),
        "command": _dory_command(path, loops),
        "warnings": warnings,
        "chunked_codes": False,
    }


def _qwen4_command(path, hot_gb):
    """The Qwen4 Arc reference command, absolute so any cwd works."""
    return _pasteable([sys.executable, os.path.join(_REPO_ROOT, "tools", "qwen4_arc_reference.py"),
                       "--model", os.path.abspath(path), "--device", "Arc",
                       "--hot-gb", "%.1f" % hot_gb, "--prompt", "The capital of France is",
                       "--n-new", "1"])


def _qwen4(path, g, ctx, device):
    from .qwen4exp_arc import KERNELS as ARC_EXPERT_KERNELS
    from .qwen4exp_meta import main_layer_count, shards
    from .qwen4exp_quant import NAMES as QUANT_NAMES
    from .qwen4exp_quant import nbytes as quant_nbytes

    expected = shards(path)
    files = [p for p in expected if os.path.isfile(p)]
    missing = [os.path.basename(p) for p in expected if not os.path.isfile(p)]
    base = _gguf(files[0]) if files else g
    kv = base.kv or {}
    arch = kv.get("general.architecture")
    if arch != "qwen4exp":
        raise ValueError("%s declares architecture %r, not qwen4exp" % (path, arch))
    total = sum(os.path.getsize(p) for p in files)
    expert_bytes = ple_bytes = dense_bytes = mtp_bytes = 0
    expert_types = {}
    expert_tensors = 0
    layers = main_layer_count(kv, arch)
    # The PLE table lives in a later shard (Unsloth's file: shard 2), so the byte
    # classes must be summed over every shard's index, not just the first one.
    # Blocks at or past the main-layer count are the MTP block, not the model.
    for p in files:
        shard = _gguf(p)
        for name, ne, ty, _off in shard.tensors:
            n = _tensor_values((name, ne, ty, _off))
            size = quant_nbytes(ty, n)
            layer = int(name.split(".")[1]) if name.startswith("blk.") else -1
            if layer >= layers:
                mtp_bytes += size
                continue
            if layer >= 0 and "_exps." in name:
                expert_bytes += size
                expert_types[ty] = expert_types.get(ty, 0) + 1
                expert_tensors += 1
            elif name == "per_layer_token_embd.weight":
                ple_bytes += size
            else:
                dense_bytes += size
    nextn = int(kv.get(arch + ".nextn_predict_layers", 0) or 0)
    max_ctx = int(kv.get(arch + ".context_length", 0) or 0)
    warnings = ["the fit line is the device hot-set ceiling only; the fp32 dense path, "
                "the shared expert, attention and the PLE table stay in host memory"]
    hot_setting = 10.0
    raw_hot = os.environ.get("KINDI_QWEN4_HOT_GB")
    if raw_hot:
        try:
            hot_setting = float(raw_hot)
            if hot_setting < 0:
                raise ValueError
        except ValueError:
            warnings.append("KINDI_QWEN4_HOT_GB=%r is not a non-negative number; using 10 GiB"
                            % raw_hot)
            hot_setting = 10.0
    budget = max(0, int(device.get("global_mem_mib") or 0) - RESERVE_MIB) * 1024 * 1024
    hot = min(int(hot_setting * (1 << 30)), expert_bytes)
    if budget:
        hot = min(hot, budget)
    if missing:
        warnings.append("%d of %d shards are missing (%s); the file is incomplete"
                        % (len(missing), len(expected), ", ".join(missing)))
    if nextn:
        warnings.append("this file has %d blocks with nextn_predict_layers=%d: blk.%d is "
                        "the MTP block and only the first %d blocks run as the model"
                        % (layers + nextn, nextn, layers, layers))
    if expert_bytes > hot:
        warnings.append("the routed experts are %.2f GiB; the %.2f GiB hot set "
                        "uploads a cold expert before use and evicts the least recently used one"
                        % (expert_bytes / (1 << 30), hot / (1 << 30)))
    if ple_bytes:
        warnings.append("the per-layer embedding table is %.2f GiB and is read row by row from "
                        "the GGUF on the host" % (ple_bytes / (1 << 30)))
    if total and budget and total > budget:
        warnings.append("the whole file is %.2f GiB and does not fit the card; no full-device "
                        "residency is claimed" % (total / (1 << 30)))
    unsupported = sorted(set(expert_types) - set(ARC_EXPERT_KERNELS))
    unsupported_names = [QUANT_NAMES.get(t, str(t)) for t in unsupported]
    if unsupported:
        warnings.append("routed expert blocks of type %s have no Arc kernel; the reference "
                        "command is not offered" % ", ".join(unsupported_names))
    usable = not unsupported and not missing
    path_kind = "reference" if usable else "none"
    command = _qwen4_command(path, hot_setting) if usable else ""
    if missing:
        reason = "the file is incomplete: missing shard(s) %s" % ", ".join(missing)
    elif unsupported:
        reason = ("no Arc expert kernel for this file's routed block types (%s)"
                  % ", ".join(unsupported_names))
    else:
        reason = ("the ArcExperts reference runs the routed Q4_K/IQ4_XS/Q5_K/Q6_K expert "
                  "matvecs on the card; dense layers, attention, the shared expert and "
                  "sampling stay on the host. It is not a serving engine.")
    return {
        "family": "qwen4",
        "id": kv.get("general.name") or "Qwen4-35B-A3B",
        "path": os.path.abspath(path),
        "architecture": arch,
        "geometry": {"layers": layers, "mtp_blocks": nextn, "embd": kv.get(arch + ".embedding_length"),
                     "experts": kv.get(arch + ".expert_count"),
                     "used_experts": kv.get(arch + ".expert_used_count"),
                     "context_length": max_ctx},
        "weights": {"stored_bytes": total, "expert_bytes": expert_bytes,
                    "ple_bytes": ple_bytes, "dense_bytes": dense_bytes,
                    "mtp_bytes": mtp_bytes, "device_hot_bytes": hot},
        "tensors": {"experts": expert_tensors},
        "expert_types": {str(k): v for k, v in sorted(expert_types.items())},
        "kv": {"note": "the reference keeps its state in host memory per sequence"},
        "resident_bytes": 0,
        "max_ctx": max_ctx,
        "fits": None,
        "headroom_bytes": None,
        "path_kind": path_kind,
        "reason": reason,
        "command": command,
        "warnings": warnings,
        "chunked_codes": False,
    }


def _inkling(path, g, ctx, device):
    from .inkling2 import Spec

    spec = Spec(g)
    weights = int(spec.vram_weight_bytes())
    stored = os.path.getsize(path) if os.path.isfile(path) else 0
    fits, headroom = _fit(device, weights)
    warnings = ["Inkling 2 Mini has no OpenCL kernels: inkling2_gpu.cu is CUDA/NVRTC. "
                "The CPU engine is the only runnable path on this host."]
    if weights > (1 << 34):
        warnings.append("the GPU-resident weights are %.1f GiB; even if a backend existed, "
                        "the 16 GiB A770 would need a host-resident expert lane"
                        % (weights / (1 << 30)))
    return {
        "family": "inkling",
        "id": "Inkling-2-Mini",
        "path": os.path.abspath(path),
        "architecture": g.kv.get("general.architecture"),
        "geometry": {"layers": spec.n_layer, "embd": spec.n_embd, "experts": spec.n_exp,
                     "used_experts": spec.n_used, "loops": spec.n_passes,
                     "sliding_window": spec.swa},
        "weights": {"stored_bytes": stored, "device_weights_bytes": weights,
                    "expert_bytes": sum(int(v) for v in spec.expert_bytes.values())},
        "kv": {"note": "the CUDA engine keeps its own state; no Arc KV path"},
        "resident_bytes": weights,
        "max_ctx": spec.swa,
        "fits": fits,
        "headroom_bytes": headroom,
        "path_kind": "none",
        "reason": "no Arc backend: the Inkling GPU kernels are CUDA/NVRTC only",
        "command": _pasteable([sys.executable, "-m", "kindi", "--ctx", str(ctx),
                               "inkling", os.path.abspath(path), "hello"]),
        "warnings": warnings,
        "chunked_codes": False,
    }


def inspect_path(path, ctx=4096, loops=2, device_name=None, caps=None):
    """Inspect one pack/GGUF and return the Arc-readiness report.

    ``caps`` is injectable for tests; the CLI leaves it None and probes the card.
    The file is only read as metadata (the GGUF header/index or the pack
    manifest), never as weights.
    """
    path = os.path.abspath(os.path.expanduser(str(path)))
    if not os.path.isdir(path) and not os.path.isfile(path):
        raise ValueError("%s does not exist" % path)
    ctx = int(ctx)
    if ctx < 1:
        raise ValueError("context must be positive, got %d" % ctx)
    loops = int(loops)
    if loops < 1:
        raise ValueError("loops must be positive, got %d" % loops)
    dev = _device(device_name, caps)
    if os.path.isdir(path):
        if not os.path.isfile(os.path.join(path, "kindi_pack.json")):
            raise ValueError("%s is not a Kindi pack (no kindi_pack.json)" % path)
        model = _bonsai(path, ctx, dev)
    else:
        g = _gguf(path)
        arch = (g.kv or {}).get("general.architecture")
        if arch == "dory":
            model = _dory(path, g, ctx, loops, dev)
        elif arch == "qwen4exp":
            model = _qwen4(path, g, ctx, dev)
        elif arch == "inkling2_loop":
            model = _inkling(path, g, ctx, dev)
        else:
            raise ValueError("%s declares architecture %r; expected a Bonsai pack or a "
                             "dory/qwen4exp/inkling2_loop GGUF" % (path, arch))
    result = "ok" if model.get("fits") is not False else "does-not-fit"
    if model.get("family") == "qwen4" and model.get("path_kind") == "none":
        result = "unsupported"
    if dev.get("available") and dev.get("arc") and "a770" not in str(dev.get("name")).lower():
        model.setdefault("warnings", []).insert(
            0, "the measured card is the Arc A770; this %s has no hardware run here" % dev.get("name"))
    if dev.get("available") and not dev.get("arc"):
        # The caps probe can select a non-Arc Intel GPU; report the bytes but do
        # not present its OpenCL presence as an Arc path (none is tested there).
        model["path_kind"] = "none"
        model["reason"] = ("selected Intel GPU %r is not an Arc; no Arc path is "
                           "claimed" % dev.get("name"))
        model["command"] = _pasteable([sys.executable, "-m", "kindi", "intel-caps", "--json"])
        model.setdefault("warnings", []).insert(0, "selected device is not an Arc")
        result = "not-arc"
    return {
        "probe": PROBE,
        "schema": SCHEMA,
        "read_only": True,
        "support_claim": False,
        "ctx": ctx,
        "loops": loops,
        "reserve_mib": RESERVE_MIB,
        "device": dev,
        "model": model,
        "result": result,
    }


def _human_bytes(n):
    if n is None:
        return "?"
    if n < (1 << 20):
        return "%.1f KiB" % (float(n) / (1 << 10))
    if n < (1 << 30):
        return "%.2f MiB" % (float(n) / (1 << 20))
    return "%.2f GiB" % (float(n) / (1 << 30))


def render(report):
    """The short human form: device, one model, its fit and its command."""
    lines = ["Intel Arc model readiness (metadata only; not a support claim)"]
    dev = report.get("device") or {}
    if dev.get("available"):
        lines.append("device: %s, %s MiB, max allocation %s MiB"
                     % (dev.get("name"), dev.get("global_mem_mib"), dev.get("max_alloc_mib")))
    else:
        lines.append("device: none (%s)" % (dev.get("error") or "probe failed"))
    model = report["model"]
    lines.append("%s [%s]: %s" % (model["id"], model["path_kind"], model["reason"]))
    if model["family"] == "bonsai":
        weights = model["weights"]
        lines.append("  weights: %.2f GiB (codes %.2f + scales %.2f + f32 %.2f), %s"
                     % (_gib(model["weights"]["stored_bytes"]),
                        weights["bcodes_bytes"] / (1 << 30), weights["dpm_bytes"] / (1 << 30),
                        weights["f32_bytes"] / (1 << 30),
                        "codes chunked" if model["chunked_codes"] else "codes fit one allocation"))
        lines.append("  host K/V at %d: f16 %.2f GiB, q8_0 %.2f GiB, k8v4 %.2f GiB"
                     % (report["ctx"], model["kv"]["f16"] / (1 << 30),
                        model["kv"]["q8_0"] / (1 << 30), model["kv"]["k8v4"] / (1 << 30)))
    elif model["family"] == "dory":
        lines.append("  device: Q5_K %.2f GiB + Q6_K ffn_down %.2f GiB (%d + %d tensors)"
                     % (model["weights"]["device_q5k_bytes"] / (1 << 30),
                        model["weights"]["device_q6k_ffn_down_bytes"] / (1 << 30),
                        model["tensors"]["q5k"], model["tensors"]["q6k_ffn_down"]))
        lines.append("  host: wide %.2f GiB, Q6_K attention-V %.2f GiB (host by default)"
                     % (model["weights"]["host_wide_bytes"] / (1 << 30),
                        model["weights"]["q6k_attn_v_host_bytes"] / (1 << 30)))
        lines.append("  KV envelope at %d loops: %s average bytes/token across all attention "
                     "layers (%s per layer), %s total"
                     % (report["loops"], _human_bytes(model["kv"]["bytes_per_token"]),
                        _human_bytes(model["kv"]["per_layer_token_bytes"]),
                        _human_bytes(model["kv"]["per_loop_bytes"])))
    elif model["family"] == "qwen4":
        weights = model["weights"]
        lines.append("  file: %.2f GiB, %d main layers%s"
                     % (weights["stored_bytes"] / (1 << 30), model["geometry"]["layers"],
                        " + %d MTP block" % model["geometry"]["mtp_blocks"]
                        if model["geometry"]["mtp_blocks"] else ""))
        lines.append("  device expert hot set: up to %.2f GiB of %.2f GiB routed experts"
                     % (weights["device_hot_bytes"] / (1 << 30),
                        weights["expert_bytes"] / (1 << 30)))
        lines.append("  host: PLE %.2f GiB + dense %.2f GiB + MTP %.2f GiB"
                     % (weights["ple_bytes"] / (1 << 30), weights["dense_bytes"] / (1 << 30),
                        weights["mtp_bytes"] / (1 << 30)))
    else:
        lines.append("  weights: %.2f GiB device-resident, all CPU-only on this host"
                     % (model["weights"]["device_weights_bytes"] / (1 << 30)))
    if model.get("fits") is None:
        if model.get("family") == "qwen4":
            lines.append("  fit: no whole-model fit; the card holds the expert hot set only")
        else:
            lines.append("  fit: unknown without a device")
    else:
        lines.append("  fit: %s, headroom %s" % ("yes" if model["fits"] else "no",
                                                _human_bytes(model.get("headroom_bytes"))))
    for warning in model.get("warnings") or []:
        lines.append("  warning: %s" % warning)
    if model.get("command"):
        lines.append("  command: %s" % model["command"])
    return "\n".join(lines)


def dumps(report):
    return json.dumps(report, indent=2, sort_keys=True)
