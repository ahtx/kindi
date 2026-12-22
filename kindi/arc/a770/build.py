# SPDX-License-Identifier: AGPL-3.0-only
"""Convert a supported Bonsai GGUF (2 2B or 2.5 27B) into a pack for the Arc A770 OpenCL engine.

`kindi arc pack MODEL.gguf [DIR]` uses this path when KINDI_ARC_A770 is set or
an Intel Arc A770 is visible through OpenCL.  The pack layout is the same
4-trit pack that `kindi convert` writes; the manifest's backend selects the
A770 engine for `kindi serve`, `kindi verify` and the rest of the tooling.
"""
import json
import os
import re

from . import gate


def opencl_device_names():
    """(names, error): every Intel OpenCL GPU the installed driver lists."""
    try:
        from .cl import DEFAULT_LOADER, _bind, _enumerate, _open, device_names
    except Exception as exc:  # noqa: BLE001 - detection is best effort
        return [], str(exc)
    lib, err = _open(DEFAULT_LOADER, None)
    if err:
        return [], err
    try:
        _bind(lib)
        report = {"platforms": [], "returncodes": {}}
        devices, err = _enumerate(lib, report)
        if err:
            return [], err
        return [name for _index, name in device_names(lib, devices or [])], None
    except Exception as exc:  # noqa: BLE001
        return [], str(exc)


def requested(env=None):
    """True when the caller asks for the A770 path or an A770 is visible."""
    env = os.environ if env is None else env
    explicit = env.get("KINDI_ARC_A770")
    if explicit is not None:
        return str(explicit).strip().lower() not in ("", "0", "false", "no", "off")
    names, _err = opencl_device_names()
    return any(re.search(r"\bA770\b", name or "", re.I) for name in names)


def pack(argv, log=print):
    """`kindi arc pack MODEL.gguf [DIR]` on the A770 path."""
    if not argv or argv[0].startswith("-"):
        print("usage: kindi arc pack MODEL.gguf [PACK_DIR]  (default PACK_DIR: MODEL.gguf.arc)")
        return 2
    path = os.path.abspath(argv[0])
    out = os.path.abspath(argv[1]) if len(argv) > 1 else path + ".arc"
    if not os.path.isfile(path):
        raise SystemExit("kindi arc pack: no GGUF file at %s" % path)
    from ... import convert
    sha = convert.sha256(path)
    if not gate.source_supported(sha):
        raise SystemExit(
            "kindi arc pack: the Intel Arc A770 path is measured for %s; %s "
            "(sha256 %s...) is not one of them" % (gate.supported_names(), os.path.basename(path), sha[:12]))
    os.makedirs(out, exist_ok=True)
    log("kindi arc pack: converting %s for the Intel Arc A770 OpenCL engine ..." % os.path.basename(path))
    man = convert.convert(path, out, log=log)
    man["backend"] = "kindi_arc_a770"
    man["arc_runtime"] = "alchemist-opencl"
    with open(os.path.join(out, "kindi_pack.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=2)
    log("pack %s: %s on the Intel Arc A770 engine (OpenCL, Alchemist); "
        "kindi verify --pack %s; kindi serve --pack %s" % (out, man.get("model"), out, out))
    return 0
