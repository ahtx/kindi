# SPDX-License-Identifier: AGPL-3.0-only
"""The A770 OpenCL server gate.

The server path is measured on the Bonsai 2 2B and Bonsai 2.5 27B PTQ1_0
4-trit packs.  A pack with another source file, quantization or trit layout
can have the same shape and fail differently on the card, so the engine
accepts only the artifacts that were run.  Keep the model tag, dimensions,
source format, layout and source SHA-256 here so the engine and `kindi arc
pack` agree on what is supported.
"""

SERVER_2B_MODEL = "Bonsai 2 2B"
SERVER_2B_WIDTH = 2048
SERVER_2B_LAYERS = 24
# Ternary-Bonsai-2-2B-PTQ1_0.gguf
SERVER_2B_SOURCE_SHA256 = "36061ad406df8a4903a6db005be350c50fabfaf717f9ef0acf4b76adcd9929fa"
SERVER_27B_MODEL = "Bonsai 2.5 27B"
SERVER_27B_WIDTH = 5120
SERVER_27B_LAYERS = 64
# Ternary-Bonsai-2.5-27B-PTQ1_0.gguf
SERVER_27B_SOURCE_SHA256 = "929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe"
SERVER_PACK_IDS = frozenset(("bonsai-2b", "bonsai-2.5-27b", "bonsai25-27b"))

# ``require``/``forbid`` match the normalized model tag, ``source_format`` is
# the source quantization the measured artifact was converted from (None means
# the gate does not read it).  Upstream `kindi convert` omits source_format and
# trit_pack from the manifest; both are the measured 4-trit PTQ1_0 defaults.
_LAYOUTS_4TRIT = {None: None, 0: None, 4: None}
_ARTIFACTS = (
    {"name": SERVER_2B_MODEL, "width": SERVER_2B_WIDTH, "layers": SERVER_2B_LAYERS,
     "require": ("2b",), "forbid": ("2.5", "27b"), "source_format": "ptq1_0",
     "model": "ternary-bonsai-2-2b", "source_sha256": SERVER_2B_SOURCE_SHA256,
     "layouts": _LAYOUTS_4TRIT},
    {"name": SERVER_27B_MODEL, "width": SERVER_27B_WIDTH, "layers": SERVER_27B_LAYERS,
     "require": ("2.5", "27b"), "forbid": (), "source_format": "ptq1_0",
     "model": "ternary-bonsai-2.5-27b", "source_sha256": SERVER_27B_SOURCE_SHA256,
     "layouts": _LAYOUTS_4TRIT},
)


def _dims(man):
    dims = (man or {}).get("dimensions") or {}
    try:
        return int(dims.get("width") or 0), int(dims.get("layers") or 0)
    except (TypeError, ValueError):
        return 0, 0


def pack_identity(man):
    """The manifest facts that make two A770 caches interchangeable."""
    if not isinstance(man, dict):
        man = {}
    width, layers = _dims(man)
    fields = (man.get("model"), width, layers, man.get("trit_pack"),
              man.get("source_format"), man.get("source_sha256"))
    return tuple("" if value is None else str(value) for value in fields)


def source_supported(sha):
    """True when this GGUF sha256 is one of the measured A770 source files."""
    sha = str(sha or "").strip().lower()
    for artifact in _ARTIFACTS:
        want = artifact.get("source_sha256")
        allowed = (want,) if isinstance(want, str) else tuple(want or ())
        if sha in allowed:
            return True
    return False


def supported_names():
    return ", ".join("%s (%s)" % (a["name"], a["model"]) for a in _ARTIFACTS)


def server_name(man):
    """The measured A770 server artifact this manifest names, or None."""
    model = str((man or {}).get("model") or "").lower().replace("_", "-")
    dims = _dims(man)
    source_format = str((man or {}).get("source_format") or "").strip().lower()
    for artifact in _ARTIFACTS:
        if dims != (artifact["width"], artifact["layers"]):
            continue
        if not all(tag in model for tag in artifact["require"]):
            continue
        if any(tag in model for tag in artifact["forbid"]):
            continue
        if artifact.get("model") and model != artifact["model"]:
            continue
        want_sha = artifact.get("source_sha256")
        if want_sha:
            allowed = (want_sha,) if isinstance(want_sha, str) else want_sha
            if str((man or {}).get("source_sha256") or "").strip().lower() not in allowed:
                continue
        want = artifact["source_format"]
        if want is not None and source_format not in ("", want):
            continue
        trit_pack = (man or {}).get("trit_pack")
        layouts = artifact.get("layouts", _LAYOUTS_4TRIT)
        if want is not None and trit_pack not in layouts:
            continue
        return artifact["name"]
    return None


def server_supported(man):
    """True when this manifest is one of the measured A770 server packs."""
    return server_name(man) is not None


def server_refusal(man):
    """The one sentence a refused pack gets, naming what was tested."""
    width, layers = _dims(man)
    model = (man or {}).get("model") or "?"
    return ("kindi: the Intel Arc A770 server path is measured for %s, not %r "
            "(width %s, %s layers); pack a supported GGUF with `kindi arc pack`"
            % (supported_names(), model, width or "?", layers or "?"))
