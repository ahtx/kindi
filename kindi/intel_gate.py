# SPDX-License-Identifier: AGPL-3.0-only
"""The one Arc server gate, shared by the engine and the dry-run reports.

The server/cache path has been measured on the Bonsai 2.5 27B in both the
4-trit layout and the base-source 5-trit layout, and on the Bonsai 2 2B in the
4-trit layout.  A same-shaped Bonsai 2 27B pack is not the same artifact, and
neither is a pack with a different source quantization or a 5-trit conversion
from the `-mtp` source: no such pack was run as a server here, so accepting it
by geometry alone would turn an untested shape into a support claim.  Keeping
the model tag, dimensions, source format, layout and source SHA in one place
stops the engine, ``kindi plan --device intel`` and ``kindi intel-support`` from
disagreeing about which pack gets a server command.
"""

SERVER_MODEL = "Bonsai 2.5 27B"
SERVER_2B_MODEL = "Bonsai 2 2B"
SERVER_WIDTH = 5120
SERVER_LAYERS = 64
SERVER_2B_WIDTH = 2048
SERVER_2B_LAYERS = 24
# The measured source GGUFs: the base 2.5 27B and its -mtp variant.  Model tag
# and layout alone are not the artifact; these SHAs are.
SERVER_27B_SOURCE_SHA256 = "929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe"
SERVER_27B_MTP_SOURCE_SHA256 = "e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431"
# The measured source GGUF (Ternary-Bonsai-2-2B-PTQ1_0.gguf).  Model tag and
# layout alone are not the artifact; this SHA is.
SERVER_2B_SOURCE_SHA256 = "36061ad406df8a4903a6db005be350c50fabfaf717f9ef0acf4b76adcd9929fa"
# Catalog ids that resolve to a measured base pack (the -mtp file carries the
# same 64-layer model plus a draft head the Arc server does not use).
SERVER_PACK_IDS = frozenset(("bonsai-2.5-27b", "bonsai-2.5-27b-mtp", "bonsai25-27b",
                             "bonsai-2b"))

# ``require``/``forbid`` match the normalized model tag, ``source_format`` is
# the source quantization the measured artifact was converted from (None means
# the gate does not read it).
_LAYOUTS_27 = {None: None, 0: None, 4: None, 5: SERVER_27B_SOURCE_SHA256}
_LAYOUTS_2B = {None: None, 0: None, 4: None}
_ARTIFACTS = (
    {"name": SERVER_MODEL, "width": SERVER_WIDTH, "layers": SERVER_LAYERS,
     "require": ("2.5", "27b"), "forbid": (), "source_format": "ptq1_0",
     "model": "ternary-bonsai-2.5-27b",
     "source_sha256": (SERVER_27B_SOURCE_SHA256, SERVER_27B_MTP_SOURCE_SHA256),
     "layouts": _LAYOUTS_27},
    {"name": SERVER_2B_MODEL, "width": SERVER_2B_WIDTH, "layers": SERVER_2B_LAYERS,
     "require": ("2b",), "forbid": ("2.5", "27b"), "source_format": "ptq1_0",
     "model": "ternary-bonsai-2-2b", "source_sha256": SERVER_2B_SOURCE_SHA256,
     "layouts": _LAYOUTS_2B},
)


def _dims(man):
    dims = (man or {}).get("dimensions") or {}
    try:
        return int(dims.get("width") or 0), int(dims.get("layers") or 0)
    except (TypeError, ValueError):
        return 0, 0


def pack_identity(man):
    """The manifest facts that make two Arc caches interchangeable.

    This is the cache-key counterpart of the gate: the same model, dimensions,
    trit layout, source format and source SHA mean the same decoded weights.
    A future field that changes the weights belongs here as well as in the
    admission rules. The tuple is positional on purpose; labels would only add
    noise to a hash input.
    """
    if not isinstance(man, dict):
        man = {}
    width, layers = _dims(man)
    fields = (man.get("model"), width, layers, man.get("trit_pack"),
              man.get("source_format"), man.get("source_sha256"))
    return tuple("" if value is None else str(value) for value in fields)


def server_name(man):
    """The measured Arc server artifact this manifest names, or None."""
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
        layouts = artifact.get("layouts", _LAYOUTS_2B)
        if want is not None and trit_pack not in layouts:
            continue
        required_source = layouts.get(trit_pack)
        if required_source and str((man or {}).get("source_sha256") or "").strip().lower() != required_source:
            # A layout measured from one source is not the other source's artifact.
            continue
        return artifact["name"]
    return None


def server_supported(man):
    """True when this manifest is one of the hardware-checked Arc server packs."""
    return server_name(man) is not None


def server_refusal(man):
    """The one sentence a refused pack gets, naming what was actually tested."""
    width, layers = _dims(man)
    model = (man or {}).get("model") or "?"
    def one(artifact):
        source = (" from %s" % artifact["source_format"].upper()
                  if artifact.get("source_format") else "")
        layouts = artifact.get("layouts", _LAYOUTS_2B)
        five_source = layouts.get(5)
        layouts = ("4-trit or base-source 5-trit"
                   if five_source else "4-trit")
        required = (" (5-trit requires the measured base-source SHA-256 %s)" % five_source
                    if five_source else "")
        return "%s (width %d, %d layers%s; %s layout%s)" % (
            artifact["name"], artifact["width"], artifact["layers"], source, layouts, required)
    return ("kindi: the Arc server path is wired and measured for %s, not %r "
            "(width %s, %s layers); use `kindi intel-step`/`intel-run` for other packs"
            % (" and ".join(one(a) for a in _ARTIFACTS), model, width or "?",
               layers or "?"))
