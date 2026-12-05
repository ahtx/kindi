# SPDX-License-Identifier: AGPL-3.0-only
"""The one Arc server gate, shared by the engine and the dry-run reports.

The server/cache path has been measured on the Bonsai 2.5 27B pack only.  A
same-shaped Bonsai 2 27B pack is not the same artifact: no such pack was run on
the card here, so accepting it by geometry alone would turn an untested shape
into a support claim.  Keeping the model tag and the dimensions in one place
stops the engine, ``kindi plan --device intel`` and ``kindi intel-support`` from
disagreeing about which pack gets a server command.
"""

SERVER_MODEL = "Bonsai 2.5 27B"
SERVER_WIDTH = 5120
SERVER_LAYERS = 64
# Catalog ids that resolve to the measured base pack (the -mtp file carries the
# same 64-layer model plus a draft head the Arc server does not use).
SERVER_PACK_IDS = frozenset(("bonsai-2.5-27b", "bonsai-2.5-27b-mtp", "bonsai25-27b"))


def _dims(man):
    dims = (man or {}).get("dimensions") or {}
    try:
        return int(dims.get("width") or 0), int(dims.get("layers") or 0)
    except (TypeError, ValueError):
        return 0, 0


def server_supported(man):
    """True when this manifest is the hardware-checked Bonsai 2.5 27B pack."""
    model = str((man or {}).get("model") or "").lower().replace("_", "-")
    tagged = "2.5" in model and "27b" in model
    return tagged and _dims(man) == (SERVER_WIDTH, SERVER_LAYERS)


def server_refusal(man):
    """The one sentence a refused pack gets, naming what was actually tested."""
    width, layers = _dims(man)
    model = (man or {}).get("model") or "?"
    return ("kindi: the Arc server path is wired and measured for %s (width %d, %d layers), "
            "not %r (width %s, %s layers); use `kindi intel-step`/`intel-run` for other packs"
            % (SERVER_MODEL, SERVER_WIDTH, SERVER_LAYERS, model, width or "?",
               layers or "?"))
