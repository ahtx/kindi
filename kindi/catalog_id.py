"""Which known model a pack was made from, by the sha256 of its source file (kindi/families.json).

A GGUF can be saved under any file name, and some files name their model only "Hf" inside, so the name says nothing
reliable about the model. The source file's sha256, which kindi convert records in every pack, identifies a release
file exactly. kindi verify chooses its llama.cpp reference this way, and kindi convert writes the match into the pack
as "catalog_id". Packs made before 1.1.5 have no catalog_id; their source_sha256 is looked up instead."""
import json
import os

FAMILIES_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "families.json")
_CACHE = {}


def variants():
    """Every release-file variant of kindi/families.json, each with its family id added as "family"."""
    if "v" not in _CACHE:
        try:
            fams = json.load(open(FAMILIES_JSON, encoding="utf-8"))
        except (OSError, ValueError):
            fams = {}
        _CACHE["v"] = [dict(v, family=f) for f, vs in fams.items() for v in vs]
    return _CACHE["v"]


def by_sha(sha):
    """The families.json variant whose release file has this sha256, or None."""
    if not sha:
        return None
    return next((v for v in variants() if v.get("sha256") == sha), None)


def catalog_id(sha):
    """The model id of the release file with this sha256 (e.g. "bonsai-27b"), or None for a file Kindi does not know."""
    v = by_sha(sha)
    return v.get("model_id") if v else None


def variant_for(man):
    """The variant a pack manifest was made from: by its source sha256 first, then by its catalog_id. None when the
    pack's source file is not a release file Kindi knows."""
    v = by_sha(man.get("source_sha256"))
    if v is None and man.get("catalog_id"):
        v = next((x for x in variants() if x.get("model_id") == man["catalog_id"]
                  and (not man.get("source_sha256") or x.get("sha256") == man["source_sha256"])), None)
    return v
