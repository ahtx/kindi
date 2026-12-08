# SPDX-License-Identifier: AGPL-3.0-only
"""Property harness for the Arc server gate (REQ-0020 M3/M4).

The gate is a predicate over a pack manifest. The independent model below hard-codes
the measured fixture values and says which artifact was measured; the generated
combinations cover every field the gate reads: model tag, width/layers, source format,
source SHA and trit layout. Importing the gate's constants would let a wrong measured
value move the oracle with the implementation, so the fixture values are literals here.
"""
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from kindi import intel_gate

MODEL_27 = "Ternary-Bonsai-2.5-27B"
MODEL_2B = "Ternary-Bonsai-2-2B"
SHA_27 = "929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe"
SHA_27_MTP = "e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431"
SHA_2B = "36061ad406df8a4903a6db005be350c50fabfaf717f9ef0acf4b76adcd9929fa"
OTHER_SHA = "f" * 64

MODEL = st.sampled_from([
    MODEL_27, MODEL_27.lower(), MODEL_27.upper(),
    MODEL_2B, "Bonsai 2 27B", "Other",
])
DIMENSIONS = st.sampled_from([
    {"width": 5120, "layers": 64},
    {"width": 2048, "layers": 24},
    {"width": 5120, "layers": 24},
])
SOURCE_FORMAT = st.sampled_from(["PTQ1_0", "ptq1_0", "PQ2_0", "Q2_0", ""])
SOURCE_SHA = st.sampled_from([
    SHA_27, SHA_27.upper(), " " + SHA_27 + " ",
    SHA_27_MTP, SHA_2B, OTHER_SHA,
])
TRIT_PACK = st.sampled_from([None, 0, 4, 5, 6])

MANIFESTS = st.fixed_dictionaries({
    "model": MODEL,
    "dimensions": DIMENSIONS,
    "source_format": SOURCE_FORMAT,
    "source_sha256": SOURCE_SHA,
    "trit_pack": TRIT_PACK,
})


def _measured_artifact(man):
    """The report the measurements require, stated independently of intel_gate."""
    model = man["model"].lower().replace("_", "-")
    dims = (man["dimensions"]["width"], man["dimensions"]["layers"])
    source_format = man["source_format"].strip().lower()
    source_sha = man["source_sha256"].strip().lower()
    if model == MODEL_27.lower() and dims == (5120, 64):
        source_ok = source_sha in (SHA_27, SHA_27_MTP) and source_format in ("", "ptq1_0")
        layout_ok = man["trit_pack"] in (None, 0, 4, 5)
        five_trit_ok = man["trit_pack"] != 5 or source_sha == SHA_27
        return "Bonsai 2.5 27B" if source_ok and layout_ok and five_trit_ok else None
    if model == MODEL_2B.lower() and dims == (2048, 24):
        source_ok = source_sha == SHA_2B and source_format in ("", "ptq1_0")
        layout_ok = man["trit_pack"] in (None, 0, 4)
        return "Bonsai 2 2B" if source_ok and layout_ok else None
    return None


@settings(max_examples=100, deadline=None, derandomize=True, database=None)
@given(man=MANIFESTS)
def test_the_gate_is_exactly_the_measured_artifact_predicate(man):
    expected = _measured_artifact(man)
    assert intel_gate.server_name(man) == expected
    assert intel_gate.server_supported(man) == (expected is not None)


@pytest.mark.parametrize("dimensions", [
    None, {}, {"width": "5120"}, {"width": "not-a-number", "layers": 64},
    {"width": 5120, "layers": None},
])
def test_malformed_dimensions_never_enter_the_server_path(dimensions):
    assert intel_gate.server_name({
        "model": MODEL_27,
        "dimensions": dimensions,
        "source_format": "PTQ1_0",
        "source_sha256": SHA_27,
        "trit_pack": 4,
    }) is None
