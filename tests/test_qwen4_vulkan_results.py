"""The Qwen4 Vulkan results file is derived from the tracked raw logs."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import qwen4_vulkan_results as results  # noqa: E402

EVIDENCE = ROOT / "docs" / "benchmarks" / "2026-12-08-i7-8086k-arc-a770-qwen4-vulkan"


def test_results_json_matches_the_raw_evidence():
    delivered = json.loads((EVIDENCE / "results.json").read_text(encoding="utf-8"))
    assert results.summarize(EVIDENCE) == delivered


def test_render_is_the_tracked_results_file():
    assert results.render(EVIDENCE) == (EVIDENCE / "results.json").read_text(encoding="utf-8")


def test_key_numbers_are_derived_from_their_own_rows():
    data = results.summarize(EVIDENCE)
    assert data["bench"]["tg64_tok_s"] == 25.43
    assert data["bench"]["tg16_tok_s"] == 15.22
    assert data["bench"]["pp512_tok_s"] == 65.79
    assert data["bench"]["pp2048_tok_s"] == 70.30
    assert data["bench"]["session2"]["tg64_tok_s"] == 26.18
    assert data["bench"]["session2"]["pp512_tok_s"] == 186.03
    assert data["bench"]["session2"]["pp2048_tok_s"] == 199.80
    assert [row["predicted_tok_s"] for row in data["server"]["warm"]] == [25.9479, 26.2047]
    assert [row["predicted_tok_s"] for row in data["server_later"]["warm"]] == [21.8891, 20.3625]
    assert data["request"]["max_tokens"] == 48
