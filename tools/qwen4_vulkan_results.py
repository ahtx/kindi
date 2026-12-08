#!/usr/bin/env python3
"""Regenerate the Qwen4 Vulkan evidence summary from its raw logs.

The evidence page keeps the llama-bench tables, the server JSONL and the CLI transcript as the
primary record.  This tool parses those files so ``results.json`` is a derived view instead of
a hand-maintained copy.

    python tools/qwen4_vulkan_results.py --check
    python tools/qwen4_vulkan_results.py --write

The parser deliberately understands only the table shape llama-bench emits and the fields the
server request writes.  It is not a general GGUF or benchmark reader.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EVIDENCE = ROOT / "docs" / "benchmarks" / "2026-12-08-i7-8086k-arc-a770-qwen4-vulkan"
RESULTS = EVIDENCE / "results.json"

# A llama-bench row: ... | test | value ± sd |.  The test name is the last pipe field pair.
ROW = re.compile(r"^\|.*?\|\s*(?P<test>[a-z0-9]+)\s*\|\s*(?P<value>[0-9.]+)\s*±\s*(?P<sd>[0-9.]+)\s*\|\s*$")
SECTION = re.compile(r"^=== ncmoe (?P<ncmoe>[0-9]+)")
CLI_RATE = re.compile(r"\[ Prompt: (?P<prompt>[0-9.]+) t/s \| Generation: (?P<generation>[0-9.]+) t/s \]")
CLI_CONTENT = re.compile(r"^The capital of France is \*\*Paris\*\*\.$", re.MULTILINE)


def _rows(text: str) -> dict[str, tuple[float, float]]:
    rows: dict[str, tuple[float, float]] = {}
    for line in text.splitlines():
        match = ROW.match(line)
        if match:
            rows[match.group("test")] = (float(match.group("value")), float(match.group("sd")))
    return rows


def _sections(text: str) -> dict[tuple[int, str], list[tuple[float, float]]]:
    """Rows keyed by (ncmoe, test); the log names each ladder rung before its table."""
    rows: dict[tuple[int, str], list[tuple[float, float]]] = {}
    ncmoe = 12
    for line in text.splitlines():
        header = SECTION.match(line)
        if header:
            ncmoe = int(header.group("ncmoe"))
            continue
        match = ROW.match(line)
        if match:
            rows.setdefault((ncmoe, match.group("test")), []).append(
                (float(match.group("value")), float(match.group("sd")))
            )
    return rows


def _read(directory: Path, name: str) -> str:
    return (directory / name).read_text(encoding="utf-8", errors="replace")


def _server_rows(directory: Path, name: str = "server.jsonl") -> list[dict]:
    rows = []
    for line in _read(directory, name).splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _row_summary(row: dict) -> dict:
    return {
        "request": row["request"],
        "http": row["http"],
        "cached_tokens": row["cached_tokens"],
        "prompt_tokens": row["prompt_tokens"],
        "completion_tokens": row["completion_tokens"],
        "prompt_ms": row["prompt_ms"],
        "predicted_ms": row["predicted_ms"],
        "predicted_tok_s": row["predicted_tok_s"],
        "wall_s": row["wall_s"],
    }


def summarize(directory: Path = EVIDENCE) -> dict:
    """Parse the tracked logs into the JSON object the claim points at."""
    stable = _rows(_read(directory, "bench-stable.txt"))
    stable2 = _rows(_read(directory, "bench-stable-2.txt"))
    two_k = _rows(_read(directory, "bench-2k-2.txt"))
    ladder = _sections(_read(directory, "bench-tg.txt"))
    server = _server_rows(directory)
    later = _server_rows(directory, "server-session3.jsonl")
    for name, rows in (("server.jsonl", server), ("server-session3.jsonl", later)):
        if len(rows) != 3:
            raise ValueError("%s must hold the cold request and two warm requests" % name)
        if rows[0].get("request") != 1 or [row.get("request") for row in rows[1:]] != [2, 3]:
            raise ValueError("%s requests are not in cold, warm, warm order" % name)
    cli_text = _read(directory, "cli.txt")
    cli = CLI_RATE.search(cli_text)
    if not cli or not CLI_CONTENT.search(cli_text):
        raise ValueError("cli.txt does not hold the expected Paris transcript")
    return {
        "bench": {
            "tg64_tok_s": stable["tg64"][0],
            "tg64_sd_tok_s": stable["tg64"][1],
            "tg64_repetitions": 3,
            "tg16_tok_s": ladder[(12, "tg16")][0][0],
            "tg16_sd_tok_s": ladder[(12, "tg16")][0][1],
            "tg16_repetitions": 3,
            "pp512_tok_s": stable["pp512"][0],
            "pp512_sd_tok_s": stable["pp512"][1],
            "pp512_repetitions": 3,
            "pp2048_tok_s": ladder[(12, "pp2048")][0][0],
            "pp2048_repetitions": 1,
            "tg16_after_pp2048_tok_s": ladder[(12, "tg16")][-1][0],
            "ncmoe11_tg16_tok_s": ladder[(11, "tg16")][0][0],
            "session2": {
                "tg64_tok_s": stable2["tg64"][0],
                "tg64_sd_tok_s": stable2["tg64"][1],
                "pp512_tok_s": stable2["pp512"][0],
                "pp512_sd_tok_s": stable2["pp512"][1],
                "pp2048_tok_s": two_k["pp2048"][0],
                "tg16_after_pp2048_tok_s": two_k["tg16"][0],
            },
        },
        "server": {
            "cold": _row_summary(server[0]),
            "warm": [_row_summary(row) for row in server[1:]],
            "content": server[-1]["content"],
        },
        "server_later": {
            "cold": _row_summary(later[0]),
            "warm": [_row_summary(row) for row in later[1:]],
            "content": later[-1]["content"],
        },
        "cli": {
            "prompt_tok_s": float(cli.group("prompt")),
            "generation_tok_s": float(cli.group("generation")),
            "content": "The capital of France is **Paris**.",
        },
        "request": json.loads(_read(directory, "request.json")),
    }


def render(directory: Path = EVIDENCE) -> str:
    return json.dumps(summarize(directory), indent=2, sort_keys=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="fail when results.json is stale")
    group.add_argument("--write", action="store_true", help="rewrite results.json from the logs")
    parser.add_argument("--directory", type=Path, default=EVIDENCE)
    args = parser.parse_args(argv)
    expected = render(args.directory)
    if args.write:
        (args.directory / "results.json").write_text(expected, encoding="utf-8", newline="\n")
        print("wrote %s" % (args.directory / "results.json"))
        return 0
    actual = (args.directory / "results.json").read_text(encoding="utf-8")
    if actual != expected:
        print("%s is stale; run --write" % (args.directory / "results.json"), file=sys.stderr)
        return 1
    print("OK %s" % (args.directory / "results.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
