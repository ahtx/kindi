#!/usr/bin/env bash
# 2026-12-22 Arc A770: kindi arc pack/verify/serve vs same-card llama.cpp Vulkan
# (Bonsai 2 2B and Bonsai 2.5 27B).
# Usage: LLAMA_BENCH=/path/to/llama-bench bash run.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
OUT=${OUT:-$HERE}
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
cd "$ROOT"

GGUF_2B=${GGUF_2B:-$HOME/.kindi/models/Ternary-Bonsai-2-2B-PTQ1_0.gguf}
GGUF_27B=${GGUF_27B:-$HOME/.kindi/models/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf}
PROMPT=$WORK/prompt.txt
KINDI_BIN=${KINDI_BIN:-python}
mkdir -p "$OUT"
python - "$PROMPT" <<'PY'
import pathlib, sys
para = ("The machine reads one token at a time. It keeps the state of every layer in memory. "
        "A steady stream of small steps moves the answer forward. We measure the time for each step "
        "and the time before the first token appears. The numbers are written to a report so another "
        "run can compare them. ")
pathlib.Path(sys.argv[1]).write_text(para * 200, encoding="utf-8")
PY

for model in 2b 27b; do
    if [ "$model" = 2b ]; then gguf=$GGUF_2B; label=2B; port=8123
    else gguf=$GGUF_27B; label=27B; port=8133; fi
    [ -f "$gguf" ] || { echo "missing GGUF: $gguf" >&2; exit 2; }
    pack=$WORK/pack-$model
    "$KINDI_BIN" -m kindi arc pack "$gguf" "$pack" > "$OUT/pack-$model.log" 2>&1
    KINDI_PACK="$pack" "$KINDI_BIN" -m kindi verify > "$OUT/verify-$model.log" 2>&1

    cell_port=$port
    for cell in "512|4096" "2048|8192"; do
        IFS='|' read -r tokens ctx <<< "$cell"
        state=$WORK/state-$model-$tokens
        KINDI_PACK="$pack" KINDI_STATE_DIR="$state" KINDI_CTX="$ctx" \
            "$KINDI_BIN" -m kindi serve --host 127.0.0.1 --port "$cell_port" > "$OUT/server-$model-$tokens.log" 2>&1 &
        pid=$!
        for _ in $(seq 1 120); do
            curl -fsS -m 2 "http://127.0.0.1:$cell_port/v1/models" >/dev/null 2>&1 && break
            sleep 1
        done
        "$KINDI_BIN" "$OUT/server_bench.py" --port "$cell_port" --prompt-file "$PROMPT" \
            --out "$OUT/server-$model-$tokens.json" --target-tokens "$tokens" --runs 3 --max-tokens 32
        kill "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
        cell_port=$((cell_port + 1))
    done

    if [ -n "${LLAMA_BENCH:-}" ]; then
        if [ "$model" = 2b ]; then specs=("0|32|5|tg32" "512|0|3|pp512" "2048|0|3|pp2048")
        else specs=("0|32|3|tg32" "512|0|2|pp512" "2048|0|1|pp2048"); fi
        : > "$OUT/llamacpp-$model.log"
        for spec in "${specs[@]}"; do
            IFS='|' read -r p n r test <<< "$spec"
            printf '\n=== %s %s (%s reps) ===\n' "$label" "$test" "$r" >> "$OUT/llamacpp-$model.log"
            "$LLAMA_BENCH" -m "$gguf" -dev Vulkan0 -ngl 99 -t 12 -p "$p" -n "$n" -r "$r" >> "$OUT/llamacpp-$model.log" 2>&1
        done
    fi
done

python - "$OUT" "$WORK" "${LLAMA_BENCH:+$(dirname "$LLAMA_BENCH")}" <<'PY'
import os, pathlib, re, sys
out, work = pathlib.Path(sys.argv[1]), sys.argv[2]
prism = sys.argv[3] if len(sys.argv) > 3 else ""
home = os.path.expanduser("~")
bs = "\\"
needles = sorted({home, home.replace(bs, "/"), work, work.replace(bs, "/"), prism, prism.replace(bs, "/")}, key=len, reverse=True)
for path in sorted(out.glob("*.log")):
    text = path.read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
    text = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07", "", text)
    for needle in needles:
        if not needle:
            continue
        if prism and needle.lower().startswith(prism.lower()):
            text = text.replace(needle, "<prism>")
        elif needle.lower().startswith(home.lower()):
            text = text.replace(needle, "<home>")
        else:
            text = text.replace(needle, "<tmp>")
    path.write_text(re.sub(r"\n{3,}", "\n\n", text), encoding="utf-8")
PY
echo "done: $OUT"
