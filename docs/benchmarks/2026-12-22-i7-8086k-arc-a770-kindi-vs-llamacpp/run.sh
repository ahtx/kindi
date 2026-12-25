#!/usr/bin/env bash
# 2026-12-22 Arc A770: kindi arc pack/verify/serve vs same-card llama.cpp Vulkan (Bonsai 2 2B).
# Usage: LLAMA_BENCH=/path/to/llama-bench bash run.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
OUT=${OUT:-$HERE}
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
cd "$ROOT"

GGUF=${GGUF:-$HOME/.kindi/models/Ternary-Bonsai-2-2B-PTQ1_0.gguf}
PACK=$WORK/pack-2b
PROMPT=$WORK/prompt.txt
KINDI_BIN=${KINDI_BIN:-python}
[ -f "$GGUF" ] || { echo "missing GGUF: $GGUF" >&2; exit 2; }
mkdir -p "$OUT"
python - "$PROMPT" <<'PY'
import pathlib, sys
para = ("The machine reads one token at a time. It keeps the state of every layer in memory. "
        "A steady stream of small steps moves the answer forward. We measure the time for each step "
        "and the time before the first token appears. The numbers are written to a report so another "
        "run can compare them. ")
pathlib.Path(sys.argv[1]).write_text(para * 200, encoding="utf-8")
PY

"$KINDI_BIN" -m kindi arc pack "$GGUF" "$PACK" > "$OUT/pack-2b.log" 2>&1
KINDI_PACK="$PACK" "$KINDI_BIN" -m kindi verify > "$OUT/verify-2b.log" 2>&1

port=8123
for cell in "512|4096" "2048|8192"; do
    IFS='|' read -r tokens ctx <<< "$cell"
    state=$WORK/state-2b-$tokens
    KINDI_PACK="$PACK" KINDI_STATE_DIR="$state" KINDI_CTX="$ctx" \
        "$KINDI_BIN" -m kindi serve --host 127.0.0.1 --port "$port" > "$OUT/server-2b-$tokens.log" 2>&1 &
    pid=$!
    for _ in $(seq 1 60); do
        curl -fsS -m 2 "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1 && break
        sleep 1
    done
    "$KINDI_BIN" "$OUT/server_bench.py" --port "$port" --prompt-file "$PROMPT" \
        --out "$OUT/server-2b-$tokens.json" --target-tokens "$tokens" --runs 3 --max-tokens 32
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
done

if [ -n "${LLAMA_BENCH:-}" ]; then
    : > "$OUT/llamacpp-2b.log"
    for spec in "0|32|5|tg32" "512|0|3|pp512" "2048|0|3|pp2048"; do
        IFS='|' read -r p n r label <<< "$spec"
        printf '\n=== 2B %s (%s reps) ===\n' "$label" "$r" >> "$OUT/llamacpp-2b.log"
        "$LLAMA_BENCH" -m "$GGUF" -dev Vulkan0 -ngl 99 -t 12 -p "$p" -n "$n" -r "$r" >> "$OUT/llamacpp-2b.log" 2>&1
    done
fi

python - "$OUT" "$WORK" <<'PY'
import os, pathlib, re, sys
out, work = pathlib.Path(sys.argv[1]), sys.argv[2]
home = os.path.expanduser("~")
bs = "\\"
needles = sorted({home, home.replace(bs, "/"), work, work.replace(bs, "/")}, key=len, reverse=True)
for path in sorted(out.glob("*.log")):
    text = path.read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
    text = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07", "", text)
    for needle in needles:
        if needle:
            text = text.replace(needle, "<home>" if needle.lower().startswith(home.lower()) else "<tmp>")
    path.write_text(re.sub(r"\n{3,}", "\n\n", text), encoding="utf-8")
PY
echo "done: $OUT"
