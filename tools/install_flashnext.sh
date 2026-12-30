#!/bin/bash
# Kindi: Qwen3.8-Flash-Next and Qwen3.6-35B-A3B (native install; docs/FLASHNEXT.md). install.sh calls this for
# --model flashnext, a3b, ornith, qwen4 or qwen4tf, or a plan with a server of either model; it also runs on its own.
#
#   bash tools/install_flashnext.sh [--model flashnext|a3b|ornith|qwen4|qwen4tf] [--dir DIR] [--plan PLAN.json] [--port 8102]
#                                   [--no-mtp] [--no-service] [--skip-download] [--skip-verify] [--dry-run] [--yes]
#                                   [--force]
#
# --model flashnext (the default) installs Qwen3.8-Flash-Next as described below (dir ~/.kindi/flashnext, port 8102,
# kindi-flashnext.service). --model a3b installs Qwen3.6-35B-A3B (Qwen's MoE, 35B total, 3B active, Apache-2.0): the
# one Q4_K_M GGUF of ggml-org (20.5 GB) in place of the shards, its MTP head from Qwen's Apache-2.0 release (19 tensors, 1.7 GB, converted to 0.53 GB), the same engine
# (the dense layers and the hot experts on the card, the other 18 GB of experts on the CPU from host RAM); 32 GB of
# RAM or more is recommended; dir ~/.kindi/a3b, port 8103, kindi-a3b.service, kindi plan --model a3b. --model ornith
# installs Ornith-1.5-35B-A3B (ornith-ai's fine-tune of the same architecture, MIT): ornith-ai's Q4_K_M GGUF (21.7 GB)
# with its MTP block inside the file (blk.40, no separate head), the same engine and RAM advice; dir ~/.kindi/ornith,
# port 8104, kindi-ornith.service, kindi plan --model ornith. --model qwen4 installs Qwen4-35B-A3B (Qwen, Apache-2.0;
# text only): ggml-org's Q4_K_M GGUF (3 shards, 32.8 GB), the same engine; 48 GB of RAM or more is recommended; dir
# ~/.kindi/qwen4, port 8105, kindi-qwen4.service, kindi plan --model qwen4. --model qwen4tf installs
# Qwen4-35B-A3B-TableFree (wolledotai, Apache-2.0; Qwen4-35B-A3B without the n-gram table): one Q3_K_XL GGUF (15.5 GB),
# the same engine; 24 GB of RAM or more is recommended; dir ~/.kindi/qwen4tf, port 8106, kindi-qwen4tf.service.
#
# What it does:
#   1. checks the host: Linux x86-64 with AVX2 (or AVX1 / SSE4.2: slower CPU experts), gcc, python3 (3.10 or newer) with venv, the NVIDIA driver, the RAM
#      (the experts, 50 GB, stay in host RAM: 64 GB or more; with less the kernel reads them from disk) and the disk;
#   2. the cards: the plan's Flash-Next server (--plan), else kindi plan --model flashnext (the fastest card that holds
#      the dense layers, sm_61 or later, 8 GB free); the engine puts the most used experts in the VRAM left on each
#      card (sized from the free VRAM at start, kindi/qwen4exp-experts.json);
#   3. a Python environment in DIR/venv: PyTorch (CUDA 12.4 wheels), numpy, Jinja2, FastAPI, uvicorn;
#   4. downloads the model, ISTA-DASLab's Qwen3.8-Flash-Next GSQ-RCO IQ3_S GGUF (2 shards, 83.6 GB), with resume, and
#      checks each shard's sha256 against the values in this script;
#   5. the MTP head (on unless --no-mtp or KINDI_MTP=0): its 31 tensors fetched by byte range from Qwen's official
#      release (5.2 GB, not the whole repository), converted here with Kindi's importer (kindi/qwen4exp_mtp_import.py)
#      and the compact form (tools/qwen4exp_mtp_compact.py); the fetched tensors are deleted after. The head is under
#      the Qwen Community License 1.0 (the notice is in the converted file and in docs/FLASHNEXT.md);
#   6. kindi convert (the pack: the shards' sizes and fast hashes), then the gate: kindi verify, teacher-forced
#      against the black-box reference (8 prompts, 174 tokens; 173 of 174 with the one miss a near-tie);
#   7. a systemd user service, kindi-flashnext.service (Kindi's OpenAI server, kindi serve, on --port), and starts it.
# --dry-run prints the plan and changes nothing.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
DIR=${KINDI_FN_DIR:-}
MODEL_KEY=flashnext
PORT="" PLAN="" MTP=1 SERVICE=1 DOWNLOAD=1 VERIFY=1 DRY=0 YES=0 FORCE=0 PORT_SET=0
[ "${KINDI_MTP:-1}" = 0 ] && MTP=0
while [ $# -gt 0 ]; do
    case "$1" in
        --model) MODEL_KEY=$2; shift 2;;
        --dir) DIR=$2; shift 2;;
        --plan) PLAN=$2; shift 2;;
        --port) PORT=$2; PORT_SET=1; shift 2;;
        --no-mtp) MTP=0; shift;;
        --no-service) SERVICE=0; shift;;
        --skip-download) DOWNLOAD=0; shift;;
        --skip-verify) VERIFY=0; shift;;
        --dry-run) DRY=1; shift;;
        --yes|-y) YES=1; shift;;
        --force) FORCE=1; shift;;
        -h|--help) sed -n 2,36p "$0"; exit 0;;
        *) echo "unknown option: $1" >&2; exit 2;;
    esac
done
case "$MODEL_KEY" in
    flashnext)
        TITLE="Qwen3.8-Flash-Next"; SVC_NAME=kindi-flashnext; MODEL_NAME=qwen38-flash-next
        PORT_DEFAULT=8102; DIR_DEFAULT=$HOME/.kindi/flashnext; MODEL_GB=84
        REPO=https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/ed59f92082b1e93c0e96d60a8b11aab089b52f09/IQ3_S
        SHARDS=("Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf")
        SHAS=(4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3 316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113)
        SIZES=(54817524224 28800138432)
        NEED_GB=$((84 + 8))             # the shards, and the MTP head's fetched tensors while they are converted
        ;;
    a3b)
        TITLE="Qwen3.6-35B-A3B"; SVC_NAME=kindi-a3b; MODEL_NAME=qwen36-35b-a3b
        PORT_DEFAULT=8103; DIR_DEFAULT=$HOME/.kindi/a3b; MODEL_GB=21
        REPO=https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF/resolve/52f9f9b8052fb9c8b69bba4a95eda0f319ac3d2a
        SHARDS=("Qwen3.6-35B-A3B-Q4_K_M.gguf")
        SHAS=(f4ffe03c9139e6a905a5d346f77d9fabdd179367c3280dfd005d1e75ca5ed8c8)
        SIZES=(20542732576)
        NEED_GB=24                      # the one file and some room for the pack and the state
        ;;
    ornith)
        # Ornith-1.5-35B-A3B (ornith-ai, MIT): the qwen35moe architecture with its MTP block in the file (blk.40)
        TITLE="Ornith-1.5-35B-A3B"; SVC_NAME=kindi-ornith; MODEL_NAME=ornith-1.5-35b-a3b
        PORT_DEFAULT=8104; DIR_DEFAULT=$HOME/.kindi/ornith; MODEL_GB=22
        REPO=https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-GGUF/resolve/12393612fd4f730ff5aadc23e9b8f9648aa49ceb
        SHARDS=("Ornith-1.5-35B-Q4_K_M.gguf")
        SHAS=(42739874cc2ccfdb8523b23fbe52e29b2a7555c8176737ca9ca0b5d59859d41f)
        SIZES=(21713463040)
        NEED_GB=25
        ;;
    qwen4)
        # Qwen4-35B-A3B (Qwen, Apache-2.0): the qwen4exp architecture (Flash-Next's) at 256 experts; text only
        TITLE="Qwen4-35B-A3B"; SVC_NAME=kindi-qwen4; MODEL_NAME=qwen4-35b-a3b
        PORT_DEFAULT=8105; DIR_DEFAULT=$HOME/.kindi/qwen4; MODEL_GB=33
        REPO=https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/06c1bf24df22f0045948928730f4ac8169a81f30
        SHARDS=("Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf" "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf"
                "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf")
        SHAS=(3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c
              5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634
              70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7)
        SIZES=(10948032 27989660224 4897230240)
        NEED_GB=36
        MTP=0                           # (the MTP head of this release is not used in 0.9.5)
        ;;
    qwen4tf)
        # Qwen4-35B-A3B-TableFree (wolledotai, Apache-2.0): qwen4exp at 256 experts with no n-gram table and the MTP
        # head built into the file (blk.40)
        TITLE="Qwen4-35B-A3B-TableFree"; SVC_NAME=kindi-qwen4tf; MODEL_NAME=qwen4-35b-a3b-tablefree
        PORT_DEFAULT=8106; DIR_DEFAULT=$HOME/.kindi/qwen4tf; MODEL_GB=16
        REPO=https://huggingface.co/wolledotai/Qwen4-35B-A3B-TableFree-GGUF/resolve/eb9b58ebcd470dff29609f9ceb03e8318c58e40d
        SHARDS=("wolle-one-checkpoint-Q3_K_XL.gguf")
        SHAS=(840186e806863f2d87a79c09ab6dba44976e35d8f3bc1677cb15e3a72d4b3be6)
        SIZES=(15521959520)
        NEED_GB=18
        ;;
    *) echo "unknown model: $MODEL_KEY (flashnext, a3b, ornith, qwen4 or qwen4tf)" >&2; exit 2;;
esac
[ -n "$DIR" ] || DIR=$DIR_DEFAULT
[ -n "$PORT" ] || PORT=$PORT_DEFAULT
say() { echo "$SVC_NAME: $*"; }
. "$HERE/tools/unit_env.sh"   # unit_env_add: settings a newer Kindi adds to an existing unit (#112)
. "$HERE/tools/native_cmd.sh"   # native_cmd: the kindi command of a native install, ~/.local/bin/<service> (#138)
die() { echo "$SVC_NAME: ERROR: $*" >&2; exit 1; }
run() { if [ $DRY = 1 ]; then echo "  [dry-run] $*"; else "$@"; fi; }
# ---- 1. host checks
[ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ] || die "Linux x86-64 only"
# the CPU expert kernels: AVX2, or the AVX1 / SSE4.2 builds (kindi/cpu_isa.py; the same tokens, slower)
grep -qw sse4_2 /proc/cpuinfo || die "the CPU has no SSE4.2 (the CPU expert kernels need SSE4.2, AVX or AVX2)"
grep -qw avx2 /proc/cpuinfo || echo "note: no AVX2 on this CPU; the CPU experts use the AVX1 / SSE4.2 build (same tokens, slower)"
command -v gcc >/dev/null || die "gcc is missing (apt install build-essential): the CPU expert kernels are built with it"
command -v python3 >/dev/null || die "python3 is missing"
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' || die "Python 3.10 or newer is needed (found $(python3 -V 2>&1))"
python3 -c 'import venv, ensurepip' 2>/dev/null || die "the Python venv module is missing (apt install python3-venv)"
command -v nvidia-smi >/dev/null || die "no NVIDIA driver (nvidia-smi)"
RAM_GB=$(awk '/MemTotal/ {printf "%d", $2 / 1048576}' /proc/meminfo)
CORES=$(nproc)
mkdir -p "$DIR" 2>/dev/null || true
FREE_GB=$(df -BG --output=avail "$DIR" 2>/dev/null | tail -1 | tr -dc 0-9)
say "RAM ${RAM_GB} GB, ${CORES} CPU threads; ${DIR}: ${FREE_GB:-?} GB free"
if [ "$MODEL_KEY" = qwen4tf ]; then
    if [ "$RAM_GB" -lt 24 ]; then
        say "warning: ${RAM_GB} GB of RAM: the experts that do not fit the card are then read from the disk at each"
        say "         token, which is much slower than from RAM (24 GB or more is recommended)"
    fi
elif [ "$MODEL_KEY" = a3b ] || [ "$MODEL_KEY" = ornith ] || [ "$MODEL_KEY" = qwen4 ]; then
    if [ "$RAM_GB" -lt 32 ]; then
        say "warning: ${RAM_GB} GB of RAM: the experts that do not fit the card (most of the 18 GB) are then read from the"
        say "         disk at each token, which is much slower than from RAM (32 GB or more is recommended)"
    fi
elif [ "$RAM_GB" -lt 64 ]; then
    say "warning: ${RAM_GB} GB of RAM: the experts that do not fit the cards (most of the 50 GB) are then read from the"
    say "         disk at each token, which is much slower than from RAM (64 GB or more is recommended)"
fi
# what fits, before the download (kindi.memfit: the same rule the engine uses to lock the embedding tables); Qwen4 and
# Qwen4 TableFree: after the plan, for its card (the menu's rule)
[ "$MODEL_KEY" != flashnext ] || PYTHONPATH="$HERE" python3 -m kindi.memfit flashnext --ram-gb "$((RAM_GB > 4 ? RAM_GB - 4 : 1))" | sed "s/^/$SVC_NAME: what fits: /" || true
[ $DOWNLOAD = 0 ] || [ "${FREE_GB:-0}" -ge $NEED_GB ] || die "need about ${NEED_GB} GB free in ${DIR}, have ${FREE_GB:-?} GB"
# ---- 2. the cards (the plan)
if [ -z "$PLAN" ]; then
    PLAN=$DIR/plan.json
    if [ $DRY = 1 ]; then
        PYTHONPATH="$HERE" python3 -m kindi.place --model "$MODEL_KEY" || die "kindi plan: no card here runs $TITLE (see above)"
    else
        PYTHONPATH="$HERE" python3 -m kindi.place --model "$MODEL_KEY" --name "$SVC_NAME" --port-base "$PORT" --out "$PLAN" \
            || die "kindi plan: no card here runs $TITLE (see above; a card of compute capability 5.0 or later with $([ "$MODEL_KEY" = flashnext ] && echo 8 || echo 4) GB free)"
    fi
fi
PLAN_ENV="CUDA_DEVICE_ORDER=PCI_BUS_ID KINDI_FN_CARDS=0"
if [ -f "$PLAN" ]; then
    if ! PYTHONPATH="$HERE" python3 -m kindi.place --check "$PLAN" >/dev/null; then
        PYTHONPATH="$HERE" python3 -m kindi.place --check "$PLAN" | sed 's/^/    /' || true
        [ $DRY = 1 ] && say "[dry-run] the plan does not fit the cards' free memory now; a real run stops here" \
            || die "the plan $PLAN does not fit the cards here (kindi plan again)"
    fi
    read -r PLAN_ENV PLAN_PORT < <(python3 -c '
import json, sys
p = json.load(open(sys.argv[1]))
s = [x for x in p["servers"] if x["engine"] == "flashnext" and x.get("model", "flashnext") == sys.argv[2]]
if s:
    print("%s %s" % (" ".join("%s=%s" % kv for kv in sorted(s[0]["env"].items())).replace(" ", "|"), s[0]["port"]))
' "$PLAN" "$MODEL_KEY")
    [ -n "${PLAN_ENV:-}" ] || die "the plan $PLAN has no $TITLE server"
    PLAN_ENV=${PLAN_ENV//|/ }
    [ $PORT_SET = 1 ] || PORT=$PLAN_PORT
fi
say "cards: $PLAN_ENV; port $PORT; MTP head $([ $MTP = 1 ] && echo on || echo off)"
# Qwen4 and Qwen4 TableFree: what fits, for the plan's first card and this RAM (kindi.place menu_offer: the class the
# installer's menu names, from the engine's own rule, kindi.memfit plan_pin)
if [ "$MODEL_KEY" = qwen4 ] || [ "$MODEL_KEY" = qwen4tf ]; then
    first=$(printf '%s\n' "$PLAN_ENV" | sed -n 's/.*CUDA_VISIBLE_DEVICES=\([^ ,]*\).*/\1/p')
    row=$(nvidia-smi ${first:+-i "$first"} --query-gpu=memory.total,compute_cap --format=csv,noheader,nounits 2>/dev/null | sed -n 1p || true)
    vram=$(printf '%s' "$row" | cut -d, -f1 | tr -dc 0-9); cc=$(printf '%s' "$row" | cut -d, -f2 | tr -dc 0-9)
    if [ -n "$vram" ] && [ -n "$cc" ]; then
        PYTHONPATH="$HERE" python3 -m kindi.memfit "$MODEL_KEY" --vram-mib "$vram" --sm "$cc" \
            --ram-mib "$(awk '/MemTotal/ {print int($2 / 1024)}' /proc/meminfo)" \
            --avail-mib "$(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo)" | sed "s/^/$SVC_NAME: what fits: /" || true
    fi
fi
# ---- 3. the Python environment
VENV=$DIR/venv
if [ ! -x "$VENV/bin/python" ] || [ $FORCE = 1 ]; then
    run python3 -m venv "$VENV"
    run "$VENV/bin/pip" install -q --upgrade pip
    # cards below sm_75 need a CUDA 12.x build (the CUDA 13 builds dropped them); FAKE_COMPUTE_CAP is for dry-run tests
    selection=()
    visible=$(printf '%s\n' "$PLAN_ENV" | sed -n 's/.*CUDA_VISIBLE_DEVICES=\([^ ]*\).*/\1/p')
    [ -z "$visible" ] || selection=(-i "$visible")
    CC=${FAKE_COMPUTE_CAP:-$(nvidia-smi "${selection[@]}" --query-gpu=compute_cap --format=csv,noheader,nounits 2>/dev/null |
        awk '$1 ~ /^[0-9]+\.[0-9]+$/ && (min == "" || $1+0 < min+0) {min=$1} END {print min}')}
    CCN=$(echo "${CC:-0}" | awk -F. '{print $1*10+$2}')
    if [ "$CCN" -gt 0 ] && [ "$CCN" -lt 75 ]; then
        TORCH_SPEC="torch==2.9.1"; TORCH_IDX=https://download.pytorch.org/whl/cu126
    elif [ "$CCN" -ge 100 ]; then
        # Blackwell (sm_100/sm_120, RTX 50): the cu124/cu126 wheels have no sm_120 kernels and their NVRTC does not know
        # compute_120 ("no kernel image is available"); the CUDA 12.8 builds have both
        TORCH_SPEC="torch==2.9.1"; TORCH_IDX=https://download.pytorch.org/whl/cu128
    else
        TORCH_SPEC="torch==2.6.0"; TORCH_IDX=https://download.pytorch.org/whl/cu124
    fi
    say "compute capability ${CC:-unknown}: $TORCH_SPEC from $TORCH_IDX"
    run "$VENV/bin/pip" install -q "$TORCH_SPEC" --index-url "$TORCH_IDX"
    run "$VENV/bin/pip" install -q "numpy<3" "Jinja2>=3.1" "fastapi>=0.100" "uvicorn>=0.23"
fi
PY=$VENV/bin/python
# ---- 4. the model, with sha256 checks
mkdir -p "$DIR/model" 2>/dev/null || true
fetch() {   # URL FILE SHA256 SIZE
    if [ -f "$2.sha256-ok" ] && [ "$(stat -c %s "$2" 2>/dev/null || echo 0)" = "$4" ]; then say "ok   $(basename "$2") (checked before)"; return; fi
    run curl -fL --retry 10 --retry-delay 5 -C - -o "$2" "$1"
    if [ $DRY = 0 ]; then
        say "checking the sha256 of $(basename "$2") ..."
        [ "$(sha256sum "$2" | cut -d' ' -f1)" = "$3" ] || die "sha256 mismatch: $2 (delete it and run again)"
        touch "$2.sha256-ok"
    fi
    say "got  $(basename "$2")"
}
if [ $DOWNLOAD = 1 ]; then
    if [ $YES = 0 ] && [ $DRY = 0 ] && [ ! -f "$DIR/model/${SHARDS[${#SHARDS[@]}-1]}.sha256-ok" ]; then
        read -r -p "Download about ${MODEL_GB} GB into ${DIR}/model? [y/N] " ok
        [ "$ok" = y ] || [ "$ok" = Y ] || die "stopped"
    fi
    for i in "${!SHARDS[@]}"; do fetch "$REPO/${SHARDS[$i]}" "$DIR/model/${SHARDS[$i]}" "${SHAS[$i]}" "${SIZES[$i]}"; done
fi
MODEL=$DIR/model/${SHARDS[0]}
# ---- 5. the MTP head: fetched by byte range from Qwen's release and converted here
if [ "$MODEL_KEY" = flashnext ] && [ $MTP = 1 ] && [ ! -f "$DIR/model/qwen4exp-mtp-q2.gguf" ]; then
    say "the MTP head: 31 tensors (5.2 GB) by byte range from Qwen/Qwen3.8-Flash-Next (Qwen Community License 1.0)"
    run "$PY" "$HERE/tools/qwen4exp_mtp_fetch.py" "$DIR/mtp-src"
    run env PYTHONPATH="$HERE" "$PY" -m kindi.qwen4exp_mtp_import "$DIR/mtp-src" "$DIR/model/qwen4exp-mtp.gguf"
    run env PYTHONPATH="$HERE" "$PY" "$HERE/tools/qwen4exp_mtp_compact.py" "$DIR/model/qwen4exp-mtp.gguf" "$DIR/model/qwen4exp-mtp-q2.gguf"
    run rm -rf "$DIR/mtp-src"
fi
if [ "$MODEL_KEY" = a3b ] && [ $MTP = 1 ] && [ ! -f "$DIR/model/qwen35moe-mtp.gguf" ]; then
    # the A3B head: 19 tensors (1.7 GB) of Qwen's release (Apache-2.0) at a fixed revision, converted here
    # (kindi/qwen35moe_mtp_import.py, experts IQ4_NL, 0.53 GB); the server drafts with it (KINDI_FN_DRAFT=auto)
    say "the MTP head: 19 tensors (1.7 GB) by byte range from Qwen/Qwen3.6-35B-A3B (Apache-2.0)"
    run "$PY" "$HERE/tools/qwen4exp_mtp_fetch.py" "$DIR/mtp-src"         --repo https://huggingface.co/Qwen/Qwen3.6-35B-A3B/resolve/345d467b117d1fd5eda9b879a5988de9ae5f47a7
    run env PYTHONPATH="$HERE" "$PY" -m kindi.qwen35moe_mtp_import "$DIR/mtp-src" "$DIR/model/qwen35moe-mtp.gguf"
    run rm -rf "$DIR/mtp-src"
fi
# ---- 6. the pack and the gate
if [ ! -f "$DIR/pack/kindi_pack.json" ] || [ $FORCE = 1 ]; then
    run env PYTHONPATH="$HERE" "$PY" -m kindi --pack "$DIR/pack" convert "$MODEL" --out "$DIR/pack" --force
fi
# the engine's settings (the engine owner's defaults, 11-16): the mailbox pass and the adaptive card cache; the
# experts' pages locked in RAM (KINDI_QXG_PIN, about 50 GB) only with RAM to spare; every physical core for the CPU
# experts; the context from the main card's free memory (the expert plan keeps room for it)
# (kindi.cores: one CPU per physical core, within the affinity and the container's CPU quota; lscpu if that fails)
CORES_LIST=$(PYTHONPATH="$HERE" python3 -c 'from kindi.cores import default_cpu_list; print(default_cpu_list())' 2>/dev/null || true)
[ -n "$CORES_LIST" ] || CORES_LIST=$(lscpu -p=CPU,CORE,SOCKET 2>/dev/null | grep -v '^#' | sort -t, -k3,3n -k2,2n -u | awk -F, '!seen[$3","$2]++ {print $1}' | paste -sd, - || true)
[ -n "$CORES_LIST" ] || CORES_LIST="0-$((CORES - 1))"
MAIN=$(echo "$PLAN_ENV" | tr ' ' '\n' | sed -n 's/^CUDA_VISIBLE_DEVICES=\([^,]*\).*/\1/p')
FREE_MIB=$(nvidia-smi ${MAIN:+-i "$MAIN"} --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9 || true)
if [ "${FREE_MIB:-0}" -ge 11000 ]; then LMAX=16384; else LMAX=8192; fi
ENG_ENV="KINDI_QXG_PASS=1 KINDI_QXG_ADAPT=1 KINDI_QXG_LMAX=$LMAX KINDI_FN_CPUS=$CORES_LIST"
if [ "$MODEL_KEY" = flashnext ] && [ "$RAM_GB" -ge 96 ]; then ENG_ENV="$ENG_ENV KINDI_QXG_PIN=1"; fi
# a3b, ornith: the 18 GB of experts page-locked with 64 GB of RAM or more (the streamed, tensor-core prompt path needs it:
# 3060, 4K prompt 1,174 tok/s against 240 without)
if { [ "$MODEL_KEY" = a3b ] || [ "$MODEL_KEY" = ornith ] || [ "$MODEL_KEY" = qwen4 ] || [ "$MODEL_KEY" = qwen4tf ]; } && [ "$RAM_GB" -ge 64 ]; then ENG_ENV="$ENG_ENV KINDI_QXG_PIN=1"; fi
if [ "$MODEL_KEY" = flashnext ] && [ -f "$HOME/.config/systemd/user/kindi-dsv41.service" ]; then
    # a host that also serves DeepSeek: no nibble copies and no locked pages (they take the page cache DeepSeek uses)
    ENG_ENV="$ENG_ENV KINDI_QX_NIB=0"; ENG_ENV=${ENG_ENV/ KINDI_QXG_PIN=1/}
    say "kindi-dsv41.service is on this host: Flash-Next keeps off its page cache (KINDI_QX_NIB=0, no locked pages)"
fi
say "engine: $ENG_ENV"
SVC_ENV="$PLAN_ENV $ENG_ENV KINDI_PACK=$DIR/pack KINDI_STATE_DIR=$DIR/state KINDI_CPU_CACHE=$DIR/cpu KINDI_MODEL_NAME=$MODEL_NAME PYTHONUNBUFFERED=1"
[ $MTP = 1 ] || [ "$MODEL_KEY" != flashnext ] || SVC_ENV="$SVC_ENV KINDI_MTP=0"
# the reply limit when a request sets no max_tokens (#112): the server default is 1,024 tokens, which ends a long
# reasoning reply before its answer; the container profiles of install.sh set 65,536 (the server keeps it within the context)
SVC_ENV="$SVC_ENV KINDI_MAX_TOKENS=${KINDI_MAX_TOKENS:-65536}"
if [ $VERIFY = 1 ]; then
    case "$MODEL_KEY" in a3b) GATE="9 prompts, 194 tokens" ;; ornith) GATE="9 prompts, 206 tokens" ;; qwen4) GATE="the qwen4 reference prompts" ;; qwen4tf) GATE="the TableFree reference prompts" ;; *) GATE="8 prompts, 174 tokens" ;; esac
    say "the gate: kindi verify ($GATE, teacher-forced; minutes)"
    run env $SVC_ENV PYTHONPATH="$HERE" "$PY" -m kindi verify || die "kindi verify did not pass: no service is installed"
fi
# ---- 7. the service
UNIT=$HOME/.config/systemd/user/$SVC_NAME.service
if [ $SERVICE = 1 ] && [ -f "$UNIT" ] && [ $FORCE = 0 ]; then
    say "a $SVC_NAME.service exists already ($UNIT); it is left as it is (use --force to replace it)"
    SERVICE=0
    # an upgrade: the reply limit added when the unit has none (#112); a value set there stays
    unit_env_add "$UNIT" KINDI_MAX_TOKENS "${KINDI_MAX_TOKENS:-65536}" "$SVC_NAME"
fi
if [ $SERVICE = 1 ]; then
    say "writing $UNIT (port $PORT)"
    if [ $DRY = 0 ]; then
        mkdir -p "$(dirname "$UNIT")"
        cat > "$UNIT" <<EOF
[Unit]
Description=Kindi $TITLE server (OpenAI API on 127.0.0.1:$PORT)
After=network-online.target
[Service]
WorkingDirectory=$HERE
Environment=$SVC_ENV PYTHONPATH=$HERE
ExecStart=$PY -m kindi serve --host 127.0.0.1 --port $PORT
Restart=on-failure
TimeoutStartSec=1800
[Install]
WantedBy=default.target
EOF
        systemctl --user daemon-reload
        systemctl --user enable --now $SVC_NAME.service
    fi
    say "started; the first start reads the model (minutes on a cold disk). check: curl -s 127.0.0.1:$PORT/health"
fi
# the kindi command of this install (#138): ~/.local/bin/SVC_NAME, a wrapper that runs kindi with the unit's settings
if [ -f "$UNIT" ] || { [ $DRY = 1 ] && [ $SERVICE = 1 ]; }; then native_cmd "$SVC_NAME" "$PY"; fi
say "done"
