#!/bin/bash
# Kindi's 1.0 models on an AMD GPU without a container: a Python environment with PyTorch for ROCm (no system ROCm
# install), the model, the gate and, when asked, a systemd user service. install.sh calls this for the 1.0 models on
# AMD GPUs when the native path is the default; it also runs on its own.
#
#   bash tools/install_amd_native.sh --model a3b|ornith|qwen38-27b|inkling [--dir DIR] [--port N] [--ctx N] [--gpu K]
#                                    [--service] [--name kindi-amd-NAME] [--skip-download] [--skip-verify]
#                                    [--dry-run] [--yes] [--force] [--no-uv-install]
#
# What it does:
#   1. checks the host: Linux x86-64, an AMD GPU of a supported family with /dev/kfd and a render node this user can
#      open (the render and video groups), the card memory for the model (VRAM, or GTT on the Radeon 780M), host RAM;
#   2. a Python 3.12 environment in DIR/venv made with uv: numpy, FastAPI, uvicorn, Jinja2, and PyTorch 2.9.1 for
#      ROCm 6.4 from PyTorch's ROCm index only (with PyPI as an extra index, uv picks the CUDA build). Without uv,
#      it says so and installs uv into ~/.local/bin with Astral's standalone installer, a pinned version whose
#      installer sha256 is checked (tools/uv_ensure.sh); --no-uv-install stops instead and prints the command;
#   3. downloads the GGUF (resume, sha256 against the value in this script);
#   4. kindi convert (the pack manifest; the weights stay in the GGUF), then the gate: kindi verify on the GPU;
#   5. the server: with --service, a systemd user unit kindi-amd-MODEL.service (kindi serve on 127.0.0.1:--port);
#      without it, the exact command to start the server.
# The server listens on 127.0.0.1 only. --dry-run prints the plan and changes nothing.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
MODEL_KEY="" DIR="" PORT="" CTX="" GPUK=0 NAME="" SERVICE=0 DOWNLOAD=1 VERIFY=1 DRY=0 YES=0 FORCE=0 UV_INSTALL=1
while [ $# -gt 0 ]; do
    case "$1" in
        --model) MODEL_KEY=$2; shift 2;;
        --dir) DIR=$2; shift 2;;
        --port) PORT=$2; shift 2;;
        --ctx) CTX=$2; shift 2;;
        --gpu) GPUK=$2; shift 2;;
        --name) NAME=$2; shift 2;;
        --service) SERVICE=1; shift;;
        --skip-download) DOWNLOAD=0; shift;;
        --skip-verify) VERIFY=0; shift;;
        --dry-run) DRY=1; shift;;
        --yes|-y) YES=1; shift;;
        --force) FORCE=1; shift;;
        --no-uv-install) UV_INSTALL=0; shift;;
        -h|--help) sed -n "2,/^set -euo/p" "$0" | sed "$ d"; exit 0;;
        *) echo "unknown option: $1" >&2; exit 2;;
    esac
done
HF=https://huggingface.co
case "$MODEL_KEY" in
    a3b) TITLE="Qwen3.6-35B-A3B"; PORT_DEFAULT=8123; NEED_MIB=23000
        URL=$HF/ggml-org/Qwen3.6-35B-A3B-GGUF/resolve/52f9f9b8052fb9c8b69bba4a95eda0f319ac3d2a/Qwen3.6-35B-A3B-Q4_K_M.gguf
        SHA=f4ffe03c9139e6a905a5d346f77d9fabdd179367c3280dfd005d1e75ca5ed8c8; SIZE=20542732576;;
    ornith) TITLE="Ornith-1.5-35B-A3B"; PORT_DEFAULT=8124; NEED_MIB=23000
        URL=$HF/ornith-ai/Ornith-1.5-35B-A3B-GGUF/resolve/12393612fd4f730ff5aadc23e9b8f9648aa49ceb/Ornith-1.5-35B-Q4_K_M.gguf
        SHA=42739874cc2ccfdb8523b23fbe52e29b2a7555c8176737ca9ca0b5d59859d41f; SIZE=21713463040;;
    qwen38-27b) TITLE="Qwen3.8-27B"; PORT_DEFAULT=8126; NEED_MIB=19000
        URL=$HF/lmstudio-community/Qwen3.8-27B-GGUF/resolve/5a7da681f60570ab5b439a587e912d2e5eddb582/Qwen3.8-27B-Q4_K_M.gguf
        SHA=e00082f779fa385cee8c68a3ec8833a75778cc87272240b942f74e0b8243e520; SIZE=16810714336;;
    inkling) TITLE="Inkling-2-Mini"; PORT_DEFAULT=8125; NEED_MIB=19000
        URL=$HF/unsloth/Inkling-2-Mini-GGUF/resolve/8078d149286eec7193795413b9e0643da6d11fa1/Inkling-2-Mini-UD-Q4_K_M.gguf
        SHA=78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae; SIZE=16610544608;;
    *) echo "--model a3b, ornith, qwen38-27b or inkling" >&2; exit 2;;
esac
SVC_NAME=${NAME:-kindi-amd-$MODEL_KEY}
case "$SVC_NAME" in kindi-amd-*) ;; *) echo "--name must start with kindi-amd- (it names the systemd unit)" >&2; exit 2;; esac
[ -n "$DIR" ] || DIR=$HOME/.kindi/amd-$MODEL_KEY
[ -n "$PORT" ] || PORT=$PORT_DEFAULT
CTX=${CTX:-16384}               # 32K is not yet measured on AMD GPUs
GGUF=$DIR/model/$(basename "$URL")
say() { echo "$SVC_NAME: $*"; }
. "$HERE/tools/unit_env.sh"   # unit_env_add: settings a newer Kindi adds to an existing unit (#112)
. "$HERE/tools/native_cmd.sh"   # native_cmd: the kindi command of a native install, ~/.local/bin/<service> (#138)
die() { echo "$SVC_NAME: ERROR: $*" >&2; exit 1; }
run() { if [ $DRY = 1 ]; then echo "  [dry-run] $*"; else "$@"; fi; }
ask() {
    [ $YES = 1 ] && { say "$1 yes (--yes)"; return 0; }
    [ $DRY = 1 ] && { say "$1 (dry run: no)"; return 1; }
    local a=""; if [ -r /dev/tty ]; then read -r -p "$SVC_NAME: $1 [y/N] " a < /dev/tty || true; fi
    [ "$a" = y ] || [ "$a" = Y ] || [ "$a" = yes ]
}

# ---- 1. the host and the GPU (the KFD topology, as install.sh reads it)
[ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ] || die "Linux x86-64 only"
GFX="" MIB=0 RENDER=""; n=0
for p in /sys/class/kfd/kfd/topology/nodes/*/properties; do
    [ -r "$p" ] || continue
    g=$(awk '$1 == "gfx_target_version" {print $2}' "$p"); [ "${g:-0}" -gt 0 ] || continue
    if [ "$n" = "$GPUK" ]; then
        GFX=$(printf 'gfx%d%d%x' $((g / 10000)) $((g / 100 % 100)) $((g % 100)))
        r=$(awk '$1 == "drm_render_minor" {print $2}' "$p"); RENDER=renderD$r; dv=/sys/class/drm/$RENDER/device
        vram=$(( $(cat "$dv/mem_info_vram_total" 2>/dev/null || echo 0) / 1048576 ))
        gtt=$(( $(cat "$dv/mem_info_gtt_total" 2>/dev/null || echo 0) / 1048576 ))
        MIB=$vram; [ "$gtt" -gt "$MIB" ] && [ "$vram" -lt 8192 ] && MIB=$gtt   # an APU uses system memory (GTT)
    fi
    n=$((n + 1))
done
[ -n "$GFX" ] || die "no AMD GPU $GPUK with the ROCm compute driver (/sys/class/kfd); the amdgpu driver of Linux 6.2 or newer is needed"
case "$GFX" in gfx110[0-3]|gfx120[01]) ;; *) die "AMD GPU $GPUK is $GFX: the 1.0 models run on RDNA3 (gfx1100-gfx1103) and RDNA4 (gfx1200, gfx1201)";; esac
say "AMD GPU $GPUK: $GFX, $MIB MiB usable (/dev/dri/$RENDER)"
[ "$MIB" -ge "$NEED_MIB" ] || die "$TITLE needs about $((NEED_MIB / 1024)) GB of card memory; this GPU has $((MIB / 1024)) GB"
for dev in /dev/kfd "/dev/dri/$RENDER"; do
    if [ -e "$dev" ] && ! { [ -r "$dev" ] && [ -w "$dev" ]; }; then
        msg="this user cannot open $dev: add it to the render and video groups (sudo usermod -aG render,video ${USER:-$(id -un)}), log in again, and run this again"
        [ $DRY = 1 ] && say "[dry-run] warning: $msg" || die "$msg"
    fi
done
RAM_MB=$(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo)
[ "$RAM_MB" -ge $((SIZE / 1048576 + 4096)) ] || say "warning: ${RAM_MB} MiB of RAM available; the model file is read once ($((SIZE / 1000000000)) GB) and about 4 GB more is recommended"
command -v curl >/dev/null || [ $DRY = 1 ] || die "curl is missing"
mkdir -p "$DIR/model" 2>/dev/null || true
FREE_GB=$(df -BG --output=avail "$DIR" 2>/dev/null | tail -1 | tr -dc 0-9)
[ $DOWNLOAD = 0 ] || [ -f "$GGUF.sha256-ok" ] || [ "${FREE_GB:-0}" -ge $((SIZE / 1000000000 + 8)) ] \
    || die "need about $((SIZE / 1000000000 + 8)) GB free in ${DIR} (the model and PyTorch), have ${FREE_GB:-?} GB"

# ---- 2. the Python environment (uv, installed into ~/.local/bin when missing; PyTorch from its ROCm index only)
VENV=$DIR/venv; PY=$VENV/bin/python
if [ ! -x "$PY" ] || [ $FORCE = 1 ]; then
    . "$HERE/tools/uv_ensure.sh"
    ensure_uv "$SVC_NAME" "$DRY" "$UV_INSTALL" || die "no uv: the Python environment needs it"
    run "$UV" venv -p 3.12 "$VENV"
    run "$UV" pip install --python "$PY" numpy fastapi uvicorn jinja2
    run "$UV" pip install --python "$PY" torch==2.9.1 --index-url https://download.pytorch.org/whl/rocm6.4
fi

# ---- 3. the model, with its sha256
if [ $DOWNLOAD = 1 ]; then
    if [ -f "$GGUF.sha256-ok" ]; then say "ok   $(basename "$GGUF") (checked before)"
    else
        [ $YES = 1 ] || [ $DRY = 1 ] || ask "download $(basename "$GGUF") ($((SIZE / 1000000000)) GB) into ${DIR}/model?" || die "stopped"
        run curl -fL --retry 10 --retry-delay 5 -C - -o "$GGUF.part" "$URL"
        if [ $DRY = 0 ]; then
            say "checking the sha256 of $(basename "$GGUF") ..."
            [ "$(sha256sum "$GGUF.part" | cut -d' ' -f1)" = "$SHA" ] || die "sha256 mismatch: $GGUF.part (delete it and run again)"
            mv "$GGUF.part" "$GGUF"; touch "$GGUF.sha256-ok"
        fi
    fi
fi
[ -f "$GGUF" ] || [ $DRY = 1 ] || die "no model file $GGUF (run again without --skip-download)"

# ---- 4. the pack and the gate
if [ ! -f "$DIR/pack/kindi_pack.json" ] || [ $FORCE = 1 ]; then
    run env PYTHONPATH="$HERE" "$PY" -m kindi convert "$GGUF" --out "$DIR/pack" --force
fi
SVC_ENV="KINDI_PACK=$DIR/pack KINDI_STATE_DIR=$DIR/state KINDI_CTX=$CTX KINDI_HOST=127.0.0.1 HIP_VISIBLE_DEVICES=$GPUK"
SVC_ENV="$SVC_ENV MIOPEN_USER_DB_PATH=$DIR/state/miopen MIOPEN_CUSTOM_CACHE_DIR=$DIR/state/miopen PYTHONUNBUFFERED=1"
[ "$GFX" != gfx1103 ] || SVC_ENV="$SVC_ENV HSA_OVERRIDE_GFX_VERSION=11.0.2 HSA_ENABLE_SDMA=0"   # the 780M: gfx1102 code
# the reply limit when a request sets no max_tokens (#112): the server default is 1,024 tokens, which ends a long
# reasoning reply before its answer; the container profiles of install.sh set 65,536 (the server keeps it within the context)
SVC_ENV="$SVC_ENV KINDI_MAX_TOKENS=${KINDI_MAX_TOKENS:-65536}"
say "context: $CTX tokens"
if [ $VERIFY = 1 ]; then
    say "the gate: kindi verify on the GPU (minutes)"
    run env $SVC_ENV PYTHONPATH="$HERE" "$PY" -m kindi verify || die "kindi verify did not pass: no server is set up"
fi

# ---- 5. the server (127.0.0.1 only); a systemd user unit only with --service
CMD="env $SVC_ENV PYTHONPATH=$HERE $PY -m kindi serve --host 127.0.0.1 --port $PORT"
UNIT=$HOME/.config/systemd/user/$SVC_NAME.service
if [ -f "$UNIT" ] && [ $FORCE = 0 ]; then
    # an upgrade over an existing unit: it is left as it is (--force replaces it), except the reply limit, added when
    # the unit has none (#112; a value set there stays)
    say "$UNIT exists already; it is left as it is (use --force to replace it)"
    unit_env_add "$UNIT" KINDI_MAX_TOKENS "${KINDI_MAX_TOKENS:-65536}" "$SVC_NAME"
    native_cmd "$SVC_NAME" "$PY"   # the kindi command of this install (#138)
    say "done"
    exit 0
fi
if [ $SERVICE = 1 ]; then
    { command -v systemctl >/dev/null && systemctl --user show-environment >/dev/null 2>&1; } || [ $DRY = 1 ] \
        || die "no systemd user session; start the server yourself: $CMD"
    say "writing $UNIT (127.0.0.1:$PORT)"
    if [ $DRY = 0 ]; then
        mkdir -p "$(dirname "$UNIT")"
        cat > "$UNIT" <<EOF
[Unit]
Description=Kindi $TITLE on AMD $GFX (OpenAI API on 127.0.0.1:$PORT)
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
        systemctl --user enable --now "$SVC_NAME.service"
    fi
    [ $DRY = 1 ] || say "started. check: curl -s 127.0.0.1:$PORT/health"
else
    say "start the server with:"
    echo "  $CMD"
fi
# the kindi command of this install (#138): ~/.local/bin/SVC_NAME, a wrapper that runs kindi with the unit's settings
if [ -f "$UNIT" ] || { [ $DRY = 1 ] && [ $SERVICE = 1 ]; }; then native_cmd "$SVC_NAME" "$PY"; fi
say "done"
