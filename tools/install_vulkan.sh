#!/bin/bash
# Kindi on the Vulkan engine (experimental, Ternary-Bonsai 2B and 4B): native install, no container. install.sh calls
# this for --gpu vulkan; it also runs on its own.
#
#   bash tools/install_vulkan.sh [--model 2b|4b] [--dir DIR] [--port N] [--device N|NAME] [--ctx N]
#                                [--name kindi-vulkan-MODEL] [--no-service] [--skip-download] [--skip-verify]
#                                [--dry-run] [--yes] [--force]
#
# What it does:
#   1. checks the host: Linux x86-64, python3 3.10 or newer with venv, and a Vulkan 1.1 device (the system Vulkan loader
#      libvulkan.so.1 and the driver of the card: Mesa RADV for AMD, the NVIDIA driver, Mesa ANV for Intel);
#   2. a Python environment in DIR/venv with numpy, vulkan, Jinja2, FastAPI and uvicorn (no PyTorch, no CuPy);
#   3. downloads the GGUF (resume, sha256 against the value in this script);
#   4. kindi vulkan pack (the pack manifest; the weights stay in the GGUF), then the gate: kindi vulkan MODEL --ref
#      against the llama.cpp reference tokens of the file;
#   5. a systemd user service, kindi-vulkan-MODEL.service (kindi serve on 127.0.0.1:--port), and starts it.
# --dry-run prints the plan and changes nothing.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
MODEL_KEY=2b DIR="" PORT="" DEVICE="${KINDI_VULKAN_DEVICE:-}" NAME="" CTX="" SERVICE=1 DOWNLOAD=1 VERIFY=1 DRY=0 YES=0 FORCE=0
while [ $# -gt 0 ]; do
    case "$1" in
        --model) MODEL_KEY=$2; shift 2;;
        --dir) DIR=$2; shift 2;;
        --port) PORT=$2; shift 2;;
        --device) DEVICE=$2; shift 2;;
        --name) NAME=$2; shift 2;;
        --ctx) CTX=$2; shift 2;;
        --no-service) SERVICE=0; shift;;
        --skip-download) DOWNLOAD=0; shift;;
        --skip-verify) VERIFY=0; shift;;
        --dry-run) DRY=1; shift;;
        --yes|-y) YES=1; shift;;
        --force) FORCE=1; shift;;
        -h|--help) sed -n "2,/^set -euo/p" "$0" | sed "$ d"; exit 0;;
        *) echo "unknown option: $1" >&2; exit 2;;
    esac
done
HF=https://huggingface.co
case "$MODEL_KEY" in
    2b) FILE=Ternary-Bonsai-2-2B-PTQ1_0.gguf; REPO=prism-ml/Ternary-Bonsai-2-2B-gguf; REF=kindi/reference.json
        SHA=36061ad406df8a4903a6db005be350c50fabfaf717f9ef0acf4b76adcd9929fa; SIZE=429183456; MODEL_NAME=bonsai2-2b; PORT_DEFAULT=8118 ;;
    4b) FILE=Ternary-Bonsai-2-4B-PTQ1_0.gguf; REPO=prism-ml/Ternary-Bonsai-2-4B-gguf; REF=kindi/reference-4b.json
        SHA=56711263ec9a9ffeaa74a3a0e58dece8127cf9268404746c721113ca76994d60; SIZE=949549920; MODEL_NAME=bonsai2-4b; PORT_DEFAULT=8119 ;;
    *) echo "--model: 2b or 4b" >&2; exit 2 ;;
esac
URL=$HF/$REPO/resolve/main/$FILE
[ -n "$DIR" ] || DIR=$HOME/.kindi/vulkan-$MODEL_KEY
[ -n "$PORT" ] || PORT=$PORT_DEFAULT
[ -n "$NAME" ] || NAME=kindi-vulkan-$MODEL_KEY
say() { echo "[kindi vulkan] $*"; }
. "$HERE/tools/native_cmd.sh"   # native_cmd: the kindi command of a native install, ~/.local/bin/<service> (#138)
die() { echo "[kindi vulkan] error: $*" >&2; exit 1; }
run() { if [ $DRY = 1 ]; then echo "+ $*"; else "$@"; fi; }
ask() { [ $YES = 1 ] && return 0; read -r -p "$1 [y/N] " a; [ "$a" = y ] || [ "$a" = Y ]; }

# ---- 1. host
[ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ] || die "this installer is for Linux x86-64 (Windows: docs/VULKAN.md)"
PYBIN=${PYTHON:-python3}
"$PYBIN" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' || die "python3 3.10 or newer is needed"
"$PYBIN" -c 'import venv, ensurepip' 2>/dev/null || die "python3-venv is missing (Ubuntu and Debian: sudo apt install python3-venv)"
LDC=$(PATH="$PATH:/sbin:/usr/sbin" ldconfig -p 2>/dev/null || true)
case "$LDC" in *libvulkan.so.1*) ;; *) VKLDR=missing ;; esac
[ "${VKLDR:-}" != missing ] || die "no Vulkan loader (libvulkan.so.1). Ubuntu and Debian: sudo apt install libvulkan1 mesa-vulkan-drivers"
say "model $MODEL_KEY ($FILE), data folder $DIR, port $PORT"
[ $DRY = 1 ] || mkdir -p "$DIR/model"

# ---- 2. Python environment
PY=$DIR/venv/bin/python
if [ ! -x "$PY" ]; then
    run "$PYBIN" -m venv "$DIR/venv"
    run "$PY" -m pip install --quiet --upgrade pip
    run "$PY" -m pip install --quiet numpy vulkan Jinja2 fastapi uvicorn
fi
if [ $DRY = 0 ]; then
    DEVS=$("$PY" -c 'import sys; sys.path.insert(0, sys.argv[1]); from kindi.vk import vkc; print("\n".join("%d %s" % (i, d[0]) for i, d in enumerate(vkc.list_devices())))' "$HERE") || die "no Vulkan device can be opened"
    say "Vulkan devices:"; echo "$DEVS" | sed 's/^/    /'
    echo "$DEVS" | grep -qv -i 'llvmpipe\|lavapipe\|softpipe' || die "only a software Vulkan device is present (install the driver of the card)"
    CHOSEN=$(KINDI_VULKAN_DEVICE="$DEVICE" "$PY" -c 'import sys; sys.path.insert(0, sys.argv[1]); from kindi.vk import vkc
try:
    print("%d %s" % vkc.selected())
except ValueError as e:
    print(e, file=sys.stderr); sys.exit(1)' "$HERE") || die "pick the card with --device N|NAME or KINDI_VULKAN_DEVICE (see the list above)"
    say "using Vulkan device $CHOSEN"
fi

# ---- 3. the model
GGUF=$DIR/model/$FILE
if [ $DOWNLOAD = 1 ] && { [ $DRY = 1 ] || [ ! -f "$GGUF" ] || [ "$(stat -c %s "$GGUF")" != "$SIZE" ]; }; then
    ask "download $FILE ($((SIZE / 1000000)) MB) into $DIR/model?" || die "stopped"
    run curl -fL -C - --retry 5 -o "$GGUF" "$URL"
fi
if [ $DRY = 0 ]; then
    [ -f "$GGUF" ] || die "no model file $GGUF (run again without --skip-download)"
    [ "$(sha256sum "$GGUF" | cut -d' ' -f1)" = "$SHA" ] || die "$GGUF does not match its sha256 ($SHA)"
fi

# ---- 4. pack and gate
DEVARG=(); [ -z "$DEVICE" ] || DEVARG=(--device "$DEVICE")
run env PYTHONPATH="$HERE" "$PY" -m kindi vulkan pack "$GGUF" "$DIR/pack"
if [ $VERIFY = 1 ]; then
    say "the gate: the llama.cpp reference tokens of this file (the first run builds the pipelines)"
    run env PYTHONPATH="$HERE" "$PY" -m kindi vulkan "$GGUF" --ref "$HERE/$REF" "${DEVARG[@]}" --ctx 4096 \
        || die "the gate did not pass: no service is installed"
fi

# ---- 5. the service
SVC_ENV=""
[ -z "$DEVICE" ] || SVC_ENV="$SVC_ENV KINDI_VULKAN_DEVICE=$DEVICE"
CTXARG=(--ctx "${CTX:-4096}")
UNIT=$HOME/.config/systemd/user/$NAME.service
if [ $SERVICE = 1 ]; then
    if [ -f "$UNIT" ] && [ $FORCE = 0 ]; then
        say "$NAME.service exists ($UNIT); it is left as it is (--force replaces it)"
    elif [ $DRY = 1 ]; then
        say "would write $UNIT and start it"
    else
        mkdir -p "$(dirname "$UNIT")" "$DIR/state"
        {
            echo "[Unit]"; echo "Description=Kindi on Vulkan ($FILE)"; echo "After=network.target"; echo
            echo "[Service]"; echo "Environment=PYTHONPATH=$HERE"
            for kv in $SVC_ENV; do echo "Environment=$kv"; done
            echo "ExecStart=$PY -m kindi --pack $DIR/pack --state-dir $DIR/state ${CTXARG[*]} serve --port $PORT"
            echo "Restart=on-failure"; echo; echo "[Install]"; echo "WantedBy=default.target"
        } > "$UNIT"
        systemctl --user daemon-reload && systemctl --user enable --now "$NAME.service"
        say "serving on http://127.0.0.1:$PORT/v1 ; logs: journalctl --user -u $NAME"
    fi
else
    say "no service (--no-service); start the server with:"
    say "  env PYTHONPATH=$HERE $SVC_ENV $PY -m kindi --pack $DIR/pack --state-dir $DIR/state ${CTXARG[*]} serve --port $PORT"
fi
# the kindi command of this install (#138): ~/.local/bin/NAME, a wrapper that runs kindi with the unit's settings
if [ -f "$UNIT" ] || { [ $DRY = 1 ] && [ $SERVICE = 1 ]; }; then native_cmd "$NAME" "$PY" --pack "$DIR/pack" --state-dir "$DIR/state" "${CTXARG[@]}"; fi
