#!/bin/bash
# Kindi on an Intel Arc card: native install (no container). install.sh calls this for --gpu arc, and for an Arc card
# when no NVIDIA or AMD card runs Kindi; it also runs on its own.
#
#   bash tools/install_arc.sh [--model a3b|ornith|inkling|qwen38-27b|qwen4|2b|bonsai25-27b] [--dir DIR] [--port N] [--card renderD128]
#                             [--name kindi-arc-NAME] [--ctx N]
#                             [--no-mtp] [--no-service] [--skip-download] [--skip-verify] [--dry-run] [--yes] [--force]
#
# What it does:
#   1. checks the host (on a card under 32 GB it sets a smaller context, KINDI_CTX, in the service): Linux x86-64, an Intel Arc B-series card (device id 0xe2xx) or an Arc A770 (0x56a0)
#      with a render node that this user can open (the render group), the card memory for the model, python3 3.10 or
#      newer with venv, and the Intel runtime: on Battlemage the Level Zero loader (libze_loader.so.1), the GPU driver
#      (libze_intel_gpu.so.1) and ocloc; on the Arc A770 the OpenCL loader (libOpenCL.so.1) and Intel OpenCL driver.
#      For a missing part it prints the install command for this distribution (Ubuntu 24.04 and Debian: Intel's
#      graphics PPA; Arch and Manjaro: pacman) and, with --yes or a yes at the prompt, runs it;
#   2. a Python environment in DIR/venv with numpy, Jinja2, FastAPI and uvicorn (both Arc paths reach the card with
#      ctypes: no PyTorch, no CuPy);
#   3. downloads the GGUF (resume, sha256 against the value in this script);
#   4. Qwen3.6-35B-A3B only: kindi arc mtp, its MTP head from Qwen's Apache-2.0 release, converted to Q8_0
#      (qwen35moe-mtp-q8.gguf next to the model); Ornith-1.5 and Qwen3.8-27B have their MTP block in the file;
#   5. kindi arc pack (Battlemage: the pack manifest, the weights stay in the GGUF; A770: the 4-trit Bonsai pack),
#      then the gate: kindi verify on the card;
#   6. a systemd user service, kindi-arc-MODEL.service (kindi serve on 127.0.0.1:--port), and starts it.
# --dry-run prints the plan and changes nothing.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
MODEL_KEY=a3b DIR="" PORT="" CARD="" NAME="" CTX="" MTP=1 SERVICE=1 DOWNLOAD=1 VERIFY=1 DRY=0 YES=0 FORCE=0
A770=0
[ "${KINDI_MTP:-1}" = 0 ] && MTP=0
while [ $# -gt 0 ]; do
    case "$1" in
        --model) MODEL_KEY=$2; shift 2;;
        --dir) DIR=$2; shift 2;;
        --port) PORT=$2; shift 2;;
        --card) CARD=$2; shift 2;;
        --name) NAME=$2; shift 2;;
        --ctx) CTX=$2; shift 2;;
        --no-mtp) MTP=0; shift;;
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
    a3b)
        TITLE="Qwen3.6-35B-A3B"; MODEL_NAME=qwen36-35b-a3b; PORT_DEFAULT=8113; NEED_MIB=23000; CTX_UNDER32=32768; CTX_32=65536
        URL=$HF/ggml-org/Qwen3.6-35B-A3B-GGUF/resolve/52f9f9b8052fb9c8b69bba4a95eda0f319ac3d2a/Qwen3.6-35B-A3B-Q4_K_M.gguf
        SHA=f4ffe03c9139e6a905a5d346f77d9fabdd179367c3280dfd005d1e75ca5ed8c8; SIZE=20542732576
        ;;
    ornith)
        TITLE="Ornith-1.5-35B-A3B"; MODEL_NAME=ornith-1.5-35b-a3b; PORT_DEFAULT=8114; NEED_MIB=23000; CTX_UNDER32=32768; CTX_32=65536
        URL=$HF/ornith-ai/Ornith-1.5-35B-A3B-GGUF/resolve/12393612fd4f730ff5aadc23e9b8f9648aa49ceb/Ornith-1.5-35B-Q4_K_M.gguf
        SHA=42739874cc2ccfdb8523b23fbe52e29b2a7555c8176737ca9ca0b5d59859d41f; SIZE=21713463040
        ;;
    inkling)
        TITLE="Inkling-2-Mini"; MODEL_NAME=inkling-2-mini; PORT_DEFAULT=8115; NEED_MIB=20000; CTX_UNDER32=32768; CTX_32=32768
        URL=$HF/unsloth/Inkling-2-Mini-GGUF/resolve/8078d149286eec7193795413b9e0643da6d11fa1/Inkling-2-Mini-UD-Q4_K_M.gguf
        SHA=78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae; SIZE=16610544608
        ;;
    qwen38-27b)
        TITLE="Qwen3.8-27B"; MODEL_NAME=qwen3.8-27b; PORT_DEFAULT=8116; NEED_MIB=24000; CTX_UNDER32=32768; CTX_32=40960
        # (about 17.8 GB fixed and 68 KB per context token: 20.0 GB at 32K on a 24 GB card; gated at 40,960 on the B70)
        URL=$HF/lmstudio-community/Qwen3.8-27B-GGUF/resolve/5a7da681f60570ab5b439a587e912d2e5eddb582/Qwen3.8-27B-Q4_K_M.gguf
        SHA=e00082f779fa385cee8c68a3ec8833a75778cc87272240b942f74e0b8243e520; SIZE=16810714336
        ;;
    2b)
        TITLE="Ternary-Bonsai-2 2B"; MODEL_NAME=bonsai2-2b; PORT_DEFAULT=8118; NEED_MIB=2000; CTX_UNDER32=8192; CTX_32=8192
        URL=$HF/prism-ml/Ternary-Bonsai-2-2B-gguf/resolve/main/Ternary-Bonsai-2-2B-PTQ1_0.gguf
        SHA=36061ad406df8a4903a6db005be350c50fabfaf717f9ef0acf4b76adcd9929fa; SIZE=429183456
        MTP=0
        ;;
    bonsai25-27b)
        TITLE="Ternary-Bonsai-2.5 27B"; MODEL_NAME=bonsai2.5-27b; PORT_DEFAULT=8119; NEED_MIB=10000; CTX_UNDER32=8192; CTX_32=8192
        URL=$HF/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/resolve/main/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf
        SHA=929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe; SIZE=5993834848
        MTP=0
        ;;
    qwen4)
        # Qwen4-35B-A3B (Qwen, Apache-2.0; ggml-org's Q4_K_M in 3 files, kindi/arc/qwen4.py): about 21.8 GB on the card
        # (the 11.5 GB n-gram table and the token rows stay in the file, read per call); no MTP head in this release.
        # QWEN4_GATED: 1 once kindi verify has passed on a B70 with this engine (see 1.0.0/arc/QWEN4-ARC.md); until then
        # the model installs only with KINDI_ARC_UNTESTED=1
        QWEN4_GATED=1
        TITLE="Qwen4-35B-A3B"; MODEL_NAME=qwen4-35b-a3b; PORT_DEFAULT=8117; NEED_MIB=23500; CTX_UNDER32=32768; CTX_32=65536
        REPO=$HF/ggml-org/Qwen4-35B-A3B-GGUF/resolve/06c1bf24df22f0045948928730f4ac8169a81f30
        URL=$REPO/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
        SHA=3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c; SIZE=10948032
        EXTRA_URLS=("$REPO/Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf" "$REPO/Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf")
        EXTRA_SHAS=(5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634
                    70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7)
        EXTRA_SIZES=(27989660224 4897230240)
        MTP=0
        if [ "$QWEN4_GATED" != 1 ] && [ "${KINDI_ARC_UNTESTED:-0}" != 1 ]; then
            echo "Qwen4-35B-A3B on the Arc engine has not passed its card gate in this version (KINDI_ARC_UNTESTED=1 installs it anyway)" >&2
            exit 2
        fi
        ;;
    *) echo "unknown model: $MODEL_KEY (a3b, ornith, inkling, qwen38-27b, qwen4, 2b or bonsai25-27b)" >&2; exit 2;;
esac
EXTRA_URLS=("${EXTRA_URLS[@]+"${EXTRA_URLS[@]}"}"); EXTRA_SHAS=("${EXTRA_SHAS[@]+"${EXTRA_SHAS[@]}"}")
EXTRA_SIZES=("${EXTRA_SIZES[@]+"${EXTRA_SIZES[@]}"}")
SVC_NAME=${NAME:-kindi-arc-$MODEL_KEY}
case "$SVC_NAME" in kindi-arc-*) ;; *) echo "--name must start with kindi-arc- (it names the systemd unit)" >&2; exit 2;; esac
[ -n "$DIR" ] || DIR=$HOME/.kindi/arc-$MODEL_KEY
[ -n "$PORT" ] || PORT=$PORT_DEFAULT
GGUF=$DIR/model/$(basename "$URL")
say() { echo "$SVC_NAME: $*"; }
. "$HERE/tools/unit_env.sh"   # unit_env_add: settings a newer Kindi adds to an existing unit (#112)
die() { echo "$SVC_NAME: ERROR: $*" >&2; exit 1; }
run() { if [ $DRY = 1 ]; then echo "  [dry-run] $*"; else "$@"; fi; }
ask() {   # ask QUESTION -> 0 for yes
    [ $YES = 1 ] && { say "$1 yes (--yes)"; return 0; }
    [ $DRY = 1 ] && { say "$1 (dry run: no)"; return 1; }
    local a=""
    if [ -r /dev/tty ]; then read -r -p "$SVC_NAME: $1 [y/N] " a < /dev/tty || true; fi
    [ "$a" = y ] || [ "$a" = Y ] || [ "$a" = yes ]
}
SUDO=""; [ "$(id -u)" = 0 ] || SUDO=sudo

# ---- 1. the host
[ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ] || die "Linux x86-64 only"
# the card: an Intel render node with a Battlemage (0xe2xx) or Arc A770 (0x56a0) device id (kindi/cards.py has the same rule)
RENDER="" DID="" VRAM_MIB=""
for d in /sys/class/drm/renderD*; do
    [ -e "$d" ] || continue
    [ "$(cat "$d/device/vendor" 2>/dev/null)" = 0x8086 ] || continue
    did=$(cat "$d/device/device" 2>/dev/null)
    case "$did" in 0xe2??|0x56a0) ;; *) continue;; esac
    if [ -z "$CARD" ] || [ "$CARD" = "$(basename "$d")" ]; then RENDER=$(basename "$d"); DID=$did; break; fi
done
[ -n "$RENDER" ] || [ "${FAKE_ARC:-}" = "" ] || { RENDER=renderD128; DID=$FAKE_ARC; }   # dry-run tests in a container
[ -n "$RENDER" ] || die "no Intel Arc B-series (0xe2xx) or Arc A770 (0x56a0) card here$([ -n "$CARD" ] && echo " as $CARD")"
case "$DID" in
    0xe20b) CARDNAME="Arc B580 (BMG-G21)"; VRAM_MIB=12288;; 0xe20c) CARDNAME="Arc B570 (BMG-G21)"; VRAM_MIB=10240;;
    0xe211) CARDNAME="Arc Pro B60 (BMG-G21)"; VRAM_MIB=24576;; 0xe212) CARDNAME="Arc Pro B50"; VRAM_MIB=16384;;
    0xe223) CARDNAME="Arc Pro B70 (BMG-G31)"; VRAM_MIB=32768;;
    0x56a0) CARDNAME="Arc A770 (ACM-G10)"; VRAM_MIB=16384; A770=1;;
    *) CARDNAME="Intel GPU $DID";;
esac
if [ "$A770" = 1 ]; then
    export KINDI_ARC_A770=1
    case "$MODEL_KEY" in 2b|bonsai25-27b) ;; *) die "the Arc A770 path is measured for --model 2b or bonsai25-27b (not $MODEL_KEY)" ;; esac
else
    [ "$MODEL_KEY" != 2b ] && [ "$MODEL_KEY" != bonsai25-27b ] || die "--model $MODEL_KEY is for the Arc A770 (Alchemist); Battlemage runs a3b, ornith, inkling, qwen38-27b or qwen4"
fi
say "card: $CARDNAME ($DID, /dev/dri/$RENDER): $([ "$DID" = 0xe223 ] || [ "$DID" = 0x56a0 ] && echo tested || echo "kernel builds provided, untested")"
if [ -n "$VRAM_MIB" ] && [ "$VRAM_MIB" -lt "$NEED_MIB" ]; then
    die "$TITLE needs about $((NEED_MIB / 1024)) GB of card memory; the $CARDNAME has $((VRAM_MIB / 1024)) GB"
fi
ARC_CTX=$CTX                # --ctx wins; else the size that fits this card (the engine reserves it all at load)
if [ -z "$ARC_CTX" ] && [ -n "$VRAM_MIB" ] && [ "$VRAM_MIB" -lt 32768 ]; then ARC_CTX=${CTX_UNDER32:-}
elif [ -z "$ARC_CTX" ]; then ARC_CTX=${CTX_32:-}; fi
[ -z "$ARC_CTX" ] || say "context: $ARC_CTX tokens on this card (KINDI_CTX in the service$([ -n "$CTX" ] && echo ", from --ctx"))"
if [ -e "/dev/dri/$RENDER" ] && ! { [ -r "/dev/dri/$RENDER" ] && [ -w "/dev/dri/$RENDER" ]; }; then
    msg="this user cannot open /dev/dri/$RENDER: add it to the render group (sudo usermod -aG render ${USER:-$(id -un)}), log in again, and run this again"
    [ $DRY = 1 ] && say "[dry-run] warning: $msg" || die "$msg"
fi
OS_ID=$(. /etc/os-release 2>/dev/null && echo "${ID:-unknown} ${ID_LIKE:-}") || OS_ID=unknown
case " $OS_ID " in
    *" arch "*|*" manjaro "*|*" endeavouros "*)
        PKG_ZE="pacman -Syu --needed --noconfirm level-zero-loader intel-compute-runtime"
        PKG_CL="$PKG_ZE"
        PKG_PY="pacman -Syu --needed --noconfirm python"; PKG_CURL="pacman -Syu --needed --noconfirm curl";;
    *" ubuntu "*|*" debian "*)
        # Ubuntu 24.04's own runtime (23.43) predates Battlemage: Intel's graphics PPA has the current one
        PKG_ZE="apt-get update && apt-get install -y software-properties-common && add-apt-repository -y ppa:kobuk-team/intel-graphics && apt-get update && apt-get install -y libze1 libze-intel-gpu1 intel-ocloc"
        PKG_CL="$PKG_ZE && apt-get install -y intel-opencl-icd ocl-icd-libopencl1"
        PKG_PY="apt-get update && apt-get install -y python3 python3-venv"; PKG_CURL="apt-get update && apt-get install -y curl ca-certificates";;
    *) PKG_ZE=""; PKG_CL=""; PKG_PY=""; PKG_CURL="";;
esac
have_lib() { ldconfig -p 2>/dev/null | grep -q "$1" || [ -e "/usr/lib/$1" ] || [ -e "/usr/lib/x86_64-linux-gnu/$1" ]; }
need_install() {   # WHAT CMD
    if [ -z "$2" ]; then die "$1 is missing; install it with your distribution's packages (Intel compute runtime 25.x or newer)"; fi
    say "$1 is missing; the command for this system: sudo sh -c '$2'"
    if [ $DRY = 1 ]; then say "[dry-run] would offer to run it; the plan goes on as if it were installed"; return 0; fi
    ask "run it now (needs sudo)?" || die "install $1 (the command above), then run this again"
    run $SUDO sh -c "$2"
}
python_ok() { command -v python3 >/dev/null && python3 -c 'import sys, venv, ensurepip; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; }
python_ok || need_install "python3 (3.10 or newer, with venv)" "$PKG_PY"
python_ok || [ $DRY = 1 ] || die "python3 3.10 or newer with venv is still missing"
command -v curl >/dev/null || need_install "curl" "$PKG_CURL"
command -v curl >/dev/null || [ $DRY = 1 ] || die "curl is still missing"
# the kernels: the release's prebuilt binaries (kindi-arc-bin-VERSION.tar.gz, sha256 checked), else ocloc builds them.
# The Arc A770 path compiles its OpenCL kernels at load time with the installed OpenCL driver, so it skips both.
VERSION=$(sed -n 's/^VERSION = "\(.*\)"/\1/p' "$HERE/kindi/__init__.py" | head -1)
BIN_URL=${KINDI_ARC_BIN_URL:-https://github.com/ahtx/kindi/releases/download/v$VERSION/kindi-arc-bin-$VERSION.tar.gz}
ARC_BIN=$HOME/.local/share/kindi/arc-bin/$VERSION
if [ "$A770" = 1 ]; then
    say "kernels: OpenCL, compiled by the Intel OpenCL driver on first load (no ocloc, no prebuilt binaries)"
elif [ ! -f "$ARC_BIN/.sha256-ok" ] && [ $DRY = 0 ]; then
    tmp=$(mktemp -d)
    if curl -fsSL --retry 3 -o "$tmp/bin.tgz" "$BIN_URL" && curl -fsSL --retry 3 -o "$tmp/bin.sha256" "$BIN_URL.sha256" \
            && [ "$(sha256sum "$tmp/bin.tgz" | cut -d' ' -f1)" = "$(cut -d' ' -f1 "$tmp/bin.sha256")" ]; then
        mkdir -p "$ARC_BIN" && tar -xzf "$tmp/bin.tgz" -C "$ARC_BIN" && touch "$ARC_BIN/.sha256-ok"
        say "kernels: the prebuilt binaries of Kindi $VERSION in $ARC_BIN"
    else
        say "kernels: no prebuilt binaries for Kindi $VERSION ($BIN_URL); ocloc builds them on the first start"
    fi
    rm -rf "$tmp"
fi
[ $DRY = 0 ] || [ "$A770" = 1 ] || say "[dry-run] kernels: $BIN_URL (sha256) into $ARC_BIN, or ocloc"
NEED_OCLOC=1; [ -f "$ARC_BIN/.sha256-ok" ] && NEED_OCLOC=0
ls "$HERE"/kindi/arc/bin/bmg-*/*.bin >/dev/null 2>&1 && NEED_OCLOC=0   # binaries shipped inside the source (kindi/arc/bin)
ze_ok() { have_lib libze_loader.so.1 && have_lib libze_intel_gpu.so.1 && { [ $NEED_OCLOC = 0 ] || command -v ocloc >/dev/null; }; }
cl_ok() { have_lib libOpenCL.so.1 && { have_lib libigdrcl.so || [ -e /usr/lib/x86_64-linux-gnu/intel-opencl/libigdrcl.so ] || [ -e /etc/OpenCL/vendors/intel.icd ]; }; }
if [ "$A770" = 1 ]; then
    if ! cl_ok; then
        need_install "the Intel OpenCL runtime (OpenCL loader and Intel OpenCL driver)" "$PKG_CL"
        cl_ok || [ $DRY = 1 ] || die "the OpenCL loader or Intel OpenCL driver is still missing"
    fi
else
    if ! ze_ok; then
        need_install "the Intel compute runtime (Level Zero loader, GPU driver$([ $NEED_OCLOC = 1 ] && echo ", ocloc"))" "$PKG_ZE"
        ze_ok || [ $DRY = 1 ] || die "the Level Zero loader, libze_intel_gpu$([ $NEED_OCLOC = 1 ] && echo " or ocloc") is still missing"
    fi
fi
KV=$(uname -r | awk -F. '{print $1 * 100 + $2}')
[ "$A770" = 1 ] || [ "${KV:-0}" -ge 611 ] || say "warning: Linux $(uname -r): Battlemage cards need Linux 6.11 or newer with the xe driver (Ubuntu 24.04: sudo apt-get install linux-generic-hwe-24.04, then reboot)"
RAM_GB=$(awk '/MemTotal/ {printf "%d", $2 / 1048576}' /proc/meminfo)
mkdir -p "$DIR/model" 2>/dev/null || true
FREE_GB=$(df -BG --output=avail "$DIR" 2>/dev/null | tail -1 | tr -dc 0-9)
TOTAL=$SIZE; for z in "${EXTRA_SIZES[@]+"${EXTRA_SIZES[@]}"}"; do TOTAL=$((TOTAL + z)); done
NEED_GB=$((TOTAL / 1000000000 + 3))
# the A770 keeps the GGUF and writes a separate 4-trit pack about the same size
[ "$A770" != 1 ] || NEED_GB=$((TOTAL / 1000000000 * 2 + 3))
[ "$MODEL_KEY" != a3b ] || [ $MTP = 0 ] || NEED_GB=$((NEED_GB + 3))   # the MTP head: 1.7 GB fetched, 0.9 GB kept
AVAIL_GB=$(awk '/MemAvailable/ {printf "%d", $2 / 1048576}' /proc/meminfo)
say "RAM ${RAM_GB} GB (${AVAIL_GB} GB available); ${DIR}: ${FREE_GB:-?} GB free"
[ "$AVAIL_GB" -ge 16 ] || say "warning: loading repacks the weights through host memory; 16 GB of free RAM or more is recommended"
[ $DOWNLOAD = 0 ] || [ -f "$GGUF.sha256-ok" ] || [ "${FREE_GB:-0}" -ge $NEED_GB ] || die "need about ${NEED_GB} GB free in ${DIR}, have ${FREE_GB:-?} GB"

# ---- 2. the Python environment
VENV=$DIR/venv
# what kindi serve imports, at the versions of the ROCm images (docker/Dockerfile.rocm); FastAPI brings Starlette and
# pydantic
SERVE_DEPS=("numpy<3" "fastapi==0.115.6" "uvicorn==0.32.1" "Jinja2==3.1.4" "MarkupSafe==3.0.2")
if [ ! -x "$VENV/bin/python" ] || [ $FORCE = 1 ]; then
    run python3 -m venv "$VENV"
    run env -u PYTHONPATH -u PYTHONHOME "$VENV/bin/pip" install -q --upgrade pip
    run env -u PYTHONPATH -u PYTHONHOME "$VENV/bin/pip" install -q "${SERVE_DEPS[@]}"
fi
PY=$VENV/bin/python
# the server must load in this environment (an environment from an earlier or partial run may lack packages)
# (kindi.server imports FastAPI and uvicorn only when the server starts, so they are imported here too)
# (an inherited PYTHONPATH is dropped: the service has PYTHONPATH = the Kindi source only)
serve_ok() { env -u PYTHONHOME PYTHONPATH="$HERE" "$PY" -c 'import kindi.server, fastapi, uvicorn, jinja2, numpy' 2>/dev/null; }
if [ $DRY = 0 ] && ! serve_ok; then
    say "kindi.server does not load in $VENV; installing what it needs"
    run env -u PYTHONPATH -u PYTHONHOME "$VENV/bin/pip" install -q "${SERVE_DEPS[@]}"
    serve_ok || { env -u PYTHONHOME PYTHONPATH="$HERE" "$PY" -c 'import kindi.server, fastapi, uvicorn, jinja2, numpy' 2>&1 | tail -3; die "kindi.server still does not load in $VENV (see above)"; }
fi
[ $DRY = 1 ] || say "kindi.server loads in $VENV"

# ---- 3. the model, with its sha256
if [ $DOWNLOAD = 1 ]; then
    if [ -f "$GGUF.sha256-ok" ] && [ "$(stat -c %s "$GGUF" 2>/dev/null || echo 0)" = "$SIZE" ]; then
        say "ok   $(basename "$GGUF") (checked before)"
    else
        if [ $YES = 0 ] && [ $DRY = 0 ]; then
            ask "download $(basename "$GGUF")$([ ${#EXTRA_URLS[@]} -gt 0 ] && echo " and ${#EXTRA_URLS[@]} more files") ($((TOTAL / 1000000000)) GB) into ${DIR}/model?" || die "stopped"
        fi
        run curl -fL --retry 10 --retry-delay 5 -C - -o "$GGUF.part" "$URL"
        if [ $DRY = 0 ]; then
            say "checking the sha256 of $(basename "$GGUF") ..."
            [ "$(sha256sum "$GGUF.part" | cut -d' ' -f1)" = "$SHA" ] || die "sha256 mismatch: $GGUF.part (delete it and run again)"
            mv "$GGUF.part" "$GGUF"; touch "$GGUF.sha256-ok"
        fi
    fi
fi

# the other files of a split GGUF (Qwen4-35B-A3B), each with its sha256
for i in "${!EXTRA_URLS[@]}"; do
    [ $DOWNLOAD = 1 ] || break
    f=$DIR/model/$(basename "${EXTRA_URLS[$i]}")
    if [ -f "$f.sha256-ok" ] && [ "$(stat -c %s "$f" 2>/dev/null || echo 0)" = "${EXTRA_SIZES[$i]}" ]; then
        say "ok   $(basename "$f") (checked before)"; continue
    fi
    run curl -fL --retry 10 --retry-delay 5 -C - -o "$f.part" "${EXTRA_URLS[$i]}"
    if [ $DRY = 0 ]; then
        say "checking the sha256 of $(basename "$f") ..."
        [ "$(sha256sum "$f.part" | cut -d' ' -f1)" = "${EXTRA_SHAS[$i]}" ] || die "sha256 mismatch: $f.part (delete it and run again)"
        mv "$f.part" "$f"; touch "$f.sha256-ok"
    fi
done

[ -f "$GGUF" ] || [ $DRY = 1 ] || die "no model file $GGUF (run again without --skip-download)"

# an existing GGUF still needs room for the A770 pack (2B or 27B)
if [ "$A770" = 1 ] && { [ ! -f "$DIR/pack/kindi_pack.json" ] || [ $FORCE = 1 ]; } \
        && { [ $DOWNLOAD = 0 ] || [ -f "$GGUF.sha256-ok" ]; }; then
    PACK_GB=$((TOTAL / 1000000000 + 3))
    FREE_NOW=$(df -BG --output=avail "$DIR" 2>/dev/null | tail -1 | tr -dc 0-9)
    [ "${FREE_NOW:-0}" -ge "$PACK_GB" ] || die "need about ${PACK_GB} GB free in ${DIR} for the A770 pack, have ${FREE_NOW:-?} GB"
fi

# ---- 4. the A3B MTP head (Qwen's release, Apache-2.0, at a fixed revision; converted to Q8_0 next to the model)
if [ "$MODEL_KEY" = a3b ] && [ $MTP = 1 ] && [ ! -f "$DIR/model/qwen35moe-mtp-q8.gguf" ]; then
    say "the MTP head: 19 tensors (1.7 GB) from Qwen/Qwen3.6-35B-A3B (Apache-2.0), converted to Q8_0 next to the model"
    run env PYTHONPATH="$HERE" "$PY" -m kindi arc mtp "$GGUF"
fi

# ---- 5. the pack and the gate
if [ ! -f "$DIR/pack/kindi_pack.json" ] || [ $FORCE = 1 ]; then
    PACK_CMD=(env PYTHONPATH="$HERE")
    [ "$A770" = 1 ] && PACK_CMD+=(KINDI_ARC_A770=1)
    run "${PACK_CMD[@]}" "$PY" -m kindi arc pack "$GGUF" "$DIR/pack"
fi
SVC_ENV="KINDI_PACK=$DIR/pack KINDI_STATE_DIR=$DIR/state KINDI_ARC_CACHE=$DIR/kernels PYTHONUNBUFFERED=1"   # the model id: from the pack
[ "$A770" = 1 ] || [ ! -f "$ARC_BIN/.sha256-ok" ] || SVC_ENV="$SVC_ENV KINDI_ARC_BIN=$ARC_BIN"
[ -z "$ARC_CTX" ] || SVC_ENV="$SVC_ENV KINDI_CTX=$ARC_CTX"
# the reply limit when a request sets no max_tokens (#112): the server default is 1,024 tokens, which ends a long
# reasoning reply before its answer; the container profiles of install.sh set 65,536 (the server keeps it within the context)
SVC_ENV="$SVC_ENV KINDI_MAX_TOKENS=${KINDI_MAX_TOKENS:-65536}"
[ "$A770" = 1 ] || [ $MTP = 1 ] || SVC_ENV="$SVC_ENV KINDI_ARC_MTP=0"
if [ $VERIFY = 1 ]; then
    say "the gate: kindi verify on the card (the first run compiles the kernels$([ "$A770" = 1 ] && echo " with the Intel OpenCL driver" || echo " with ocloc"): minutes)"
    run env $SVC_ENV PYTHONPATH="$HERE" "$PY" -m kindi verify || die "kindi verify did not pass: no service is installed"
fi

# ---- 6. the service
UNIT=$HOME/.config/systemd/user/$SVC_NAME.service
if [ $SERVICE = 1 ] && [ -f "$UNIT" ] && [ $FORCE = 0 ]; then
    say "a $SVC_NAME.service exists already ($UNIT); it is left as it is (use --force to replace it)"
    SERVICE=0
    # an upgrade: the reply limit added when the unit has none (#112); a value set there stays
    unit_env_add "$UNIT" KINDI_MAX_TOKENS "${KINDI_MAX_TOKENS:-65536}" "$SVC_NAME"
fi
if [ $SERVICE = 1 ]; then
    if ! { command -v systemctl >/dev/null && systemctl --user show-environment >/dev/null 2>&1; }; then
        msg="no systemd user session; start the server yourself: env $SVC_ENV PYTHONPATH=$HERE $PY -m kindi serve --port $PORT"
        [ $DRY = 1 ] && { say "[dry-run] $msg"; say "done"; exit 0; }
        die "$msg"
    fi
    say "writing $UNIT (port $PORT)"
    if [ $DRY = 0 ]; then
        mkdir -p "$(dirname "$UNIT")"
        cat > "$UNIT" <<EOF
[Unit]
Description=Kindi $TITLE on the Intel Arc$([ "$A770" = 1 ] && echo " A770" || echo "") engine (OpenAI API on 127.0.0.1:$PORT)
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
    say "started; the first start compiles the kernels and reads the model (minutes). check: curl -s 127.0.0.1:$PORT/health"
    say "to keep it running after you log out: sudo loginctl enable-linger ${USER:-$(id -un)}"
fi
if [ $SERVICE = 0 ]; then
    say "no service (--no-service); start the server with:"
    echo "  env $SVC_ENV PYTHONPATH=$HERE $PY -m kindi serve --host 127.0.0.1 --port $PORT"
fi
say "done"
