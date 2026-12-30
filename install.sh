#!/usr/bin/env bash
# Kindi installer: one command from a bare Linux machine to a verified, running Kindi server.
#
#   curl -fsSL https://amirhusain.com/kindi/install.sh | bash             # install (or upgrade / repair)
#   curl -fsSL https://amirhusain.com/kindi/install.sh | bash -s -- --dry-run
#   bash install.sh --uninstall [--purge]
#
# What it does, in order (every step prints what it is about to do and why):
#   1. checks the machine: Linux x86-64, RAM, disk, every NVIDIA and AMD GPU (or none: the CPU engine);
#   2. checks Docker and GPU access: the NVIDIA container toolkit, or the AMD compute driver (/dev/kfd); offers to
#      install what is missing (sudo only for that). AMD GPUs need no ROCm on the host: ROCm is in the image;
#   3. lists every setup that Kindi supports on this machine, the recommended one first, and asks which one
#      (--auto takes the recommended one without a question);
#   4. builds the Kindi image from the release source (CUDA, or ROCm for AMD GPUs);
#   5. downloads the model GGUF from Prism ML on Hugging Face and checks its sha256;
#   6. converts it (kindi convert) and checks the output against llama.cpp's reference (kindi verify);
#   7. starts the server as a service (Docker, restart unless-stopped) on 127.0.0.1 and prints how to use it.
# Run it again to upgrade or repair; the downloads and the converted model are kept. It never asks for or stores a
# password or a key. Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only.
# The whole script is one { ... } block, so bash reads all of it before it runs any of it. With curl ... | bash,
# an exit before the end would otherwise leave curl writing into a closed pipe ("curl: Failed writing body").
{
set -euo pipefail

KINDI_VERSION="1.3.6"
# the image tag (kindi:TAG); KINDI_IMAGE_TAG sets another one, so a test install never replaces an image that other
# containers on the machine use
IMAGE_TAG="${KINDI_IMAGE_TAG:-$KINDI_VERSION}"
SOURCE_URL="https://github.com/ahtx/kindi/archive/refs/tags/v${KINDI_VERSION}.tar.gz"
HF="https://huggingface.co/prism-ml"
# model: GGUF file, sha256 (= the Hugging Face file hash), size in bytes
declare -A GGUF SHA SIZE
GGUF[2b]="Ternary-Bonsai-2-2B-PTQ1_0.gguf";  SHA[2b]="36061ad406df8a4903a6db005be350c50fabfaf717f9ef0acf4b76adcd9929fa"; SIZE[2b]=429183456
GGUF[4b]="Ternary-Bonsai-2-4B-PTQ1_0.gguf";  SHA[4b]="56711263ec9a9ffeaa74a3a0e58dece8127cf9268404746c721113ca76994d60"; SIZE[4b]=949549920
GGUF[9b]="Ternary-Bonsai-2-9B-PTQ1_0.gguf";  SHA[9b]="3561df7ac7d26a71ffa991ac2db740b10841c3a350aa2676ccd3ff5d428b4e8b"; SIZE[9b]=1997486976
GGUF[27b]="Ternary-Bonsai-2-27B-PTQ1_0.gguf"; SHA[27b]="53107f530aa52eb00912263ab1ee29bd199261c87cd7b4ad4ca1318c1fe33ee3"; SIZE[27b]=5946648928
# Ternary-Bonsai-2.5 27B (the same engines as the 27B; pinned file hash, issue #91)
GGUF[bonsai25-27b]="Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"; SHA[bonsai25-27b]="929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe"; SIZE[bonsai25-27b]=5993834848
# NVIDIA Nemotron 3.5 Bolt E4B (Gemma 4), from unsloth's GGUF repository
GGUF[nemotron]="NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q3_K_XL.gguf"; SHA[nemotron]="3f8032b9d2c18536c4ac51b97959a563cc27434de99823640c98147edc62ce9b"; SIZE[nemotron]=4219133120
declare -A URL SHARDS
for p in 2b 4b 9b 27b; do URL[$p]="$HF/Ternary-Bonsai-2-${p^^}-gguf/resolve/main/${GGUF[$p]}"; done
URL[bonsai25-27b]="$HF/Ternary-Bonsai-2.5-27B-GGUF/resolve/main/${GGUF[bonsai25-27b]}"
URL[nemotron]="https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF/resolve/main/${GGUF[nemotron]}"
# Nemotron 3.5 Lightning 30B-A3B, Nota AI's ternary version (GGUF by boro64; licence OpenMDW 1.1): the Lightning
# MoE engine. A 10 GB card holds all of it; on 6 to 8 GB cards the least used experts stay in host memory.
GGUF[lightning]="Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF.gguf"; SHA[lightning]="38854de649212dc2761006b75afbc41412e7531f763c3ff965bd31f969bb14f3"; SIZE[lightning]=9472656320
URL[lightning]="https://huggingface.co/boro64/Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF/resolve/main/${GGUF[lightning]}"
# AH-Nanbeige4.3-33B IQ3_XXS (a separate model; the Kindi Nanbeige backend, NVIDIA sm_80 and later)
GGUF[nanbeige]="AH-Nanbeige4.3-33B-IQ3_XXS.gguf"; SHA[nanbeige]="9d4f18e8a22573c94b18a455147e807a8b9d2cd4b30302f2a4639c2db0a6c239"; SIZE[nanbeige]=13108685952
NB_CARD_URL="https://huggingface.co/ahtx/AH-Nanbeige4.3-33B-IQ3_XXS-GGUF"
URL[nanbeige]="${NB_CARD_URL}/resolve/main/${GGUF[nanbeige]}"
# The 1.0 models on AMD GPUs (the kindi-rocm image's HIP engines; kindi convert writes the pack manifest, the weights
# stay in the GGUF): Qwen3.6-35B-A3B and Ornith-1.5-35B-A3B (MoE, all experts on the card), Qwen3.8-27B (dense),
# Inkling-2-Mini. Pinned revisions; the sha256 of each file is its Hugging Face hash.
GGUF[a3b]="Qwen3.6-35B-A3B-Q4_K_M.gguf"; SHA[a3b]="f4ffe03c9139e6a905a5d346f77d9fabdd179367c3280dfd005d1e75ca5ed8c8"; SIZE[a3b]=20542732576
URL[a3b]="https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF/resolve/52f9f9b8052fb9c8b69bba4a95eda0f319ac3d2a/${GGUF[a3b]}"
GGUF[ornith]="Ornith-1.5-35B-Q4_K_M.gguf"; SHA[ornith]="42739874cc2ccfdb8523b23fbe52e29b2a7555c8176737ca9ca0b5d59859d41f"; SIZE[ornith]=21713463040
URL[ornith]="https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-GGUF/resolve/12393612fd4f730ff5aadc23e9b8f9648aa49ceb/${GGUF[ornith]}"
GGUF[qwen38-27b]="Qwen3.8-27B-Q4_K_M.gguf"; SHA[qwen38-27b]="e00082f779fa385cee8c68a3ec8833a75778cc87272240b942f74e0b8243e520"; SIZE[qwen38-27b]=16810714336
URL[qwen38-27b]="https://huggingface.co/lmstudio-community/Qwen3.8-27B-GGUF/resolve/5a7da681f60570ab5b439a587e912d2e5eddb582/${GGUF[qwen38-27b]}"
GGUF[inkling]="Inkling-2-Mini-UD-Q4_K_M.gguf"; SHA[inkling]="78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae"; SIZE[inkling]=16610544608
URL[inkling]="https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/8078d149286eec7193795413b9e0643da6d11fa1/${GGUF[inkling]}"
# Qwen4-35B-A3B (ggml-org Q4_K_M, three shards, pinned revision): GGUF[] is the first shard (the engine finds the others
# beside it), SHA[] its sha256, SIZE[] the three shards together; SHARDS[] lists every shard as "file sha256 size".
GGUF[qwen4]="Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"; SHA[qwen4]="3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c"; SIZE[qwen4]=32897838496
URL[qwen4]="https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/06c1bf24df22f0045948928730f4ac8169a81f30/${GGUF[qwen4]}"
SHARDS[qwen4]="Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf 3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c 10948032
Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf 5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634 27989660224
Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf 70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7 4897230240"
# Qwen4-35B-A3B-TableFree (wolledotai, Apache-2.0; no n-gram table): one Q3_K_XL file, pinned revision
GGUF[qwen4tf]="wolle-one-checkpoint-Q3_K_XL.gguf"; SHA[qwen4tf]="840186e806863f2d87a79c09ab6dba44976e35d8f3bc1677cb15e3a72d4b3be6"; SIZE[qwen4tf]=15521959520
URL[qwen4tf]="https://huggingface.co/wolledotai/Qwen4-35B-A3B-TableFree-GGUF/resolve/eb9b58ebcd470dff29609f9ceb03e8318c58e40d/${GGUF[qwen4tf]}"
# MTP head for the 2B (docs/MTP.md, tensor-core cards only).
# The files are on Hugging Face (https://huggingface.co/ahtx/kindi-mtp-heads); KINDI_MTP_URL overrides the location.
MTP_URL="${KINDI_MTP_URL:-https://huggingface.co/ahtx/kindi-mtp-heads/resolve/main}"
MTPF="kindi-mtp-2b-v1.npz"; MTPSHA="1b5c0c790a594af368c3646370c527c319cdb3bb0592dd3e523e752f721a5520"; MTPSIZE=60960552
mtp_ready() { [ -f "$DIR/mtp/$MTPF" ] && [ -f "$DIR/mtp/$MTPF.sha256-ok" ]; }
# The DSpine block drafter of the 27B on tensor-core cards (Tencent, Apache-2.0: https://huggingface.co/tencent/Qwen3.8-27B-DSpine-b16),
# pinned to a revision and sha256; KINDI_DSPINE_URL overrides the location, --no-dspine leaves it out (docs/DSPINE.md)
DSP_URL="${KINDI_DSPINE_URL:-https://huggingface.co/tencent/Qwen3.8-27B-DSpine-b16/resolve/5f54174d301dbca65d9aa4448dc47e56732d9a12}"
DSPF=(config.json LICENSE model.safetensors)
DSPSHA=(c2aa9e3ff22766ea7df0fa5b5f5f7d2035ae722671c6b7eb58b65578705e6815 bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a
        ac90f1df842ea66b23e4224f3e86624add547526f689ffe9e9c6b7a5937116b1)
DSPSIZE=4051845726                                   # the three files
dspine_ready() { [ "${NO_DSPINE:-0}" = 0 ] && [ -f "$DIR/dspine/model.safetensors.sha256-ok" ] && [ -f "$DIR/dspine/config.json" ]; }
# The DSpark draft head of Inkling-2-Mini (Thinking Machines' MTP head in Q8_0, unsloth's GGUF at the model's pinned
# revision; the file Kindi's drafting was gated with). Saved beside the model, where the Inkling server finds it; NVIDIA
# cards only. --no-dspark leaves it out (Inkling then drafts from the suffix index alone).
DSKF="dspark-Inkling-2-Mini-Q8_0.gguf"
DSK_URL="https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/8078d149286eec7193795413b9e0643da6d11fa1/dspark-Inkling-2-Mini-Q8_0_Old.gguf"
DSKSHA="2ec78510da837e8fc3be54a14757a0c5fbd2d8d9e85a0d92853fafdf674f3773"; DSKSIZE=402278560
dspark_ready() { [ -f "$DIR/models/$DSKF" ] && [ -f "$DIR/models/$DSKF.sha256-ok" ]; }
# The DFlash 2 block drafter of Inkling-2-Mini (inco.ai, Apache-2.0: https://huggingface.co/incoai/Inkling-2-Mini-DFlash2),
# pinned to a commit, sha256 and size; fetched for NVIDIA cards of 24 GB or more (--dflash: smaller cards too; --no-dflash:
# never). Saved in models/dflash2, where
# the Inkling server finds it; the context plan uses it when it keeps 16K tokens of context, else DSpark.
DF2_URL="https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/resolve/4f9088ea66c21f2b99ed657d1941c306b03e84d2"
DF2F=(config.json model.safetensors)
DF2SHA=(d094e435eb939e01fca6297f637c5af35e3da4b552f8e1ab0a181cd278a1cefa 217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee)
DF2SIZE=(1311 989975616)
dflash_ready() { [ -f "$DIR/models/dflash2/model.safetensors.sha256-ok" ] && [ -f "$DIR/models/dflash2/config.json.sha256-ok" ]; }

DIR="${KINDI_HOME:-$HOME/.kindi}"
PORT=8093
NAME=kindi
MODEL=auto
CTX=auto
GPU=auto
SOURCE=""
DRY=0
YES=0
MODE=install
PURGE=0
THREADS=""
MEMORY=""
AUTO=0            # --auto: take the recommended setup and answer yes (never for kernel changes)
CHOICE=""         # --config N: setup N of the list
LAN=0             # --lan: serve the local network (0.0.0.0), with an API key
APIKEY=""         # --api-key K: the key clients must send; "none" = no key (not recommended with --lan)
BRIDGE=ask        # Kindi Bridge (optional): ask | yes (--with-bridge) | no (--no-bridge); --yes/--auto alone never adds it
BRIDGE_SOURCE=""  # --bridge-source: a Kindi Bridge folder (default: bridge/ in the Kindi source)
PLACE=()          # --place MODEL:CARDS ...: the user's own placement (kindi plan, docs/dev/F6-PLACEMENT.md)
PLAN_IN=""        # --plan FILE: install the servers of this plan file
PLAN_MODE=0       # 1: the servers come from a plan (--place or --plan), not from the setup list
ROUTE_PORT=8090   # the front door (kindi route): one OpenAI endpoint for all servers, when there are two or more
PI_VERSION="1.3.0"   # the pi coding agent that Bridge is tested with

usage() {
  cat <<EOF
Kindi ${KINDI_VERSION} installer

  install.sh [options]          install, upgrade or repair Kindi
  install.sh --uninstall        remove the Kindi service and image (keeps the models in ${DIR})
  install.sh --uninstall --purge   also remove ${DIR}

Options:
  --dry-run        print every step and command, change nothing
  --runtime R      container runtime: docker, podman or auto (default: docker; podman when there is no Docker)
  --no-dspine      the 27B on tensor-core cards drafts with the 2B, not Tencent's DSpine (4 GB, Apache-2.0)
  --no-dspark      Inkling-2-Mini drafts without its DSpark head (384 MiB; NVIDIA cards)
  --dflash         Inkling-2-Mini: fetch inco.ai's DFlash 2 block drafter (990 MB, Apache-2.0) on NVIDIA cards under
                   24 GB too (on 24 GB and larger cards it is fetched by default)
  --no-dflash      Inkling-2-Mini drafts without DFlash 2 (with DSpark)
  --no-mtp         Flash-Next: leave out the MTP head (the drafter; fetched from Qwen's release and converted here)
  --yes, -y        answer yes to every question (for scripts); takes the recommended setup
  --auto           choose the recommended setup and continue without questions (kernel changes are only
                   described, never made)
  --config N       take setup N of the list that the installer prints (see --dry-run); N,M runs several setups
                   side by side, one server each (for example a 27B on each of two cards); NxK runs setup N on
                   K cards of that kind. Each server gets its own container (kindi, kindi-2, ...) and port.
  --model M        2b | 4b | 9b | 27b | bonsai25-27b | lightning | nemotron | nanbeige | flashnext | a3b | ornith | qwen4 | qwen4tf (default: the recommended
                   model for the card; lightning = Nemotron 3.5 Lightning 30B-A3B, a mixture of experts, on NVIDIA cards with 6 GB
                   or more)
  --ctx N          context length in tokens (default: the profile's; the engine fits it to the free memory)
  --gpu G          N (one NVIDIA card), N,M (two cards), amd or amdN (an AMD card), arc (an Intel Arc B-series card:
                   --model a3b, ornith, inkling or qwen38-27b, a native install), vulkan (experimental: any
                   Vulkan 1.1 card, --model 2b or 4b, a native install), all, or cpu (default: choose)
  --no-pair        with --gpu auto or all, do not offer one model split over two matching cards (two Quadro
                   M4000s or K1200s); each card gets its own server (same as KINDI_NO_PAIR=1)
  --port P         server port on 127.0.0.1 (default ${PORT})
  --lan            also serve the local network (other computers can use Kindi). Off by default. The installer
                   makes an API key (kept in ${DIR}/api-key) that every client must send, unless --api-key none
  --api-key K      the API key clients must send (Authorization: Bearer K); also without --lan
  --dir D          data folder (default ${DIR})
  --name N         container name (default ${NAME})
  --threads N      CPU engine: the number of threads (default: the cores of one socket)
  --memory M       the container memory limit, for example 8g (default: the profile's)
  --source S       Kindi source: a folder or a .tar.gz URL/path (default: the ${KINDI_VERSION} release)
  --with-bridge    also install Kindi Bridge, the terminal workspace for agents on Kindi (optional; the installer
                   asks when it has a terminal)
  --no-bridge      do not ask about Kindi Bridge
  --bridge-source D   install Kindi Bridge from folder D (default: bridge/ in the Kindi source)
  --place P ...    place the servers yourself, one argument per server: MODEL:CARDS[@PORT] (MODEL: 2b 4b 9b 27b
                   nemotron lightning nanbeige dsv41; CARDS: card numbers of kindi cards / nvidia-smi, or UUIDs;
                   27b:2,3 splits one 27B over two cards by free memory; dsv41:0+1,2 = DeepSeek with card 0 as the
                   main card and cards 1 and 2 as expert cards, dsv41:0+ = every card that no other server takes).
                   Example: --place "dsv41:0+" "27b:3". The plan goes to ${DIR}/plan.json; no card is in two servers
  --plan FILE      install the servers of a plan file (kindi plan --out FILE); it is checked against the cards
  --route-port P   with two or more servers, the front door (one OpenAI endpoint that routes by "model") listens on
                   P (default ${ROUTE_PORT}); 0 = no front door
EOF
}

RUNTIME_GIVEN=""                # the --runtime value as given (native_runtime_note)
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --no-dspine) NO_DSPINE=1 ;;
    --no-dspark) NO_DSPARK=1 ;;
    --dflash) WANT_DFLASH=1 ;;
    --no-dflash) WANT_DFLASH=0; NO_DFLASH=1 ;;
    --no-pair) KINDI_NO_PAIR=1 ;;
    --runtime) shift; RUNTIME="${1:-}"; RUNTIME_GIVEN="$RUNTIME" ;;
    --no-mtp) NO_MTP=1 ;;
    --yes|-y) YES=1 ;;
    --auto) AUTO=1; YES=1 ;;
    --config) CHOICE="$2"; shift ;;
    --uninstall) MODE=uninstall ;;
    --purge) PURGE=1 ;;
    --model) MODEL="${2,,}"; shift ;;   # case does not matter: --model 4B = --model 4b (#45)
    --ctx) CTX="$2"; shift ;;
    --gpu) GPU="$2"; shift ;;
    --port) PORT="$2"; shift ;;
    --dir) DIR="$2"; shift ;;
    --name) NAME="$2"; shift ;;
    --source) SOURCE="$2"; shift ;;
    --threads) THREADS="$2"; shift ;;
    --memory) MEMORY="$2"; shift ;;
    --lan) LAN=1 ;;
    --api-key) APIKEY="$2"; shift ;;
    --with-bridge) BRIDGE=yes ;;
    --no-bridge) BRIDGE=no ;;
    --bridge-source) BRIDGE_SOURCE="$2"; BRIDGE=yes; shift ;;
    --place) while [ $# -gt 1 ] && [[ "$2" != -* ]]; do PLACE+=("$2"); shift; done
             [ "${#PLACE[@]}" -gt 0 ] || { echo "--place needs MODEL:CARDS (see --help)"; exit 2; }; PLAN_MODE=1 ;;
    --plan) PLAN_IN="$2"; PLAN_MODE=1; shift ;;
    --route-port) ROUTE_PORT="$2"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1 (see --help)"; exit 2 ;;
  esac
  shift
done

# ------------------------------------------------------------------------------------------------ helpers
B=$(printf '\033[1m'); G=$(printf '\033[32m'); Y=$(printf '\033[33m'); R=$(printf '\033[31m'); N=$(printf '\033[0m')
[ -t 1 ] || { B=""; G=""; Y=""; R=""; N=""; }
STEP=0
step() { STEP=$((STEP + 1)); echo; echo "${B}[$STEP] $1${N}"; [ -n "${2:-}" ] && echo "    $2"; return 0; }
info() { echo "    $*"; }
ok() { echo "    ${G}ok${N}  $*"; }
warn() { echo "    ${Y}note${N} $*"; }
# --runtime picks the container runtime; a native install (a systemd user service) has no container, so the flag does
# nothing there: say so instead of ignoring it (#138). $1 = what is installed natively, $2 = an optional addition.
native_runtime_note() {
  case "${RUNTIME_GIVEN:-}" in
    docker|podman) warn "--runtime ${RUNTIME_GIVEN}: $1 is a native install (systemd user service), not a container; the flag has no effect${2:+ $2}" ;;
  esac
}
die() { echo; echo "${R}stopped:${N} $*"; exit 1; }
# apt-get failed: say which package we wanted and that an unrelated half-configured package (a kernel or DKMS build the
# machine began itself) is the usual cause, instead of ending with apt's bare exit code 100
apt_fail() { die "apt-get could not install $1. The lines above name the failing package; if it is not ours (for example a half-configured kernel or NVIDIA DKMS build), run 'sudo dpkg --configure -a' and 'sudo apt-get -f install', then rerun this installer"; }
exec 3>&1         # run() prints to the terminal also when the command's output goes to /dev/null
run() {   # print, then run unless --dry-run
  echo "    \$ $*" >&3
  [ "$DRY" = 1 ] || "$@"
}
ask() {   # ask "question" -> 0 for yes
  [ "$YES" = 1 ] && { info "$1 yes (--yes)"; return 0; }
  [ "$DRY" = 1 ] && { info "$1 (dry run: no)"; return 1; }
  local a=""
  if [ -r /dev/tty ]; then read -r -p "    $1 [y/N] " a < /dev/tty || true; else info "$1 (no terminal: no)"; fi
  [ "$a" = y ] || [ "$a" = Y ] || [ "$a" = yes ]
}
SUDO=""
need_sudo() {
  [ "$(id -u)" = 0 ] && { SUDO=""; return 0; }
  command -v sudo >/dev/null || die "this step needs root, and sudo is not installed"
  SUDO="sudo"
}
human() { awk -v b="$1" 'BEGIN { split("B KB MB GB TB", u); i = 1; while (b >= 1024 && i < 5) { b /= 1024; i++ } printf "%.1f %s", b, u[i] }'; }

RUNTIME="${RUNTIME:-auto}"      # docker | podman | auto (U2: Podman is a second runtime)
DOCKER="docker"
STATE="$DIR/install.json"

# ------------------------------------------------------------------------------------------------ Kindi Bridge
# Kindi Bridge is optional. It runs on the host (not in a container): a Python venv in $DIR/bridge, a launcher in
# ~/.local/bin, its state (agents, schedules, knowledge) in ~/.local/state/kindi-bridge, and its own pi folder there,
# so the user's own pi setup does not change. $DIR/bridge.json records what was installed, for --uninstall.
BRIDGE_HOME="$DIR/bridge"
BRIDGE_BIN="$HOME/.local/bin/kindi-bridge"
BRIDGE_STATE="${XDG_STATE_HOME:-$HOME/.local/state}/kindi-bridge"
BRIDGE_UNIT="$HOME/.config/systemd/user/kindi-bridge.service"
BRIDGE_RECORD="$DIR/bridge.json"

ver_ge() { [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -1)" = "$2" ]; }   # ver_ge 3.11.2 3.10 -> true

# What Kindi Bridge needs on the host: python3 3.10+ with venv, and tmux 3.2+. Sets BRIDGE_MISSING (empty = all there)
# and BRIDGE_HINT (the install command for this system's package manager). Every probe tolerates a missing program:
# under `set -euo pipefail` a failed `tmux -V` in a command substitution ended the installer with no message (#41).
bridge_prereqs() {
  local py pyv tmv
  py=$(command -v python3 || true)
  pyv=$([ -n "$py" ] && "$py" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || echo 0)
  tmv=$( { tmux -V 2>/dev/null || true; } | sed -n 's/^tmux \([0-9.]*\).*/\1/p'); tmv=${tmv:-0}
  BRIDGE_MISSING=""
  ver_ge "$pyv" 3.10 || BRIDGE_MISSING="$BRIDGE_MISSING python3 (3.10 or later)"
  if [ -n "$py" ] && ! "$py" -c 'import venv, ensurepip' 2>/dev/null; then BRIDGE_MISSING="$BRIDGE_MISSING python3-venv"; fi
  if [ "$tmv" = 0 ]; then BRIDGE_MISSING="$BRIDGE_MISSING tmux (not installed)"
  elif ! ver_ge "$tmv" 3.2; then BRIDGE_MISSING="$BRIDGE_MISSING tmux (3.2 or later; this tmux is $tmv)"; fi
  # BRIDGE_PKG: the command that installs them here (empty: no known package manager). Arch and Manjaro: pacman -S
  # without -yu is a partial upgrade, and on a stale package database it fails to download python (a Manjaro report)
  if command -v apt-get >/dev/null; then BRIDGE_PKG="apt-get install -y -qq python3 python3-venv tmux"
  elif command -v dnf >/dev/null; then BRIDGE_PKG="dnf install -y python3 tmux"
  elif command -v pacman >/dev/null; then BRIDGE_PKG="pacman -Syu --needed --noconfirm python tmux"
  elif command -v zypper >/dev/null; then BRIDGE_PKG="zypper --non-interactive install python3 tmux"
  else BRIDGE_PKG=""; fi
  if [ -n "$BRIDGE_PKG" ]; then BRIDGE_HINT="sudo ${BRIDGE_PKG}"
  else BRIDGE_HINT="install python3 (3.10+, with venv) and tmux (3.2+) with your package manager"; fi
  return 0
}

bridge_install() {   # $1 = the port of the first Kindi server
  local src="${BRIDGE_SOURCE:-${SRC:-}/bridge}" py pyv tmv knowledge=0 unit=0
  step "Install Kindi Bridge" "A terminal workspace for agents on Kindi: conversations, scheduled prompts, completion checks, local knowledge folders and live Kindi telemetry. It runs on this computer, not in a container."
  [ -f "$src/pyproject.toml" ] || { warn "no Kindi Bridge source in ${src} (use --bridge-source DIR): Bridge is not installed"; return 0; }
  bridge_prereqs
  local missing="$BRIDGE_MISSING"
  if [ -n "$missing" ]; then
    info "Bridge needs:${missing}."
    if [ -n "$BRIDGE_PKG" ] && ask "Install python3 and tmux with 'sudo ${BRIDGE_PKG}'$(case "$BRIDGE_PKG" in pacman*) echo " (this also updates the system's packages, as Arch requires)";; esac)?"; then
      need_sudo
      case "$BRIDGE_PKG" in apt-get*) run $SUDO apt-get update -qq ;; esac
      # shellcheck disable=SC2086
      run $SUDO $BRIDGE_PKG >/dev/null || warn "could not install python3 and tmux (${BRIDGE_HINT})"
      bridge_prereqs
      [ -z "$BRIDGE_MISSING" ] || [ "$DRY" = 1 ] || { warn "Bridge is not installed: still missing${BRIDGE_MISSING}. Install it (${BRIDGE_HINT}), then run this installer again with --with-bridge."; return 0; }
    else warn "Bridge is not installed. It needs${missing}. Install it (${BRIDGE_HINT}), then run this installer again with --with-bridge."; return 0; fi
  fi
  py=$(command -v python3 || echo python3)   # a dry run installs nothing
  ok "python $("$py" -c 'import platform; print(platform.python_version())' 2>/dev/null || echo "?"), $(tmux -V 2>/dev/null || echo tmux)"
  local pibin; pibin=$(command -v pi || ls "$HOME"/.nvm/versions/node/*/bin/pi 2>/dev/null | tail -1 || true)
  [ -z "$pibin" ] && [ -x "$HOME/.local/bin/pi" ] && pibin="$HOME/.local/bin/pi"
  if [ -n "$pibin" ]; then
    if "$pibin" --version >/dev/null 2>&1; then ok "pi coding agent found ($("$pibin" --version 2>/dev/null | head -1))"
    else warn "${pibin} does not start: pi ${PI_VERSION} needs Node.js 22.19 or later (this Node.js: $(node -v 2>/dev/null || echo none)). Bridge installs, but its agents start only after a Node.js upgrade."; fi
  elif command -v npm >/dev/null && ver_ge "$(node -v 2>/dev/null | tr -d v)" 22.19; then
    info "Bridge's agents use the pi coding agent (an npm package, ${PI_VERSION}). It installs into ~/.local, without sudo."
    if ask "Install pi ${PI_VERSION} with npm?"; then
      run npm install -g -s --prefix "$HOME/.local" "@earendil-works/pi-coding-agent@${PI_VERSION}" >/dev/null; ok "pi installed in ~/.local/bin"
    else warn "without pi, Bridge opens but cannot start agents. Later: npm install -g --prefix ~/.local @earendil-works/pi-coding-agent@${PI_VERSION}"; fi
  else warn "Bridge's agents need the pi coding agent, and pi ${PI_VERSION} needs Node.js 22.19 or later (https://nodejs.org; this Node.js: $(node -v 2>/dev/null || echo none)). Install it, then run this installer again with --with-bridge."
  fi
  # pi searches files with ripgrep and fd (optional; without them pi prints a warning and works more slowly)
  local tools=""
  command -v rg >/dev/null || tools="$tools ripgrep"
  command -v fd >/dev/null || command -v fdfind >/dev/null || tools="$tools fd-find"
  if [ -n "$tools" ] && command -v apt-get >/dev/null; then
    info "pi searches files with ripgrep and fd. Missing:${tools}."
    if ask "Install${tools} with apt-get (needs sudo)?"; then
      need_sudo; run $SUDO apt-get install -y -qq $tools >/dev/null || warn "could not install${tools}"
    fi
  elif [ -n "$tools" ]; then warn "pi searches files with ripgrep and fd. Install${tools} for faster file search."; fi
  if ! command -v fd >/dev/null && command -v fdfind >/dev/null; then   # Debian and Ubuntu name the fd program fdfind
    run mkdir -p "$HOME/.local/bin"; run ln -sf "$(command -v fdfind)" "$HOME/.local/bin/fd"; ok "fd -> fdfind in ~/.local/bin"
  fi
  info "Document search (PDF, Word, PowerPoint and Excel files, with local embeddings) adds about 300 MB."
  ask "Add document search to Bridge?" && knowledge=1
  run mkdir -p "$BRIDGE_HOME" "$(dirname "$BRIDGE_BIN")" "$BRIDGE_STATE/pi-agent"
  [ -x "$BRIDGE_HOME/venv/bin/python" ] || run "$py" -m venv "$BRIDGE_HOME/venv"
  # build from a copy: pip writes build files next to the source, and the source can be read-only
  run rm -rf "$BRIDGE_HOME/src"; run mkdir -p "$BRIDGE_HOME/src"
  run sh -c "cd '$src' && tar -c --exclude=./.git --exclude=./.venv --exclude='*.egg-info' --exclude=__pycache__ . | tar -x -C '$BRIDGE_HOME/src'"
  run "$BRIDGE_HOME/venv/bin/pip" install -q --upgrade "$BRIDGE_HOME/src$([ "$knowledge" = 1 ] && echo '[knowledge]')" >/dev/null
  [ "$DRY" = 1 ] || cat > "$BRIDGE_BIN" <<EOF
#!/bin/sh
# Kindi Bridge launcher (written by the Kindi installer). Bridge keeps its own pi folder, so ~/.pi does not change.
export PI_CODING_AGENT_DIR="\${PI_CODING_AGENT_DIR:-${BRIDGE_STATE}/pi-agent}"
export PATH="\$HOME/.local/bin:\$PATH"
exec "${BRIDGE_HOME}/venv/bin/kindi-bridge" "\$@"
EOF
  [ "$DRY" = 1 ] || chmod 755 "$BRIDGE_BIN"
  ok "launcher ${BRIDGE_BIN}"
  # connect Bridge's agents to the first Kindi server (Bridge's own code writes the pi provider, the same form as below)
  if [ "$DRY" = 0 ]; then
    if out=$(PI_CODING_AGENT_DIR="$BRIDGE_STATE/pi-agent" BRIDGE_STATE="$BRIDGE_STATE" "$BRIDGE_HOME/venv/bin/python" -c \
        "import sys; from kindi_bridge import kindi; from kindi_bridge.store import Store; r = kindi.use(Store(), sys.argv[1], 'kindi'); print(r['model'], r['ctx'])" \
        "http://127.0.0.1:$1" 2>&1); then ok "agents use ${out% *} on port $1 (${out##* } tokens of context)"
    else warn "could not connect Bridge to port $1: ${out##*$'\n'} (later: Kindi > Connect to an address in Bridge)"; fi
  fi
  if command -v systemctl >/dev/null && systemctl --user show-environment >/dev/null 2>&1; then
    info "Bridge's scheduler sends scheduled prompts. It starts with Bridge; as a user service it also runs when Bridge is closed."
    if ask "Run the Bridge scheduler as a user service (starts at login)?"; then
      unit=1
      [ "$DRY" = 1 ] || { mkdir -p "$(dirname "$BRIDGE_UNIT")"; cat > "$BRIDGE_UNIT" <<EOF
[Unit]
Description=Kindi Bridge scheduler and knowledge indexer
After=default.target

[Service]
Type=simple
ExecStart=${BRIDGE_BIN} serve
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
EOF
      }
      run systemctl --user daemon-reload; run systemctl --user enable --now kindi-bridge.service >/dev/null 2>&1 || warn "could not start the user service"
    fi
  fi
  [ "$DRY" = 1 ] || printf '{"home": "%s", "bin": "%s", "state": "%s", "unit": %s, "knowledge": %s}\n' \
      "$BRIDGE_HOME" "$BRIDGE_BIN" "$BRIDGE_STATE" "$([ "$unit" = 1 ] && echo "\"$BRIDGE_UNIT\"" || echo null)" "$knowledge" > "$BRIDGE_RECORD"
  BRIDGE_DONE=1
}

bridge_uninstall() {
  [ -f "$BRIDGE_RECORD" ] || [ -x "$BRIDGE_BIN" ] || return 0
  step "Remove Kindi Bridge" "Removes its venv, launcher and user service. Its state (agents, schedules, knowledge) in ${BRIDGE_STATE} stays unless --purge."
  # close Bridge first: its own tmux server (the workbench, its agents and their panes), then its scheduler, found by
  # the PID that Bridge records (never by name). The conversations are saved in the state folder.
  if command -v tmux >/dev/null && tmux -L kindi-bridge has-session 2>/dev/null; then
    info "Bridge is open: its window and its agents close now (the conversations are saved)."
    run tmux -L kindi-bridge kill-server >/dev/null 2>&1 || true; ok "Bridge's tmux server stopped"
  fi
  local spid=""
  [ -f "$BRIDGE_STATE/bridge.sqlite3" ] && command -v python3 >/dev/null && spid=$(python3 -c \
      "import sqlite3,sys; r=sqlite3.connect(sys.argv[1]).execute(\"SELECT value FROM settings WHERE key='service_pid'\").fetchone(); print(r[0] if r else '')" \
      "$BRIDGE_STATE/bridge.sqlite3" 2>/dev/null || true)
  if [ -n "$spid" ] && tr '\0' ' ' < "/proc/$spid/cmdline" 2>/dev/null | grep -q 'kindi_bridge serve\|kindi-bridge serve'; then
    run kill "$spid" 2>/dev/null || true; ok "Bridge scheduler (PID ${spid}) stopped"
  fi
  if [ -f "$BRIDGE_UNIT" ]; then
    run systemctl --user disable --now kindi-bridge.service >/dev/null 2>&1 || true
    run rm -f "$BRIDGE_UNIT"; run systemctl --user daemon-reload >/dev/null 2>&1 || true; ok "user service removed"
  fi
  if [ -f "$BRIDGE_BIN" ] && grep -q 'written by the Kindi installer' "$BRIDGE_BIN" 2>/dev/null; then run rm -f "$BRIDGE_BIN"; ok "launcher removed"; fi
  [ -d "$BRIDGE_HOME" ] && { run rm -rf "$BRIDGE_HOME"; ok "Bridge venv removed"; }
  run rm -f "$BRIDGE_RECORD"
  if [ "$PURGE" = 1 ] && [ -d "$BRIDGE_STATE" ] && ask "Delete Bridge's state (${BRIDGE_STATE}: agents, conversations, schedules, knowledge indexes)?"; then
    run rm -rf "$BRIDGE_STATE"; ok "deleted"
  fi
}

# ------------------------------------------------------------------------------------------------ uninstall
if [ "$MODE" = uninstall ]; then
  bridge_uninstall
  step "Remove the Kindi servers" "Stops and removes this installer's containers. The models in ${DIR} stay unless --purge."
  if ! command -v docker >/dev/null && command -v podman >/dev/null; then DOCKER=podman     # U2: containers made by --runtime podman
  else
    command -v docker >/dev/null || die "Docker is not installed: nothing to remove"
    docker info >/dev/null 2>&1 || DOCKER="sudo docker"
  fi
  names="$NAME"; imgs="kindi:${IMAGE_TAG}"   # only what this installer made (other Kindi containers and images stay)
  if [ -f "$STATE" ]; then
    names=$(sed -n 's/.*"container": "\([^"]*\)".*/\1/p' "$STATE" | tr '\n' ' ')
    imgs=$(sed -n 's/.*"image": "\([^"]*\)".*/\1/p' "$STATE" | sort -u | tr '\n' ' ')
  fi
  for c in $names; do
    if $DOCKER ps -a --format '{{.Names}}' | grep -x "$c" >/dev/null; then run $DOCKER rm -f "$c" >/dev/null; ok "container ${c} removed"
    else info "no container named ${c}"; fi
  done
  for img in $imgs; do
    if $DOCKER image inspect "$img" >/dev/null 2>&1 && [ -z "$($DOCKER ps -a --filter ancestor="$img" --format '{{.Names}}')" ] \
       && ask "Remove the image ${img}?"; then if run $DOCKER rmi "$img" >/dev/null 2>&1; then ok "image removed"; else warn "could not remove the image ${img}"; fi; fi
  done
  if [ -f "$DIR/plan.json" ]; then run rm -f "$DIR/plan.json"; ok "the plan file ${DIR}/plan.json removed"; fi
  if [ "$PURGE" = 1 ] && [ -d "$DIR" ]; then
    info "${DIR} holds $(du -sh "$DIR" 2>/dev/null | cut -f1): the models, the converted packs and the cache."
    if ask "Delete ${DIR}?"; then run rm -rf "$DIR"; ok "deleted"; fi
  fi
  echo; echo "${G}Kindi is removed.${N}"
  exit 0
fi

echo "${B}Kindi ${KINDI_VERSION} installer${N}$([ "$DRY" = 1 ] && echo " (dry run: nothing changes)")"
PREV=""
[ -f "$STATE" ] && PREV=$(cat "$STATE") && info "found an earlier install (${STATE}): this run upgrades or repairs it"

# ------------------------------------------------------------------------------------------------ 1. machine
step "Check the machine" "Kindi runs on 64-bit Linux: on an NVIDIA GPU from the Quadro K420 (Kepler) up, on an AMD RDNA2, RDNA3 or RDNA 3.5 GPU, or on the CPU."
[ "$(uname -s)" = Linux ] || die "Kindi needs Linux (found $(uname -s))"
[ "$(uname -m)" = x86_64 ] || die "Kindi needs an x86-64 CPU (found $(uname -m))"
OS_ID=$(. /etc/os-release 2>/dev/null && echo "${ID:-unknown}") || OS_ID=unknown
# WSL2 (Kindi for Windows, install.ps1): the Windows driver serves the GPU; its tools are in /usr/lib/wsl/lib
IS_WSL=0; grep -qsi microsoft /proc/sys/kernel/osrelease && IS_WSL=1
if [ "$IS_WSL" = 1 ] && [ -d /usr/lib/wsl/lib ]; then case ":$PATH:" in *:/usr/lib/wsl/lib:*) ;; *) PATH="$PATH:/usr/lib/wsl/lib" ;; esac; fi
RAM_MB=$(awk '/MemTotal/ {print int($2 / 1024)}' /proc/meminfo)
AVAIL_MB=$(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo)
CORES=$(nproc)
[ "$DRY" = 1 ] || mkdir -p "$DIR" 2>/dev/null || die "cannot create ${DIR}"
d="$DIR"; while [ ! -d "$d" ]; do d=$(dirname "$d"); done      # the nearest folder that exists (a dry run makes none)
FREE_DISK=$(df -Pk "$d" | awk 'NR == 2 {print $4 * 1024}')
ok "Linux ($OS_ID), ${CORES} CPU threads, $((RAM_MB / 1024)) GB RAM, $(human "$FREE_DISK") free for ${DIR}"
if [ "$IS_WSL" = 1 ]; then
  info "WSL2: this RAM is the WSL virtual machine's. Windows gives it about half of the PC's RAM by default;"
  info "memory= in %UserProfile%\\.wslconfig changes it (install.ps1 -WslMemoryGB N does this)."
fi

# GPUs: index, name, memory (MiB), compute capability
# the compute capability from the card name: older drivers (Kepler's 470) do not report it, and a card whose query
# fails (a corrupt infoROM) is named from the card list
cc_from_name() {
  local n="$1" c=
    case "$n" in
      *"GTX TITAN X"*) c=5.2 ;;                                                      # GM200 (Maxwell): before "GTX TITAN"
      # data-centre parts first: "SXM4" in a name would match the Maxwell M[0-9] pattern below
      *"Tesla P100"*|*"Quadro GP100"*) c=6.0 ;;                                       # GP100: no dp4a
      *V100*|*"TITAN V"*|*"Quadro GV100"*) c=7.0 ;;                                   # GV100
      *A100*|*A30*|*"CMP 170HX"*) c=8.0 ;;                                            # GA100: before A[0-9]
      *H100*|*H200*|*GH200*) c=9.0 ;;
      # the K20 and K40 patterns must not match the K2000 and the K4000: a digit after "K20" or "K40" is another card
      *K6000*|*K5200*|*K40[!0-9]*|*K40|*K20[!0-9]*|*K20|*"GTX TITAN"*|*"GTX 780"*) c=3.5 ;;   # GK110
      *K80*) c=3.7 ;;                                                                # GK210
      *K420*|*K600*|*K2000*|*K4000*|*K4200*|*K5000*|*K520*|*K10[!0-9]*|*K10|*"GTX 6"*|*"GTX 7"[0-4]*|*"GT 7"*) c=3.0 ;;   # GK104, GK106, GK107
      # Maxwell 2 (GM200, GM204, GM206) is sm_52: before the M[0-9] line below (issue #30: the M5000 showed sm_50)
      *"Quadro M2000"|*"Quadro M4000"|*"Quadro M5000"|*"Quadro M6000"*|*"Quadro M3000M"*|*"Quadro M4000M"*|*"Quadro M5000M"*|*"Tesla M4"|*"Tesla M40"*|*"Tesla M6"|*"Tesla M60"*|*"GTX 950"|*"GTX 960"|*"GTX 970"*|*"GTX 980"*|*"GTX 965M"*) c=5.2 ;;
      *K620*|*K1200*|*K2200*|*"GTX 75"*|*"GTX 9"*|*M[0-9]*) c=5.0 ;;
      *"GTX 10"*|*"Quadro P"*|*"TITAN X"*|*Tesla\ P*) c=6.1 ;;
      *"RTX 20"*|*"GTX 16"*|*"Quadro RTX"*|*T4*) c=7.5 ;;
      *"RTX 30"*|*A[0-9]*) c=8.6 ;;
      *"RTX 40"*|*L4*) c=8.9 ;;
      *"RTX 50"*|*"RTX PRO"*|*B200*|*B100*) c=12.0 ;;                                 # Blackwell (RTX 5000 series): not sm_61 (#91)
      *) c=6.1 ;;
    esac
  echo "$c"
}
GIDX=(); GNAME=(); GMEM=(); GCC=()
DRIVER=""
# Each card is queried on its own. One card with a corrupt infoROM makes nvidia-smi exit 14 for every query that
# touches it; a query of all cards at once then lost every card and the installer went CPU-only. A failed query
# now leaves out that card's compute capability only (from the name instead), or that card only.
nv_row() { grep -E '^ *[0-9]+ *,' | sed -n 1p; }    # the first CSV row of an nvidia-smi query (no warning lines)
detect_nvidia() {
  command -v nvidia-smi >/dev/null || return 0
  local ids i row rc rc2 n m c u
  local smi_out smi_rc=0
  smi_out=$(nvidia-smi -L 2>&1) || smi_rc=$?
  ids=$(printf '%s\n' "$smi_out" | sed -n 's/^GPU \([0-9][0-9]*\):.*/\1/p' || true)
  if [ -z "$ids" ] && [ "$smi_rc" != 0 ]; then
    warn "nvidia-smi failed (exit $smi_rc): $(printf '%s' "$smi_out" | head -n 3 | tr '\n' ' ')"
    case "$smi_out" in
      *"Driver/library version mismatch"*)
        die "NVIDIA driver and library versions differ (often after an automatic update): reboot, then rerun this installer" ;;
    esac
  fi
  [ -n "$ids" ] || return 0
  DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | grep -E '^ *[0-9]+\.' | sed -n '1{s/ //g;p}' || true)
  for i in $ids; do
    rc=0; row=$(nvidia-smi -i "$i" --query-gpu=index,name,memory.total,compute_cap --format=csv,noheader,nounits 2>/dev/null) || rc=$?
    row=$(nv_row <<<"$row" || true)
    if [ "$rc" != 0 ] || [ -z "$row" ]; then
      # the 470 driver has no compute_cap field: the name gives it, quietly. A failure of this query too is the card's
      rc2=0; row=$(nvidia-smi -i "$i" --query-gpu=index,name,memory.total --format=csv,noheader,nounits 2>/dev/null) || rc2=$?
      row=$(nv_row <<<"$row" || true)
      if [ -z "$row" ]; then
        warn "GPU $i: nvidia-smi exited with code $rc and gave no name: this card is left out"
        continue
      fi
      [ "$rc2" = 0 ] || warn "GPU $i: nvidia-smi exited with code $rc2$([ "$rc2" = 14 ] && echo " (infoROM is corrupted)"); its compute capability is taken from its name"
      row="$row, ?"
    fi
    IFS=',' read -r _ n m c <<<"$row"
    n=$(echo "$n" | sed 's/^ *//; s/ *$//'); c=$(echo "$c" | tr -d ' ')
    case "$c" in [0-9].[0-9]) ;; *) c=$(cc_from_name "$n") ;; esac
    GIDX+=("$i"); GNAME+=("$n"); GMEM+=("$(echo "$m" | tr -d ' ')"); GCC+=("$c")
    u=$(nvidia-smi -i "$i" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | grep -E '^ *[0-9]+ *$' | sed -n '1{s/ //g;p}' || true)
    GUSED+=("${u:-?}")
  done
}
# A card whose memory another program mostly holds (a display server, a model server such as llama.cpp, a training
# job) is left out of the automatic setups, with the rule of kindi cards / kindi plan and the Vulkan device choice: more
# than KINDI_BUSY_SHARE (0.5) of its memory in use, or less than 1024 MiB free on a card larger than 2048 MiB (an idle
# 1 or 2 GB card has less than 1 GB free by itself). The cards of this installer's own servers (install.json; an upgrade
# or repair replaces them) do not count. --gpu N still takes a busy card.
BUSY_SHARE="${KINDI_BUSY_SHARE:-0.5}"
busy_why() {      # NVIDIA card position -> prints why another program holds it and returns 0, or returns 1
  local k=$1 used=${GUSED[$1]:-?} t=${GMEM[$1]}
  case "$used" in ''|*[!0-9]*) return 1 ;; esac
  case "$t" in ''|*[!0-9]*) return 1 ;; esac
  case ",${OWN_GPUS:-}," in *",${GIDX[$k]},"*) return 1 ;; esac
  if awk -v u="$used" -v t="$t" -v s="$BUSY_SHARE" 'BEGIN { exit !(t > 0 && u > s * t) }'; then
    echo "${used} of ${t} MiB in use by another program (more than $(awk -v s="$BUSY_SHARE" 'BEGIN { printf "%d", s * 100 + 0.5 }')%)"
  elif [ "$t" -gt 2048 ] && [ $((t - used)) -lt 1024 ]; then
    echo "${used} of ${t} MiB in use by another program (less than 1024 MiB free)"
  else return 1; fi
}
card_busy() { busy_why "$1" >/dev/null; }    # NVIDIA card position -> 0 if another program holds its memory
GUSED=()
detect_nvidia
NG=${#GIDX[@]}
OWN_GPUS=""; [ -f "$STATE" ] && OWN_GPUS=$(sed -n 's/.*"gpus": "\([^"]*\)".*/\1/p' "$STATE" | tr '\n' ',')
GBUSY=()
for k in $(seq 0 $((NG - 1))); do
  if card_busy "$k"; then GBUSY[$k]=1; else GBUSY[$k]=0; fi
done
if [ "$NG" = 0 ]; then
  info "no NVIDIA GPU found (or no NVIDIA driver)"
else
  for k in $(seq 0 $((NG - 1))); do
    ok "GPU ${GIDX[$k]}: ${GNAME[$k]}, ${GMEM[$k]} MiB, sm_${GCC[$k]/./}"
    if [ "${GBUSY[$k]}" = 1 ]; then warn "GPU ${GIDX[$k]} (${GNAME[$k]}) left out of the automatic setups: $(busy_why "$k") (--gpu ${GIDX[$k]} takes it)"; fi
  done
  case " ${GBUSY[*]} " in *" 0 "*) ;; *) warn "every NVIDIA card is in use by another program: the setups below take the card with the most memory anyway (stop the other program, or choose a CPU setup)" ;; esac
  info "NVIDIA driver ${DRIVER}"
  case "${GCC[0]}" in 3.*) [ "${DRIVER%%.*}" -le 470 ] || warn "Kepler cards need the NVIDIA 470 driver branch (found ${DRIVER})" ;; esac
fi

# AMD GPUs: the ROCm compute driver (amdgpu, part of the Linux kernel) lists each GPU in the KFD topology
ANAME=(); AGFX=(); AMEM=(); ABUS=()
for p in /sys/class/kfd/kfd/topology/nodes/*/properties; do
  [ -r "$p" ] || continue
  g=$(awk '$1 == "gfx_target_version" {print $2}' "$p"); [ "${g:-0}" -gt 0 ] || continue
  gfx=$(printf 'gfx%d%d%x' $((g / 10000)) $((g / 100 % 100)) $((g % 100)))
  r=$(awk '$1 == "drm_render_minor" {print $2}' "$p"); dv="/sys/class/drm/renderD${r}/device"
  bus=$(basename "$(readlink -f "$dv")")
  vram=$(( $(cat "$dv/mem_info_vram_total" 2>/dev/null || echo 0) / 1048576 ))
  gtt=$(( $(cat "$dv/mem_info_gtt_total" 2>/dev/null || echo 0) / 1048576 ))
  # (no lspci in minimal systems and containers: the name then comes from the gfx id)
  name=$( (lspci -s "$bus" 2>/dev/null || true) | sed 's/^[^ ]* [^:]*: //; s/ (rev [0-9a-f]*)$//; s/Advanced Micro Devices, Inc. //; s/\[AMD\/ATI\] //')
  [ "$gfx" = gfx1103 ] && name="Radeon 780M/760M, ${name:-Phoenix}"
  [ "$gfx" = gfx1152 ] && name="Radeon 840M/860M, ${name:-Krackan}"
  [ "$gfx" = gfx1151 ] && name="Radeon 8060S/8050S, ${name:-Strix Halo}"
  [ "$gfx" = gfx1150 ] && name="Radeon 890M/880M, ${name:-Strix Point}"
  [ "$gfx" = gfx1030 ] && name="${name:-Radeon RX 6800/6900, PRO W6800 (Navi 21)}"
  [ "$gfx" = gfx1201 ] && name="${name:-Radeon AI PRO R9700 / RX 9070 (Navi 48)}"
  [ "$gfx" = gfx1200 ] && name="${name:-Radeon RX 9060 (Navi 44)}"
  case "$gfx" in
    gfx103[0-6]|gfx110[0-3]|gfx115[0-2]|gfx120[01]) ;;
    *) warn "AMD GPU ${bus} (${name:-$gfx}, ${gfx}): Kindi supports AMD RDNA2 (gfx1030-gfx1036), RDNA3 (gfx1100-gfx1103), RDNA 3.5 (gfx1150-gfx1152) and RDNA4 (gfx1200, gfx1201) GPUs only (the experimental Vulkan engine, --gpu vulkan, runs Ternary Bonsai 2 2B and 4B on it)"; continue ;;
  esac
  # an APU (the 780M) has a small carve-out and uses system memory (GTT): count the larger one
  m=$vram; [ "$gtt" -gt "$m" ] && [ "$vram" -lt 8192 ] && m=$gtt
  ANAME+=("${name:-AMD $gfx}"); AGFX+=("$gfx"); AMEM+=("$m"); ABUS+=("$bus")
done
NA=${#AGFX[@]}
for k in $(seq 0 $((NA - 1))); do
  case "${AGFX[$k]}" in gfx1030|gfx1103|gfx1151|gfx1152|gfx1201) nm="" ;; *) nm=" (not yet measured with Kindi; the Radeon PRO W6800, 780M, 840M, 8060S and AI PRO R9700 are)" ;; esac
  ok "AMD GPU ${k}: ${ANAME[$k]}, ${AGFX[$k]}, ${AMEM[$k]} MiB usable${nm}"
done
if [ "$IS_WSL" = 1 ] && [ "$NA" = 0 ] && [ "$NG" = 0 ]; then
  info "WSL2: no GPU that Kindi can use is visible here, so Kindi uses the CPU engine (an AMD GPU cannot be used in WSL2: its engine needs /dev/kfd)"
elif [ "$NA" = 0 ] && lspci -n 2>/dev/null | grep -E ' 03(00|80): 1002:' >/dev/null; then
  if [ "$GPU" = vulkan ]; then
    info "an AMD GPU is in this machine: the Vulkan engine uses it through its Vulkan driver (Mesa RADV; no ROCm compute driver needed)"
  else
    warn "an AMD GPU is in this machine, but its compute driver is not active (no /sys/class/kfd): the ROCm engine cannot use it"
    info "the amdgpu kernel driver ships with Linux; a kernel 6.2 or newer and the package linux-firmware are needed"
    info "the experimental Vulkan engine (--gpu vulkan, Ternary Bonsai 2 2B and 4B) runs on it without the compute driver"
  fi
fi

src_dir() {
  if [ -n "$SOURCE" ] && [ -d "$SOURCE" ]; then SRC="$SOURCE"; return 0; fi
  SRC="$DIR/src-${KINDI_VERSION}"
  local tarball="${SOURCE:-$SOURCE_URL}"
  if [ ! -f "$SRC/kindi/place.py" ]; then
    mkdir -p "$SRC"
    if [ -f "$tarball" ]; then tar -xzf "$tarball" -C "$SRC" --strip-components=1
    else curl -fsSL "$tarball" | tar -xz -C "$SRC" --strip-components=1; fi
  fi
}

# Intel GPUs (xe / i915 render nodes; the same rules as kindi/cards.py intel_cards). An Arc B-series card (Xe2,
# Battlemage) runs the Arc engine natively (tools/install_arc.sh: --gpu arc, or this card when no NVIDIA or AMD card
# runs Kindi); Alchemist and integrated graphics are reported and not used.

for d in /sys/class/drm/renderD*; do
  [ "$(cat "$d/device/vendor" 2>/dev/null)" = 0x8086 ] || continue
  did=$(cat "$d/device/device" 2>/dev/null)
  case "$did" in
    0xe2??) info "Intel GPU $(basename "$d") (${did}, Xe2 Battlemage): the Arc engine runs on it (--gpu arc)$([ "$did" = 0xe223 ] || echo "; this device id is not yet tested")"
            ARC_DID=${ARC_DID:-$did} ;;
    0x56??) info "Intel GPU $(basename "$d") (${did}, Arc A-series): not supported (the Arc engine needs Xe2 Battlemage)" ;;
    *) info "Intel GPU $(basename "$d") (${did}): integrated graphics, not used by Kindi" ;;
  esac
done
if [ "$GPU" = auto ] && [ -n "${ARC_DID:-}" ] && [ "$NG" = 0 ] && [ "$NA" = 0 ]; then
  GPU=arc; info "no NVIDIA or AMD card runs Kindi here: the Intel Arc card is used (--gpu cpu for the CPU engine)"
fi
if [ "$GPU" = arc ]; then   # the Arc engine runs natively (no container): tools/install_arc.sh does the rest
  [ -n "${ARC_DID:-}" ] || [ "$DRY" = 1 ] || die "--gpu arc: no Intel Arc B-series card (device id 0xe2xx) here"
  if [ "$MODEL" = auto ]; then   # the largest model that the card holds (A3B needs about 23 GB, the others about 20 GB)
    case "${ARC_DID:-}" in 0xe223) MODEL=a3b ;; *) MODEL=qwen38-27b ;; esac
  fi
  case "$MODEL" in a3b|ornith|inkling|qwen38-27b|qwen4) ;;
    *) die "--gpu arc runs --model a3b, ornith, inkling, qwen38-27b or qwen4 (not ${MODEL})" ;; esac
  step "Kindi on the Intel Arc card (native install)" "tools/install_arc.sh: the Intel compute runtime, a Python environment, the model, the gate and a systemd user service."
  native_runtime_note "--model ${MODEL} on the Intel Arc card"
  src_dir
  [ -f "$SRC/tools/install_arc.sh" ] || die "the Kindi source in ${SRC} has no tools/install_arc.sh (Kindi 1.0 or later is needed for --gpu arc)"
  AARGS=(--model "$MODEL" --dir "$DIR/arc-$MODEL")
  [ "$PORT" = 8093 ] || AARGS+=(--port "$PORT")
  [ "$CTX" = auto ] || AARGS+=(--ctx "$CTX")
  [ "$NAME" = kindi ] || AARGS+=(--name "kindi-arc-$NAME")
  [ "$YES" = 1 ] && AARGS+=(--yes)
  [ "$DRY" = 1 ] && AARGS+=(--dry-run)
  exec bash "$SRC/tools/install_arc.sh" "${AARGS[@]}"
fi

if [ "$GPU" = vulkan ]; then   # experimental Vulkan engine for Ternary Bonsai 2 (any Vulkan 1.1 card): native install
  case "$MODEL" in auto) MODEL=2b ;; 2b|4b) ;; *) die "--gpu vulkan runs --model 2b or 4b (not ${MODEL})" ;; esac
  step "Kindi on the Vulkan engine (experimental)" "tools/install_vulkan.sh: a Python environment, the model, the gate and a systemd user service."
  native_runtime_note "--model ${MODEL} on the Vulkan engine"
  src_dir
  [ -f "$SRC/tools/install_vulkan.sh" ] || die "the Kindi source in ${SRC} has no tools/install_vulkan.sh"
  VARGS=(--model "$MODEL" --dir "$DIR/vulkan-$MODEL")
  [ "$PORT" = 8093 ] || VARGS+=(--port "$PORT")
  [ "$CTX" = auto ] || VARGS+=(--ctx "$CTX")
  [ "$YES" = 1 ] && VARGS+=(--yes)
  [ "$DRY" = 1 ] && VARGS+=(--dry-run)
  exec bash "$SRC/tools/install_vulkan.sh" "${VARGS[@]}"
fi

# GeForce RTX 30 cards (GA102/GA103/GA104/GA106) run FP16/BF16 matrix math at half rate. The third-party gpu-unlock
# module (https://github.com/Zagitta/gpu-unlock, GPL-2.0) lifts the limit at boot. Kindi does not include it: the
# installer only says whether each such card is unlocked and, if asked, runs that project's own installer.
UNLOCK_REPO="https://github.com/Zagitta/gpu-unlock"; UNLOCK_REV="af28cbb"     # the version that was reviewed
UNLOCK_IDS=" 2200 2203 2204 2205 2206 2207 2208 220a 220d 2216 222b 222f 2414 2480 2482 2483 2484 2486 2487 2488 2489
 248a 248c 248d 248e 249c 249d 249f 24a0 24a4 24ac 24ad 24af 24bf 24c0 24c7 24c8 24c9 24dc 24dd 24df 24e0 2501 2503
 2504 2505 2507 2508 2509 252f 2544 "
unlock_targets() { cat /sys/module/gpu_unlock/parameters/targets 2>/dev/null || true; }
check_unlock() {
  [ "$NG" -gt 0 ] || return 0
  [ "$IS_WSL" = 1 ] && return 0      # WSL2: no Linux kernel modules for the GPU; the Windows driver controls it
  local locked=() name bus dev t
  t=$(unlock_targets)
  while IFS=',' read -r i bus dev name; do
    bus=$(echo "$bus" | tr -d ' ' | tr 'A-F' 'a-f'); bus=${bus: -12}           # 00000000:08:00.0 -> 0000:08:00.0
    dev=$(echo "$dev" | tr -d ' ' | tr 'A-F' 'a-f'); dev=${dev:2:4}             # 0x220610de -> 2206
    case "$UNLOCK_IDS" in *" $dev "*|*$'\n'"$dev "*) ;; *) continue ;; esac
    if [ "$t" = all ] || { [ -n "$t" ] && case ",$t," in *",$bus,"*) true ;; *) false ;; esac; }; then
      ok "GPU $(echo "$i" | tr -d ' '): unlocked by gpu-unlock (FP16/BF16 matrix math at full rate)"
    else
      locked+=("GPU $(echo "$i" | tr -d ' ') ($(echo "$name" | sed 's/^ *//'), $bus)")
    fi
  done < <(nvidia-smi --query-gpu=index,pci.bus_id,pci.device_id,name --format=csv,noheader 2>/dev/null)
  [ "${#locked[@]}" -gt 0 ] || return 0
  for g in "${locked[@]}"; do warn "$g is not unlocked."; done
  info "On GeForce RTX 30 cards NVIDIA limits FP16/BF16 matrix math to half rate. gpu-unlock, a third-party"
  info "kernel module (${UNLOCK_REPO}), removes this limit at boot. Its users report 56-81% more FP16/BF16"
  info "matrix throughput on these cards, so they can run up to about 70% faster on matrix-heavy work (prompt"
  info "reading). Token writing is limited by memory speed and changes little. Kindi does not include gpu-unlock."
  info "It adds a kernel module to the initramfs and needs a kernel option and a reboot. To undo it, remove"
  info "gpu_unlock.targets=all from the kernel command line and reboot."
  if [ ! -f /etc/default/grub ] || ! command -v update-grub >/dev/null || ! command -v apt-get >/dev/null; then
    info "To install it: git clone ${UNLOCK_REPO}; cd gpu-unlock; make install; then add gpu_unlock.targets=all"
    info "to the kernel command line and reboot (the project's README covers GRUB, systemd-boot and UKI)."
    return 0
  fi
  # never answered by --yes: this installs a kernel module
  local a=""
  [ "$AUTO" = 1 ] && { info "gpu-unlock not installed (--auto never changes the kernel; run without --auto to install it)"; return 0; }
  [ "$DRY" = 1 ] && { info "Install gpu-unlock? (dry run: no)"; return 0; }
  if [ -r /dev/tty ]; then read -r -p "    Download and install gpu-unlock ${UNLOCK_REV} now (you reboot afterwards)? [y/N] " a < /dev/tty || true; fi
  [ "$a" = y ] || [ "$a" = Y ] || [ "$a" = yes ] || { info "gpu-unlock not installed"; return 0; }
  need_sudo
  local src="$DIR/gpu-unlock"
  command -v git >/dev/null || run $SUDO apt-get install -y git
  [ -d "$src/.git" ] || run git clone --quiet "$UNLOCK_REPO" "$src" || { warn "could not download gpu-unlock"; return 0; }
  run git -C "$src" checkout --quiet "$UNLOCK_REV" || { warn "gpu-unlock ${UNLOCK_REV} not found"; return 0; }
  ( cd "$src" && run make install ) || { warn "gpu-unlock did not install (see the output above); nothing else was changed"; return 0; }
  if grep -q 'gpu_unlock.targets=' /etc/default/grub; then
    ok "the kernel option is already in /etc/default/grub"
  else
    run $SUDO cp /etc/default/grub "/etc/default/grub.kindi-$(date +%Y%m%d%H%M%S)"
    run $SUDO sed -i 's/^GRUB_CMDLINE_LINUX_DEFAULT="\(.*\)"/GRUB_CMDLINE_LINUX_DEFAULT="\1 gpu_unlock.targets=all"/' /etc/default/grub
    run $SUDO update-grub
  fi
  ok "gpu-unlock installed; reboot to unlock the card(s), then run this installer again to check"
}
check_unlock
if [ "$BRIDGE" = yes ] || { [ "$BRIDGE" = ask ] && [ -f "$BRIDGE_RECORD" ]; }; then   # Bridge asked for, or an upgrade of it
  bridge_prereqs
  if [ -n "$BRIDGE_MISSING" ]; then
    warn "Kindi Bridge needs:${BRIDGE_MISSING}. Install it now (${BRIDGE_HINT})$([ -n "$BRIDGE_PKG" ] && echo ", or the Bridge step at the end offers it")."
  else ok "Kindi Bridge can install: python3 and tmux are there"; fi
fi

# ------------------------------------------------------------------------------------------------ 2. docker
step "Check Docker and GPU access" "Kindi runs in a Docker container with CUDA 10.2 (NVIDIA) or ROCm 6.3 / 7 (AMD) inside, so the host needs only the driver."
case "$RUNTIME" in docker|podman|auto) ;; *) die "--runtime must be docker, podman or auto" ;; esac
# U2: Podman. auto takes it when Docker is missing or does not answer and Podman is there; --runtime podman forces it
if [ "$RUNTIME" = auto ] && command -v podman >/dev/null && { ! command -v docker >/dev/null || { [ "$DRY" = 0 ] && ! docker info >/dev/null 2>&1 && ! sudo -n docker info >/dev/null 2>&1; }; }; then
  RUNTIME=podman
fi
PODMAN=0
if [ "$RUNTIME" = podman ]; then
  command -v podman >/dev/null || die "--runtime podman: podman is not installed (apt install podman)"
  PODMAN=1; DOCKER="podman"
  [ "$DRY" = 1 ] || podman info >/dev/null 2>&1 || die "podman does not answer ('podman info' fails)"
  ok "Podman $(podman --version 2>/dev/null | awk '{print $3}')"
fi
if [ "$PODMAN" = 0 ] && ! command -v docker >/dev/null; then
  warn "Docker is not installed"
  case "$OS_ID" in
    ubuntu|debian|linuxmint|pop)
      if ask "Install Docker (apt package docker.io) and add ${USER} to the docker group?"; then
        need_sudo; run $SUDO apt-get update -qq; run $SUDO apt-get install -y -qq docker.io || apt_fail docker.io
        run $SUDO usermod -aG docker "$USER"; [ "$DRY" = 1 ] || DOCKER="$SUDO docker"   # a dry run must not wait for a sudo password
      else die "Kindi needs Docker: https://docs.docker.com/engine/install/"; fi ;;
    *) die "install Docker for ${OS_ID} (https://docs.docker.com/engine/install/), then run this again" ;;
  esac
fi
if [ "$PODMAN" = 0 ] && [ "$DRY" = 0 ] && ! docker info >/dev/null 2>&1; then
  if sudo -n docker info >/dev/null 2>&1 || { need_sudo; $SUDO docker info >/dev/null 2>&1; }; then
    DOCKER="sudo docker"; warn "your user cannot use Docker yet (log out and in after 'usermod -aG docker'); using sudo docker"
  elif [ "$IS_WSL" = 1 ]; then
    die "Docker does not answer. Under WSL2, Docker needs systemd ([boot] systemd=true in /etc/wsl.conf, then 'wsl --terminate <distribution>' in Windows) or Docker Desktop's WSL integration. install.ps1 sets this up."
  else die "Docker does not answer (is the daemon running? 'sudo systemctl start docker')"; fi
fi
[ "$PODMAN" = 1 ] || ok "Docker $(docker --version 2>/dev/null | awk '{print $3}' | tr -d ,)"
# rootless Docker maps the container's root to this user: '-u' would make /data read-only, and the daemon is a user service
ROOTLESS=0
if [ "$PODMAN" = 1 ]; then
  # rootless Podman maps the container's root to this user, as rootless Docker does
  if [ "$DRY" = 0 ] && [ "$(podman info --format '{{.Host.Security.Rootless}}' 2>/dev/null)" = true ]; then
    ROOTLESS=1; ok "rootless Podman: the containers run as your user (-u 0:0 inside)"
  fi
elif [ "$DRY" = 0 ] && $DOCKER info -f '{{println .SecurityOptions}}' 2>/dev/null | grep -q rootless; then
  ROOTLESS=1; ok "rootless Docker: the containers run as your user without '-u'"
fi
restart_docker() {
  if [ "$PODMAN" = 1 ]; then return 0
  elif [ "$ROOTLESS" = 1 ]; then run systemctl --user restart docker; else run $SUDO systemctl restart docker; fi
}

GPU_MODE=none
if [ "$NG" -gt 0 ] && [ "$GPU" != cpu ] && [ "$PODMAN" = 1 ]; then
  # Podman gives NVIDIA cards through CDI (--device nvidia.com/gpu=all), not --gpus
  if ls /etc/cdi/nvidia.yaml /var/run/cdi/nvidia.yaml >/dev/null 2>&1; then
    GPU_MODE=cdi; ok "NVIDIA CDI file found: the container gets the GPUs with --device nvidia.com/gpu=all"
  elif command -v nvidia-ctk >/dev/null; then
    if ask "Make the NVIDIA CDI file /etc/cdi/nvidia.yaml (sudo nvidia-ctk cdi generate)?"; then
      need_sudo; run $SUDO mkdir -p /etc/cdi; run $SUDO nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml >/dev/null && GPU_MODE=cdi
    fi
    [ "$GPU_MODE" = cdi ] || die "Podman needs the CDI file for the NVIDIA cards: sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml"
  else
    die "Podman needs the NVIDIA container toolkit for the cards (nvidia-ctk cdi generate); install it, or use --gpu cpu (docs/CONTAINERS.md, Podman)"
  fi
elif [ "$NG" -gt 0 ] && [ "$GPU" != cpu ]; then
  if [ "$IS_WSL" = 1 ] && [ "$DRY" = 0 ] && $DOCKER info -f '{{.OperatingSystem}}' 2>/dev/null | grep -q 'Docker Desktop'; then
    GPU_MODE=toolkit; ok "Docker Desktop (WSL2): the container gets the GPUs with --gpus"
  # the toolkit binaries must be present: a daemon.json that only names an nvidia runtime (some VM images) is not enough,
  # and --gpus then fails with 'could not select device driver "" with capabilities: [[gpu]]' (0.7 RC test)
  elif command -v nvidia-ctk >/dev/null || command -v nvidia-container-runtime >/dev/null || command -v nvidia-container-toolkit >/dev/null; then
    GPU_MODE=toolkit; ok "NVIDIA container toolkit found: the container gets the GPUs with --gpus"
  else
    warn "the NVIDIA container toolkit is not installed"
    if [ "$OS_ID" = ubuntu ] || [ "$OS_ID" = debian ]; then
      if ask "Install the NVIDIA container toolkit (NVIDIA's apt repository)?"; then
        need_sudo
        run sh -c "curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | $SUDO gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg"
        run sh -c "curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | $SUDO tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null"
        run $SUDO apt-get update -qq; run $SUDO apt-get install -y -qq nvidia-container-toolkit || apt_fail nvidia-container-toolkit
        if [ "$ROOTLESS" = 1 ]; then run nvidia-ctk runtime configure --runtime=docker --config="$HOME/.config/docker/daemon.json"
        else run $SUDO nvidia-ctk runtime configure --runtime=docker; fi
        restart_docker
        GPU_MODE=toolkit
      fi
    fi
    if [ "$GPU_MODE" = none ] && [ "$IS_WSL" = 1 ]; then
      die "under WSL2 a container reaches the GPU only through the NVIDIA container toolkit or Docker Desktop. Install one of them (install.ps1 does), or use --gpu cpu."
    fi
    if [ "$GPU_MODE" = none ]; then
      GPU_MODE=passthrough; info "Kindi passes the GPU devices and the driver libraries to the container itself instead"
    fi
  fi
fi
if [ "$NA" -gt 0 ] && [ "$GPU" != cpu ]; then
  # ROCm itself is in the image: the host needs the amdgpu driver's /dev/kfd and /dev/dri render nodes only
  if [ -c /dev/kfd ] && ls /dev/dri/renderD* >/dev/null 2>&1; then
    ok "AMD compute devices /dev/kfd and /dev/dri found: the container gets them with --device (no ROCm install on the host)"
  else
    warn "/dev/kfd or /dev/dri/renderD* is missing: the AMD GPU cannot be used (is the amdgpu driver loaded? 'lsmod | grep amdgpu')"
    NA=0
  fi
fi

# The Radeon 780M (gfx1103) resets under long GPU work when the driver preempts a running kernel (CWSR). The kernel
# option amdgpu.cwsr_enable=0 turns that preemption off; with it, the long-prompt tests that reset the GPU passed.
check_cwsr() {
  [ "$IS_WSL" = 1 ] && return 0
  local v; v=$(cat /sys/module/amdgpu/parameters/cwsr_enable 2>/dev/null || echo "?")
  [ "$v" = 0 ] && { ok "amdgpu.cwsr_enable=0 is set (the 780M needs it for long prompts)"; return 0; }
  warn "the kernel option amdgpu.cwsr_enable=0 is not set (cwsr_enable=${v})."
  info "Without it, the Radeon 780M can reset during long prompts (8K tokens and more), and the server restarts."
  info "The option turns off one form of GPU preemption. To undo it, remove it from the kernel command line and reboot."
  if [ ! -f /etc/default/grub ] || ! command -v update-grub >/dev/null; then
    info "To set it: add amdgpu.cwsr_enable=0 to the kernel command line and reboot."; return 0; fi
  [ "$AUTO" = 1 ] && { info "not changed (--auto never changes the kernel; run without --auto to set it)"; return 0; }
  [ "$DRY" = 1 ] && { info "Add amdgpu.cwsr_enable=0 to GRUB? (dry run: no)"; return 0; }
  local a=""   # never answered by --yes: this changes the kernel command line
  if [ -r /dev/tty ]; then read -r -p "    Add amdgpu.cwsr_enable=0 to /etc/default/grub now (you reboot afterwards)? [y/N] " a < /dev/tty || true; fi
  [ "$a" = y ] || [ "$a" = Y ] || [ "$a" = yes ] || { info "not changed"; return 0; }
  need_sudo
  if grep -q 'amdgpu.cwsr_enable=' /etc/default/grub; then ok "the option is already in /etc/default/grub (reboot to use it)"; return 0; fi
  run $SUDO cp /etc/default/grub "/etc/default/grub.kindi-$(date +%Y%m%d%H%M%S)"
  run $SUDO sed -i 's/^GRUB_CMDLINE_LINUX_DEFAULT="\(.*\)"/GRUB_CMDLINE_LINUX_DEFAULT=" amdgpu.cwsr_enable=0"/' /etc/default/grub
  run $SUDO update-grub
  ok "set; reboot to use it (Kindi works before the reboot, but long prompts can reset the GPU)"
}

# ------------------------------------------------------------------------------------------------ 3. setup
step "Choose the setup" "Every setup that Kindi supports on this machine, the recommended one first (docs/CARDS.md). One server per card, or several."
pick_card() {     # the free NVIDIA GPU with the most memory (first on a tie); every card busy: the largest
  local best="" k
  for k in $(seq 0 $((NG - 1))); do
    [ "${GBUSY[$k]:-0}" = 1 ] && continue
    { [ -z "$best" ] || [ "${GMEM[$k]}" -gt "${GMEM[$best]}" ]; } && best=$k
  done
  if [ -z "$best" ]; then best=0; for k in $(seq 0 $((NG - 1))); do [ "${GMEM[$k]}" -gt "${GMEM[$best]}" ] && best=$k; done; fi
  echo $best
}
card_k() { local k; for k in $(seq 0 $((NG - 1))); do [ "${GIDX[$k]}" = "$1" ] && { echo "$k"; return 0; }; done; return 1; }
card_class() {    # NVIDIA card position -> tc | pascal8 | p100 | maxwell | kepler
  local V=${GMEM[$1]} c=${GCC[$1]/./}
  if [ "$c" -ge 80 ] && [ "$V" -ge 9500 ]; then echo tc
  elif [ "$c" -ge 61 ] && [ "$V" -ge 7500 ]; then echo pascal8
  elif [ "$c" -eq 60 ] && [ "$V" -ge 12000 ]; then echo p100     # Tesla P100 (sm_60, no dp4a): docs/CARDS.md
  elif [ "$c" -lt 50 ]; then echo kepler
  else echo maxwell; fi
}
# Nanbeige 33B: the engine puts its layers in order on 1..N cards. The cards together must hold the 13.1 GB of
# weights, the K/V of a short context and about 700 MiB on each card. sm_80 and later only in 0.4.0 (sm_61 reads
# prompts in 8-token passes there and is not tested on a Pascal card)
NB_MIB=15500; NB_CARD_MIB=700
nb_cards() {      # NVIDIA card positions (candidates) -> the fewest of them, largest first, that hold Nanbeige
  local k got="" n=0 have=0 order
  order=$(for k in "$@"; do { [ "${GCC[$k]/./}" -ge 80 ] || [ "${GCC[$k]/./}" -eq 60 ]; } 2>/dev/null && echo "${GMEM[$k]} $k"; done | sort -k1,1nr -k2,2n | awk '{print $2}')
  for k in $order; do
    got="${got:+$got,}${GIDX[$k]}"; n=$((n + 1)); have=$((have + ${GMEM[$k]}))
    [ "$have" -ge $((NB_MIB + NB_CARD_MIB * n)) ] && { echo "$got"; return 0; }
  done
  return 1
}
is27b() { [ "$1" = 27b ] || [ "$1" = bonsai25-27b ]; }   # the two Bonsai 27B checkpoints share every engine and profile
# Qwen4-35B-A3B and its TableFree file on one NVIDIA card: the menu lists them after the card's own models, with the
# class of setup the engine will run; kindi plan places the one chosen (as --model qwen4 / qwen4tf does). The same
# rule as kindi/place.py menu_offer (tests/test_install_menu_qwen4.py compares the two): the card rules of kindi plan
# (sm_50+, 6000 / 4000 MiB), MemTotal of 47,000 / 23,000 MiB, and memfit's page-lock (experts + 15,258 MiB) and
# staged-stream (experts + 1,049 MiB, at least 32,424 MiB) RAM on an sm_80+ card that does not hold every expert.
declare -A MOE_ONE MOE_RAM MOE_ALL MOE_EXP MOE_TAB
MOE_ONE=([qwen4]=6000 [qwen4tf]=4000); MOE_RAM=([qwen4]=47000 [qwen4tf]=23000); MOE_ALL=([qwen4]=23000 [qwen4tf]=18000)
MOE_EXP=([qwen4]=17261 [qwen4tf]=12016); MOE_TAB=([qwen4]=11444 [qwen4tf]=0)
MOE_HEADROOM=15258; MOE_STAGE_KEEP=1049; MOE_STAGE_FLOOR=32424
moe_class() {     # model VRAM_MiB sm RAM_MiB AVAIL_MiB -> "yes|class" or "no|why"
  local m=$1 V=$2 c=$3 ram=$4 av=$5 e floor
  [ "$c" -lt 50 ] && { echo "no|needs a card with compute capability 5.0 or later"; return; }
  [ "$V" -lt "${MOE_ONE[$m]}" ] && { echo "no|needs ${MOE_ONE[$m]} MiB of card memory"; return; }
  [ "$ram" -lt "${MOE_RAM[$m]}" ] && { echo "no|needs $([ "$m" = qwen4 ] && echo 48 || echo 24) GB of RAM"; return; }
  [ "$V" -ge "${MOE_ALL[$m]}" ] && { echo "yes|every expert on the card"; return; }
  [ "$c" -lt 80 ] && { echo "yes|hot experts on the card, the others on the CPU"; return; }
  av=$((av - ${MOE_TAB[$m]})); e=${MOE_EXP[$m]}
  [ "$av" -ge $((e + MOE_HEADROOM)) ] && { echo "yes|hot experts on the card, prompt experts streamed from page-locked RAM"; return; }
  floor=$((e + MOE_STAGE_KEEP)); [ "$floor" -lt "$MOE_STAGE_FLOOR" ] && floor=$MOE_STAGE_FLOOR
  [ "$av" -ge "$floor" ] && { echo "yes|hot experts on the card, prompt experts streamed through RAM stages"; return; }
  echo "yes|hot experts on the card, prompt experts on the CPU (slower prompt reads)"
}
moe_offers() {    # NVIDIA card position -> "model|class" lines for the Qwen4 models the menu lists on it
  local m r
  for m in qwen4 qwen4tf; do
    r=$(moe_class "$m" "${GMEM[$1]}" "${GCC[$1]/./}" "$RAM_MB" "${AVAIL_MB:-$RAM_MB}")
    [ "${r%%|*}" = yes ] && echo "$m|${r#*|}"
  done
  return 0
}
card_models() {   # NVIDIA card position -> the models that run on it, the best first; Bonsai 2.5 follows each 27B (#91)
  card_models_base "$1" | sed 's/\(^\| \)27b\( \|$\)/\127b bonsai25-27b\2/'
}
card_models_base() {
  local V=${GMEM[$1]}
  case "$(card_class "$1")" in
    tc|pascal8) if [ "$V" -ge 5800 ]; then echo "27b lightning nemotron 9b 4b 2b"; else echo "27b nemotron 9b 4b 2b"; fi ;;
    p100) echo "27b lightning 9b 4b 2b" ;;
    # Kepler: Lightning on the 12 GB cards (Quadro K6000); no Nemotron Bolt
    kepler) if [ "$V" -ge 11000 ]; then echo "27b lightning 9b 4b 2b"; elif [ "$V" -ge 3800 ]; then echo "9b 4b 2b"
            elif [ "$V" -ge 1900 ]; then echo "4b 2b"; else echo "2b"; fi ;;
    *) if [ "$V" -ge 3800 ]; then echo "9b nemotron 4b 2b"; elif [ "$V" -ge 3300 ]; then echo "4b nemotron 2b"
       elif [ "$V" -ge 1900 ]; then echo "4b 2b"; else echo "2b"; fi ;;
  esac
}
pair_ok() {       # two NVIDIA card positions -> 0 if they run a model split over both (tensor parallel)
  local a=$1 b=$2
  [ "${GCC[$a]/./}" -ge 50 ] && [ "${GCC[$a]/./}" -lt 61 ] && [ "${GCC[$b]/./}" -ge 50 ] && [ "${GCC[$b]/./}" -lt 61 ] \
    && [ "${GMEM[$a]}" -ge 3800 ] && [ "${GMEM[$b]}" -ge 3800 ]
}
find_pair() {     # -> "a b": the first two NVIDIA card positions that run one model together, two cards of the same
  # name first (two Quadro M4000s next to a Tesla K80 and a K420: not cards 0 and 1). Memory sizes of one model can
  # differ by a few MiB (8118 and 8127 MiB), so the name decides.
  local a b same
  for same in 1 0; do
    for a in $(seq 0 $((NG - 1))); do
      for b in $(seq $((a + 1)) $((NG - 1))); do
        [ "$same" = 1 ] && [ "${GNAME[$a]}" != "${GNAME[$b]}" ] && continue
        [ "${GBUSY[$a]:-0}" = 1 ] || [ "${GBUSY[$b]:-0}" = 1 ] && continue
        pair_ok "$a" "$b" && { echo "$a $b"; return 0; }
      done
    done
  done
  return 1
}
amd_models() {    # AMD GPU position -> the models that run on it, the best first
  local V=${AMEM[$1]} m=""
  if [[ "${AGFX[$1]}" == gfx115* || "${AGFX[$1]}" == gfx103* ]]; then
    # RDNA 3.5 (the Radeon 840M) and RDNA2 (the Radeon PRO W6800): the Ternary-Bonsai-2 models were measured; Nemotron was not
    [ "$V" -ge 12000 ] && m="27b"
    [ "$V" -ge 4000 ] && m="$m 9b"
    [ "$V" -ge 2500 ] && m="$m 4b"
    echo "$m 2b"; return 0
  fi
  # the 1.0 models (kindi-rocm image, HIP engines): the card memory (GTT on the 780M) for the weights and a 16K
  # context, and the host RAM to read the file once (its size and about 4 GB)
  local big=""
  [ "$V" -ge 23000 ] && [ "$RAM_MB" -ge 26000 ] && big="a3b ornith"
  # Qwen4-35B-A3B: its 33 GB GGUF is read once and the 12 GB n-gram table stays in host RAM (docs/A3B.md: 48 GB or more)
  [ "$V" -ge 23000 ] && [ "$RAM_MB" -ge 48000 ] && big="$big qwen4"
  [ "$V" -ge 19000 ] && [ "$RAM_MB" -ge 21000 ] && big="$big qwen38-27b inkling"
  if [[ "${AGFX[$1]}" == gfx120* ]]; then    # RDNA4: the 1.0 models only (the Bonsai and Nemotron engines are not yet tested)
    echo "$big"; return 0
  fi
  [ "$V" -ge 12000 ] && [ "$RAM_MB" -ge 24000 ] && m="27b"
  [ "$V" -ge 6000 ] && m="$m nemotron"
  echo "$m $big 2b"
}
model_label() {
  case "$1" in
    27b) echo "Ternary-Bonsai-2 27B" ;;
    bonsai25-27b) echo "Ternary-Bonsai-2.5 27B" ;;
    nemotron) echo "NVIDIA Nemotron 3.5 Bolt E4B" ;;
    lightning) echo "Nemotron 3.5 Lightning 30B-A3B (ternary)" ;;
    nanbeige) echo "AH-Nanbeige4.3-33B IQ3_XXS" ;;
    flashnext) echo "Qwen3.8-Flash-Next" ;;
    a3b) echo "Qwen3.6-35B-A3B" ;;
    ornith) echo "Ornith-1.5-35B-A3B" ;;
    qwen4) echo "Qwen4-35B-A3B" ;;
    qwen4tf) echo "Qwen4-35B-A3B-TableFree" ;;
    qwen38-27b) echo "Qwen3.8-27B" ;;
    inkling) echo "Inkling-2-Mini" ;;
    *) echo "Ternary-Bonsai-2 ${1^^}" ;;
  esac
}
# A setup is one or more servers. Each server is "backend|model|cards", where cards is a card list ("0,1": one model
# split over both), "kind:0 3 5" (any free card of this kind: each pick takes the next one) or "" (the CPU).
short() { case "$1" in bonsai25-27b) echo "Bonsai 2.5 27B" ;; nemotron) echo Nemotron ;; lightning) echo Lightning ;; nanbeige) echo Nanbeige ;; a3b) echo A3B ;; ornith) echo Ornith ;; qwen4) echo Qwen4 ;; qwen4tf) echo "Qwen4 TableFree" ;; qwen38-27b) echo Qwen3.8-27B ;; inkling) echo Inkling ;; *) echo "${1^^}" ;; esac; }
CFG=()            # the servers of each setup, separated by ";"
CFG_N=()          # the label of each setup
add_cfg() { CFG+=("$1"); CFG_N+=("$2"); }
want() { [ "$MODEL" = auto ] || [ "$MODEL" = "$1" ]; }
SINGLE=()         # the single-server setups (for the all-cards setup)
PAIR=""          # two NVIDIA cards that run one model together
# H4, "will it work": what the installer offers on each card, before anything is downloaded, and whether anyone ran
# that card. TESTED_RE is the list of cards that docs/CARDS.md has measurements or a user report for (the same list as
# TESTED_RE in kindi/cards.py); any other card is untested: its models come from its compute capability and memory.
TESTED_RE='K420|K1200|K6000|M5000|GTX 1080$|GTX 1070$|P100|V100|GTX 1650 SUPER|RTX 2060|RTX 3060|RTX 3080|RTX 3090|CMP 170HX|RTX (40|50)[0-9]0'
will_it_work() {
  local k how big=0
  for k in $(seq 0 $((NG - 1))); do
    if printf '%s' "${GNAME[$k]}" | grep -Eq "$TESTED_RE"; then how="tested (docs/CARDS.md)"
    else how="untested: expected to work from its architecture (sm_${GCC[$k]/./}, ${GMEM[$k]} MiB); run kindi verify after the install"; fi
    info "will it work: GPU ${GIDX[$k]} (${GNAME[$k]}) runs: $(card_models "$k" | sed 's/ /, /g'); ${how}"
    case " $(card_models "$k") " in *" 27b "*) big=1 ;; esac
  done
  # U1: the host side of the same question (docs/MACHINES.md): the 27B's first start needs about 14 GB of free RAM
  # and 19 GB of disk; the 2B, 4B and 9B need far less
  if [ "${big:-0}" = 1 ]; then
    if [ "$AVAIL_MB" -lt 14336 ]; then warn "the 27B's first start needs about 14 GB of free RAM; $((AVAIL_MB / 1024)) GB is free now (a smaller model is not affected)"
    else info "host: $((AVAIL_MB / 1024)) GB of RAM free, enough for the 27B's first start (about 14 GB)"; fi
    if [ "$FREE_DISK" -lt 19000000000 ]; then warn "the 27B needs about 19 GB of disk; $(human "$FREE_DISK") is free for ${DIR}"; fi
  fi
}
[ "$NG" -gt 0 ] && will_it_work || true
if [ "$GPU" != cpu ]; then
  if [ "$NG" -gt 0 ]; then
    if [[ "$GPU" == *,* ]]; then pa=$(card_k "${GPU%%,*}") || die "no NVIDIA GPU ${GPU%%,*}"; pb=$(card_k "${GPU##*,}") || die "no NVIDIA GPU ${GPU##*,}"
    elif [ "$NG" -ge 2 ] && { [ "$GPU" = auto ] || [ "$GPU" = all ]; } && [ "${KINDI_NO_PAIR:-0}" != 1 ] && pp=$(find_pair); then
      pa=${pp% *}; pb=${pp#* }
    else pa=""; pb=""; fi
    PAIR=""
    if [ -n "$pa" ] && pair_ok "$pa" "$pb"; then
      PAIR="${GIDX[$pa]},${GIDX[$pb]}"
      want 27b && add_cfg "cuda|27b|$PAIR" "$(model_label 27b) on GPUs ${PAIR}, split over both cards"
      want bonsai25-27b && add_cfg "cuda|bonsai25-27b|$PAIR" "$(model_label bonsai25-27b) on GPUs ${PAIR}, split over both cards"
      want nemotron && add_cfg "cuda|nemotron|$PAIR" "$(model_label nemotron) on GPUs ${PAIR}, split over both cards"
    elif [[ "$GPU" == *,* ]] && ! { want nanbeige && nb_cards "$pa" "$pb" >/dev/null; }; then die "GPUs ${GPU} cannot run one model together (two Maxwell cards of 4 GB, such as two K1200s, can; Nanbeige 33B needs sm_80 cards or Tesla P100s with 16.2 GB in total, plus 0.7 GB for each more card)"
    fi
    if [[ "$GPU" != *,* ]] && [[ "$GPU" != amd* ]]; then
      # one card: the card with the most memory first, then each other kind of card. A setup on a kind of card
      # takes any free card of that kind, so "1,1" runs setup 1 on two such cards.
      # (with one card, grep finds nothing and exits 1: pipefail would stop the installer here)
      if [ "$GPU" = auto ] || [ "$GPU" = all ]; then
        best=$(pick_card)
        order="$best $(for k in $(seq 0 $((NG - 1))); do if [ "$k" != "$best" ] && [ "${GBUSY[$k]:-0}" != 1 ]; then echo "$k"; fi; done | tr '\n' ' ')"
      else order=$(card_k "$GPU") || die "no NVIDIA GPU ${GPU}"; fi
      seen="|"
      for k in $order; do
        kind="${GNAME[$k]}/${GMEM[$k]}"; case "$seen" in *"|$kind|"*) continue ;; esac; seen="$seen$kind|"
        same=""; for j in $order; do [ "${GNAME[$j]}/${GMEM[$j]}" = "$kind" ] && same="$same ${GIDX[$j]}"; done; same=${same# }
        n=$(echo "$same" | wc -w)
        where="GPU ${GIDX[$k]} (${GNAME[$k]})"; [ "$n" -gt 1 ] && where="one ${GNAME[$k]} (GPUs ${same// /,}: ${n} cards)"
        first=1
        for m in $(card_models "$k"); do
          want "$m" || continue
          add_cfg "cuda|$m|kind:$same" "$(model_label "$m") on ${where}"
          [ "$first" = 1 ] && SINGLE+=("cuda|$m|kind:$same|$n") && first=0
        done
        # the Qwen4 models (moe_offers), after the card's own: kindi plan places the one chosen (--model does that
        # directly, so only the automatic list shows them)
        if [ "$MODEL" = auto ]; then
          while IFS='|' read -r m cls; do
            [ -n "$m" ] && add_cfg "fn|$m|kind:$same" "$(model_label "$m") on ${where}: ${cls}"
          done < <(moe_offers "$k")
        fi
      done
    fi
  fi
  if [ "$NG" -gt 0 ] && want nanbeige && [[ "$GPU" != amd* ]]; then
    case "$GPU" in auto|all) cand=$(seq 0 $((NG - 1))) ;; *,*) cand="$pa $pb" ;; *) cand=$(card_k "$GPU") || cand="" ;; esac
    if nbc=$(nb_cards $cand); then
      add_cfg "cuda|nanbeige|$nbc" "$(model_label nanbeige) on GPU$([[ "$nbc" == *,* ]] && echo "s ${nbc}, layers split over the cards" || echo " ${nbc}")"
    fi
  fi
  if [ "$NA" -gt 0 ] && { [ "$GPU" = auto ] || [ "$GPU" = all ] || [[ "$GPU" == amd* ]]; }; then
    k=${GPU#amd}; case "$k" in ''|auto|all) k=0 ;; esac
    [ "$k" -lt "$NA" ] || die "no AMD GPU ${k}"
    first=1
    [ -n "$(amd_models "$k" | tr -d ' ')" ] || warn "AMD GPU ${k} (${ANAME[$k]}, ${AMEM[$k]} MiB): no model fits it: the 1.0 models need about 19 GB (Qwen3.8-27B, Inkling-2-Mini) or 23 GB (Qwen3.6-35B-A3B, Ornith-1.5) of card memory$([[ "${AGFX[$k]}" == gfx120* ]] && echo ", and the Bonsai models are not yet tested on RDNA4")"
    for m in $(amd_models "$k"); do
      want "$m" || continue
      add_cfg "rocm|$m|a$k" "$(model_label "$m") on AMD GPU ${k} (${ANAME[$k]})"
      [ "$first" = 1 ] && SINGLE+=("rocm|$m|a$k|1") && first=0
    done
  fi
fi
# The CPU engine runs the 2B, 4B and 9B (kindi/cpu.py). The 2B is listed first (the fastest); the 4B needs about
# 6 GB of RAM for the server and the 9B about 12 GB (the weights, the K/V cache and the prompt cache). The 27B and
# the MoE models have no CPU engine.
for m in 2b 4b 9b; do
  want "$m" || continue
  need=$(case "$m" in 2b) echo 4 ;; 4b) echo 6 ;; 9b) echo 12 ;; esac)
  if [ "$((RAM_MB / 1024))" -lt "$need" ]; then
    [ "$MODEL" = "$m" ] && warn "the $(model_label "$m") on the CPU needs about ${need} GB of RAM; this machine has $((RAM_MB / 1024)) GB"
    continue
  fi
  add_cfg "cpu|$m|" "$(model_label "$m") on the CPU ($CORES threads; slow, no GPU needed)"
done
[ "${#CFG[@]}" -gt 0 ] || [ "$MODEL" = flashnext ] || [ "$MODEL" = a3b ] || [ "$MODEL" = ornith ] || [ "$MODEL" = qwen4 ] || [ "$MODEL" = qwen4tf ] || [ "$PLAN_MODE" = 1 ] || die "model '${MODEL}' does not run on the selected hardware$([ "$GPU" = cpu ] && echo " (the CPU engine runs the 2B, 4B and 9B)") (run without --model to see what does)"
# the all-cards setup: the best model on every card (a pair that runs one model together counts as one); first
# when the machine has more than one GPU that is not in such a pair
if [ "$GPU" = auto ] || [ "$GPU" = all ]; then
  srv=""; lab=""; cnt=0
  if [ -n "$PAIR" ]; then srv="${CFG[0]}"; IFS='|' read -r b m c <<< "${CFG[0]}"; lab="$(short "$m") on GPUs ${PAIR} (split)"; cnt=1; fi
  for s in ${SINGLE[@]+"${SINGLE[@]}"}; do
    IFS='|' read -r b m c n <<< "$s"
    for x in ${c#kind:}; do
      [ -n "$PAIR" ] && case ",$PAIR," in *",$x,"*) continue ;; esac
      [ "$b" = rocm ] && x=$c
      srv="${srv:+$srv;}$b|$m|$x"; cnt=$((cnt + 1))
      lab="${lab:+$lab + }$(short "$m") on $([ "$b" = rocm ] && echo "AMD GPU ${x#a}" || echo "GPU $x")"
      [ "$b" = rocm ] && break
    done
  done
  if [ "$cnt" -ge 2 ]; then CFG=("$srv" "${CFG[@]}"); CFG_N=("every GPU, one server each: ${lab}" "${CFG_N[@]}"); fi
fi

SEL=1
[ "$PLAN_MODE" = 1 ] && CHOICE=skip
show_list() { for i in "${!CFG[@]}"; do info "$([ "$i" = 0 ] && echo "${G}" )$((i + 1))) ${CFG_N[$i]}$([ "$i" = 0 ] && echo " (recommended)${N}")"; done; }
if [ "$CHOICE" = skip ]; then :                 # the servers come from the plan
elif [ -n "$CHOICE" ]; then SEL=$CHOICE; show_list
elif [ "${#CFG[@]}" -gt 1 ] && [ "$AUTO" = 0 ] && [ "$YES" = 0 ] && [ "$DRY" = 0 ] && [ -r /dev/tty ]; then
  show_list
  info "One number for one server, or several for several servers: \"3,8\" runs setups 3 and 8 side by side,"
  info "\"5x2\" runs setup 5 on two cards of that kind."
  read -r -p "    Choose [1]: " SEL < /dev/tty || true; SEL=${SEL:-1}
else
  show_list
  [ "${#CFG[@]}" -gt 1 ] && info "taking setup 1$([ "$AUTO" = 1 ] && echo " (--auto)")$([ "$YES" = 1 ] && echo " (--yes)"); --config N (or N,M or NxK) chooses others"
fi

# a Qwen4 setup from the menu (moe_offers): it runs alone, placed by kindi plan on the chosen card (as --model)
FN_USE=""
for part in ${SEL//,/ }; do
  num=${part%%x*}
  [[ "$num" =~ ^[0-9]+$ ]] && [ "$num" -ge 1 ] && [ "$num" -le "${#CFG[@]}" ] || continue
  IFS='|' read -r b m c <<< "${CFG[$((num - 1))]}"
  [ "$b" = fn ] || continue
  [ "$part" = "$SEL" ] && [[ "$part" != *x* ]] || die "$(model_label "$m") runs as the only server: choose ${num} by itself"
  MODEL=$m; FN_USE=${c#kind:}; FN_USE=${FN_USE%% *}
  info "$(model_label "$m"): kindi plan places it on GPU ${FN_USE}"
done
# the servers: give each its cards, a container name and a port
SV_B=(); SV_M=(); SV_C=(); SV_NAME=(); SV_PORT=(); USED="|"
port_free() { ! { ss -ltnH 2>/dev/null | awk '{print $4}' | grep -E "[:.]$1\$" >/dev/null; }; }
port_ok() {       # free, or held by one of this installer's servers (it is replaced)
  port_free "$1" && return 0
  local h; h=$($DOCKER ps --format '{{.Names}} {{.Ports}}' 2>/dev/null | awk -v p=":$1->" 'index($0, p) {print $1}')
  [ -n "$h" ] && case " $OURS $NAME " in *" $h "*) return 0 ;; esac
  return 1
}
OURS=""; [ -f "$STATE" ] && OURS=$(sed -n 's/.*"container": "\([^"]*\)".*/\1/p' "$STATE" | tr '\n' ' ')
next_port=$PORT
PLAN="$DIR/plan.json"; DSV_PLAN=0
if [ "$PLAN_MODE" = 1 ] && [ "$DRY" = 1 ]; then      # --dry-run: the plan goes to a temporary file
  PLAN=$(mktemp "${TMPDIR:-/tmp}/kindi-plan.XXXXXX.json"); trap 'rm -f "$PLAN"' EXIT
fi
# the Kindi source, early: kindi plan runs from it (in step 4 the image is built from the same folder)
kplan() { PYTHONPATH="$SRC" python3 -m kindi.place "$@"; }
AMD_PICK=0; [[ "$GPU" == amd* ]] || { [ "$NG" = 0 ] && [ "$NA" -gt 0 ]; } && AMD_PICK=1
if { [ "$MODEL" = flashnext ] || [ "$MODEL" = a3b ] || [ "$MODEL" = ornith ] || [ "$MODEL" = qwen4 ] || [ "$MODEL" = qwen4tf ]; } && [ "$PLAN_MODE" = 0 ] && [ "$AMD_PICK" = 0 ]; then
  PLAN_MODE=1; FN_AUTO=1           # Flash-Next, Qwen3.6-35B-A3B, Ornith-1.5: kindi plan picks its cards (docs/FLASHNEXT.md)
fi
if [ "$PLAN_MODE" = 1 ]; then
  command -v python3 >/dev/null || die "--place, --plan and Flash-Next need python3 on this machine"
  src_dir
  [ -f "$SRC/kindi/place.py" ] || die "the Kindi source in ${SRC} has no kindi/place.py (a Kindi 0.7.0 source is needed for --place)"
  mkdir -p "$DIR"
  if [ -n "$PLAN_IN" ]; then
    [ -f "$PLAN_IN" ] || die "no plan file ${PLAN_IN}"
    [ "$(cd "$(dirname "$PLAN_IN")" && pwd)/$(basename "$PLAN_IN")" = "$PLAN" ] || cp "$PLAN_IN" "$PLAN"
    [ "$DRY" = 1 ] || mkdir -p "$DIR"
    kplan --check "$PLAN" || die "the plan ${PLAN_IN} does not fit the cards in this machine (see above; kindi plan makes a new one)"
    kplan --show "$PLAN" | sed 's/^/    /'
  else
    if [ "${FN_AUTO:-0}" = 1 ]; then where=(--model "$MODEL" ${FN_USE:+--use "$FN_USE"}); else where=(--place "${PLACE[@]}"); fi
    kplan "${where[@]}" --name "$NAME" --port-base "$PORT" --front-port "$ROUTE_PORT" --out "$PLAN.new" > "$PLAN.log" 2>&1 || { sed 's/^/    /' "$PLAN.log"; rm -f "$PLAN.log"; die "--place: see above"; }
    sed 's/^/    /' "$PLAN.log"; rm -f "$PLAN.log"
    mv "$PLAN.new" "$PLAN"
  fi
  # the plan's servers -> the installer's server list (the card numbers of nvidia-smi now, from the UUIDs)
  while IFS='|' read -r m c nm pt; do
    [ -n "$m" ] || continue
    if [ "$m" = dsv41 ]; then DSV_PLAN=1; continue; fi
    if [ "$m" = flashnext ] || [ "$m" = a3b ] || [ "$m" = ornith ] || [ "$m" = qwen4 ] || [ "$m" = qwen4tf ]; then FN_PLAN=1; FN_MODEL=$m; continue; fi
    SV_B+=("cuda"); SV_M+=("$m"); SV_C+=("$c"); SV_NAME+=("$nm"); SV_PORT+=("$pt")
    for x in ${c//,/ }; do USED="$USED$x|"; done
  done < <(python3 -c '
import json, subprocess, sys
p = json.load(open(sys.argv[1]))
now = {}
try:
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], stdout=subprocess.PIPE,
                         universal_newlines=True).stdout
    for line in out.splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) >= 2:
            now[f[1]] = f[0]
except OSError:
    pass
for s in p["servers"]:
    cards = [s["main"]] + s["experts"] if s["engine"] == "dsv41" else s["cards"]
    print("%s|%s|%s|%d" % (s["model"], ",".join(now.get(u, u) for u in cards), s["name"], s["port"]))
' "$PLAN")
  [ "${#SV_B[@]}" -gt 0 ] || [ "$DSV_PLAN" = 1 ] || [ "${FN_PLAN:-0}" = 1 ] || die "the plan has no server"
  if [ "${#SV_B[@]}" = 0 ] && [ "${FN_PLAN:-0}" = 1 ] && [ "$DSV_PLAN" = 0 ]; then
    step "$(model_label "${FN_MODEL:-flashnext}") (native install)" "The plan has only the $(model_label "${FN_MODEL:-flashnext}") server: tools/install_flashnext.sh installs it with the plan's cards."
    native_runtime_note "$(model_label "${FN_MODEL:-flashnext}")"
    bash "$SRC/tools/install_flashnext.sh" --model "${FN_MODEL:-flashnext}" --plan "$PLAN" --dir "$DIR/${FN_MODEL:-flashnext}" $([ "$YES" = 1 ] && echo --yes) \
      $([ "$DRY" = 1 ] && echo --dry-run) $([ "${NO_MTP:-0}" = 1 ] && echo --no-mtp)
    exit $?
  fi
  if [ "${#SV_B[@]}" = 0 ]; then
    step "DeepSeek V4.1 Flash (native install)" "The plan has only the DeepSeek server: tools/install_dsv41.sh installs it with the plan's cards."
    native_runtime_note "DeepSeek V4.1 Flash"
    bash "$SRC/tools/install_dsv41.sh" --plan "$PLAN" $([ "$YES" = 1 ] && echo --yes) $([ "$DRY" = 1 ] && echo --dry-run)
    exit $?
  fi
  SEL=""
fi
for part in ${SEL//,/ }; do
  num=${part%%x*}; times=1; [[ "$part" == *x* ]] && times=${part##*x}
  [[ "$num" =~ ^[0-9]+$ ]] && [[ "$times" =~ ^[0-9]+$ ]] && [ "$num" -ge 1 ] && [ "$num" -le "${#CFG[@]}" ] && [ "$times" -ge 1 ] \
    || die "no setup '${part}' (choose 1 to ${#CFG[@]}; N,M for several; NxK for K copies)"
  for t in $(seq 1 "$times"); do
    IFS=';' read -r -a servers <<< "${CFG[$((num - 1))]}"
    for s in "${servers[@]}"; do
      IFS='|' read -r b m c <<< "$s"
      if [[ "$c" == kind:* ]]; then
        got=""; for x in ${c#kind:}; do case "$USED" in *"|$x|"*) ;; *) got=$x; break ;; esac; done
        [ -n "$got" ] || die "setup ${num}: no free card of this kind is left: GPUs ${c#kind:} already have a server from the choice '${SEL}' (setup 1 on a machine with several cards puts a server on every card). Choose fewer servers, for example \"${num}\" for one or \"${num}x$(echo ${c#kind:} | wc -w)\" for one on each of these cards"
        c=$got
      elif [ "$b" = cpu ]; then
        case "$USED" in *"|cpu|"*) die "only one CPU server" ;; esac; c=""; USED="${USED}cpu|"
      fi
      for x in ${c//,/ }; do case "$USED" in *"|$x|"*) die "setup ${num}: GPU ${x#a} already has a server" ;; esac; USED="$USED$x|"; done
      i=${#SV_B[@]}
      if [ "$i" = 0 ]; then nm=$NAME; else nm="${NAME}-$((i + 1))"; fi
      while ! port_ok "$next_port"; do next_port=$((next_port + 1)); done
      SV_B+=("$b"); SV_M+=("$m"); SV_C+=("${c#a}"); SV_NAME+=("$nm"); SV_PORT+=("$next_port"); next_port=$((next_port + 1))
    done
  done
done
NS=${#SV_B[@]}

# the engine settings of server i -> PROFILE, C (context), MEM, CPUS, ENV (the -e settings), XPACKS (extra packs)
profile_of() {
  local i=$1 B=${SV_B[$1]} M=${SV_M[$1]} CARDS=${SV_C[$1]} k V
  ENV=(); XPACKS=(); MEM=""; CPUS=""
  if [ "$B" = cpu ]; then
    PROFILE=cpu
    th=$(lscpu -p=CORE,SOCKET 2>/dev/null | grep -v '^#' | awk -F, '$2 == 0' | sort -u | wc -l); [ "$th" -gt 0 ] || th=$CORES
    [ -n "$THREADS" ] && th=$THREADS
    ENV+=(-e KINDI_DEVICE=cpu -e OMP_NUM_THREADS="$th" -e OMP_PROC_BIND=close -e OMP_PLACES=cores)
    C=${CTX/auto/24576}; MEM=$([ "$M" = 9b ] && echo 14g || echo 8g); CPUS="$th"
  elif [ "$B" = rocm ]; then
    PROFILE="rocm-${AGFX[$CARDS]}"; C=${CTX/auto/24576}
    if is_1x "$M"; then   # 32K not yet measured on AMD; the container reads the GGUF once (its size and about 4 GB)
      C=${CTX/auto/16384}; MEM="$(( SIZE[$M] / 1000000000 + 5 ))g"
    fi
    ENV+=(-e HIP_VISIBLE_DEVICES="$CARDS" -e ROCR_VISIBLE_DEVICES="$CARDS" -e KINDI_REPEAT_STOP=1)
    # the 780M (gfx1103) runs ROCm's gfx1102 code; system DMA off, as on the measured machine
    [ "${AGFX[$CARDS]}" = gfx1103 ] && ENV+=(-e HSA_OVERRIDE_GFX_VERSION=11.0.2 -e HSA_ENABLE_SDMA=0)
  else
    k=$(card_k "${CARDS%%,*}"); V=${GMEM[$k]}
    if [ "$M" = nanbeige ]; then   # the Nanbeige backend: layers in order over one or more cards (bench-0.4.0)
      PROFILE=nanbeige; C=${CTX/auto/16384}; MEM=10g
      ENV+=(-e KINDI_REPEAT_STOP=1 -e KINDI_MAX_TOKENS=16384)
    elif [[ "$CARDS" == *,* ]]; then
      PROFILE=k1200x2; C=${CTX/auto/24576}; MEM=12g
      ENV+=(-e KINDI_CARDS=2 -e KINDI_REPEAT_STOP=1 -e KINDI_CHECKPOINT_BUDGET_MB=4096)
    else
      PROFILE=$(card_class "$k")
      case "$PROFILE" in
        tc) C=${CTX/auto/131072}; MEM=14g; [ "$M" = 2b ] && NEED_MTP=1
            ENV+=(-e KINDI_CARDS=1 -e KINDI_REPEAT_STOP=1 -e KINDI_CHECKPOINT_BUDGET_MB=1280 -e KINDI_PARK_MAX=1
                  -e KINDI_DENSE_SPACING=2048 -e KINDI_PREFIX_MAX=2 -e KINDI_MAX_TOKENS=65536)
            if [ "$M" = bonsai25-27b ]; then   # the 27B tensor-core profile without the 2B or DSpine drafters
              ENV+=(-e KINDI_TC=1 -e KINDI_FD=1 -e KINDI_ATT_TC=1 -e KINDI_CKPT_VRAM=1 -e KINDI_MEM_RESERVE_MB=160)
            elif [ "$M" = 27b ]; then   # the profile of the RTX 3080 cluster servers (docs/CARDS.md)
              [ "${NO_DSPINE:-0}" = 0 ] && NEED_DSPINE=1
              ENV+=(-e KINDI_TC=1 -e KINDI_FD=1 -e KINDI_ATT_TC=1 -e KINDI_CKPT_VRAM=1 -e KINDI_MEM_RESERVE_MB=160 -e KINDI_SPEC=auto)
              if dspine_ready; then
                # auto (docs/DSPINE.md): the DSpine block drafter, the current token + 7 drafts per verify pass
                ENV+=(-e KINDI_DSPINE=/data/dspine -e KINDI_TC_TMAX=8)
              else
                # auto (docs/MTP.md): the 2B drafter, k=2 below 1K tokens of context and k=3 from 1K
                ENV+=(-e KINDI_SPEC_K=3 -e KINDI_SPEC_PACK=/data/pack-2b -e KINDI_SPEC_WINDOW=8192 -e KINDI_TC_TMAX=4)
                XPACKS+=(2b)
              fi
            elif [ "$M" = 4b ] || [ "$M" = 9b ]; then
              # the plan engine on the tensor cores (the 9B selects KINDI_TC_HP=1 itself): RTX 3080, 0.9 gate 11-28/29,
              # write 4B 139 -> 291 and 9B 105 -> 195 tok/s at 512, kindi verify passes, the same tokens run to run
              ENV+=(-e KINDI_TC=1 -e KINDI_TP=1 -e KINDI_FD=1 -e KINDI_ATT_TC=1 -e KINDI_TC_TMAX=4)
            elif [ "$M" = 2b ] && mtp_ready; then   # the 2B with its own MTP head: the plan engine on the tensor cores
              ENV+=(-e KINDI_TC=1 -e KINDI_TP=1 -e KINDI_FD=1 -e KINDI_ATT_TC=1 -e KINDI_TC_TMAX=4
                    -e KINDI_SPEC=auto -e "KINDI_MTP_HEAD=/data/mtp/$MTPF")
            fi ;;
        pascal8) C=${CTX/auto/65536}; MEM=14g; ENV+=(-e KINDI_CARDS=1 -e KINDI_REPEAT_STOP=1 -e KINDI_MAX_TOKENS=65536) ;;
        # Tesla P100 (sm_60, no dp4a): the plain engines, no speculation (on sm_60 a verify pass costs about one
        # step per token, so drafting is slower: docs/CARDS.md)
        p100) C=${CTX/auto/65536}; MEM=14g; ENV+=(-e KINDI_CARDS=1 -e KINDI_REPEAT_STOP=1 -e KINDI_MAX_TOKENS=65536) ;;
        kepler) if [ "$V" -ge 1500 ]; then C=${CTX/auto/65536}; else C=${CTX/auto/24576}; fi
                # the 4B on a 2 GB card: the context that the engine fits on the Quadro K420 2 GB (849 MiB free)
                [ "$M" = 4b ] && [ "$V" -lt 2500 ] && C=${CTX/auto/23808}
                # the 27B on a 12 GB Kepler card (Quadro K6000): the one-card engine, as on the GTX 1080
                is27b "$M" && { MEM=14g; ENV+=(-e KINDI_CARDS=1 -e KINDI_REPEAT_STOP=1 -e KINDI_MAX_TOKENS=65536); } ;;
        *) C=${CTX/auto/24576} ;;
      esac
    fi
    ENV+=(-e CUDA_DEVICE_ORDER=PCI_BUS_ID -e CUDA_VISIBLE_DEVICES="$CARDS")   # the card numbers of nvidia-smi
    # blocking sync frees a CPU core per busy server but costs ~2.5% decode (GTX 1080), 5-15% on the 580 driver:
    # only the tc profile (many servers per host on the cluster) keeps it, set explicitly (Kindi's own default is off
    # on 580+ drivers); one server on its own card waits in a loop
    if [ "$PROFILE" = tc ]; then ENV+=(-e KINDI_BLOCKING_SYNC=1); else ENV+=(-e KINDI_BLOCKING_SYNC=0); fi
  fi
  [ "$M" = nemotron ] && C=${CTX/auto/24576}
  # Inkling on an NVIDIA card: the DSpark draft head beside the model (greedy requests draft with it; the server
  # turns it off by itself when it does not fit or does not pay)
  [ "$M" = inkling ] && [ "$B" != rocm ] && [ "$B" != cpu ] && [ "${NO_DSPARK:-0}" = 0 ] && NEED_DSPARK=1
  # DFlash 2 (1.2): the default head on a card of 24 GB or more (on 12-13 3090 runs it beat DSpark on edits and chat
  # at 0-32K depth, and never fell under plain decoding); --dflash fetches it for smaller cards too, --no-dflash not
  big=0; for gm in "${GMEM[@]}"; do [ "${gm:-0}" -ge 23000 ] 2>/dev/null && big=1; done
  [ "${WANT_DFLASH:-auto}" = auto ] && WANT_DFLASH=$big
  [ "$M" = inkling ] && [ "$B" != rocm ] && [ "$B" != cpu ] && [ "${WANT_DFLASH:-0}" = 1 ] && NEED_DFLASH=1
  # Lightning: 32K by default (more context takes card memory from the experts on 6 to 8 GB cards); the host
  # experts are pinned host memory, so the container needs room for them
  if [ "$M" = lightning ]; then C=${CTX/auto/32768}; [ -z "$MEM" ] || [ "${MEM%g}" -lt 14 ] && MEM=14g; fi
  [ -n "$MEMORY" ] && MEM="$MEMORY"
  return 0
}
# the 1.0 models (on AMD GPUs: the HIP engines in their own image, ROCM_1X_IMAGE)
is_1x() { case "$1" in a3b|ornith|qwen4|qwen38-27b|inkling) return 0 ;; *) return 1 ;; esac; }
model_name() { case "$1" in nemotron) echo "nemotron-bolt-e4b" ;; lightning) echo "nemotron-lightning-30b" ;; nanbeige) echo "nanbeige-33b-iq3" ;;
  a3b) echo "qwen36-35b-a3b" ;; ornith) echo "ornith-1.5-35b-a3b" ;; qwen4) echo "qwen4-35b-a3b" ;; qwen4tf) echo "qwen4-35b-a3b-tablefree" ;; qwen38-27b) echo "qwen3.8-27b" ;; inkling) echo "inkling-2-mini" ;; bonsai25-27b) echo "bonsai25-27b" ;; *) echo "bonsai2-$1" ;; esac; }

PACKS=(); BACKENDS=" "; ram_need=0; cwsr=0
for i in $(seq 0 $((NS - 1))); do
  profile_of "$i"; M=${SV_M[$i]}
  [ -n "${GGUF[$M]:-}" ] || die "unknown model '${M}' (2b, 4b, 9b, 27b, lightning, nemotron, nanbeige, a3b, ornith, qwen4, qwen4tf, qwen38-27b or inkling)"
  for p in "$M" ${XPACKS[@]+"${XPACKS[@]}"}; do case " ${PACKS[*]+${PACKS[*]}} " in *" $p "*) ;; *) PACKS+=("$p") ;; esac; done
  case "$BACKENDS" in *" ${SV_B[$i]} "*) ;; *) BACKENDS="$BACKENDS${SV_B[$i]} " ;; esac
  [[ "$MEM" =~ ^[0-9]+g$ ]] && ram_need=$((ram_need + ${MEM%g} * 1024))
  [ "${SV_B[$i]}" = rocm ] && [ "${AGFX[${SV_C[$i]}]}" = gfx1103 ] && cwsr=1
  [ "$M" = nanbeige ] && info "model card: ${NB_CARD_URL}"
  ok "server $((i + 1)): $(model_label "$M") ($(model_name "$M")) on $([ "${SV_B[$i]}" = cpu ] && echo "the CPU" || echo "$([ "${SV_B[$i]}" = rocm ] && echo "AMD ")GPU(s) ${SV_C[$i]}"), context ${C}, profile ${PROFILE}; container ${SV_NAME[$i]} on port ${SV_PORT[$i]}"
done
info "(each engine fits its context to the free memory and reports what it got)"
[ "$cwsr" = 1 ] && check_cwsr
if [ "$NS" -gt 1 ] && [ "$ram_need" -gt "$RAM_MB" ]; then
  warn "the ${NS} servers may use up to $((ram_need / 1024)) GB of RAM together (this machine: $((RAM_MB / 1024)) GB); they start one after another"
fi
for i in $(seq 0 $((NS - 1))); do
  if is27b "${SV_M[$i]}" && [[ "${SV_C[$i]}" == *,* ]] && [ "$AVAIL_MB" -lt 5000 ] && [ -z "$OURS" ] && [ "${KINDI_HOST_RAM_CHECK:-1}" = 1 ]; then
    die "the 27B on two cards needs about 5 GB of free RAM while it loads (free now: $((AVAIL_MB / 1024)) GB of $((RAM_MB / 1024)) GB).
  Stop the other model servers and large programs, then run the installer again (KINDI_HOST_RAM_CHECK=0 skips this check)."
  elif is27b "${SV_M[$i]}" && [[ "${SV_C[$i]}" != *,* ]] && [ "$AVAIL_MB" -lt 14000 ]; then
    warn "a 27B needs about 14 GB of free RAM for its first load (free now: $((AVAIL_MB / 1024)) GB of $((RAM_MB / 1024)) GB)"
    break
  fi
done
need=0; for p in ${PACKS[@]+"${PACKS[@]}"}; do need=$((need + ${SIZE[$p]} * 3)); done
[ "$FREE_DISK" -gt "$need" ] || warn "the models, their packs and their caches need about $(human $need) of disk (free: $(human "$FREE_DISK"))"

# the docker run arguments that give a container its GPU
gpu_args() {
  GARGS=()
  if [ "$1" = rocm ]; then
    GARGS=(--device /dev/kfd --device /dev/dri --security-opt seccomp=unconfined)
    for g in video render; do gid=$(getent group "$g" | cut -d: -f3 || true); [ -n "$gid" ] && GARGS+=(--group-add "$gid"); done
  elif [ "$1" = cpu ]; then :
  elif [ "$GPU_MODE" = cdi ]; then GARGS=(--device nvidia.com/gpu=all)
  elif [ "$GPU_MODE" = toolkit ]; then GARGS=(--gpus all)
  elif [ "$GPU_MODE" = passthrough ]; then
    for d in /dev/nvidia[0-9]* /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools; do [ -e "$d" ] && GARGS+=(--device "$d"); done
    L=$(ldconfig -p | awk '/libcuda\.so\.1 .*x86-64/ && !f {print $NF; f = 1}')
    [ -n "$L" ] || die "the NVIDIA driver library libcuda.so.1 is not on this host"
    GARGS+=(-v "$(readlink -f "$L"):/usr/lib/x86_64-linux-gnu/libcuda.so.1:ro")
    for lib in libnvidia-ptxjitcompiler.so.1 libnvidia-nvvm.so.4; do
      p=$(ldconfig -p | awk -v l="$lib" '$1 == l && /x86-64/ && !f {print $NF; f = 1}')
      [ -n "$p" ] && GARGS+=(-v "$(readlink -f "$p"):/usr/lib/x86_64-linux-gnu/${lib}:ro")
    done
  fi
  return 0
}
# AMD: ROCm 6.3 for RDNA3 (gfx110x, the measured 780M setup), ROCm 7 (HIP 7.16) for RDNA 3.5 (gfx115x), which ROCm 6.3
# does not know, and for RDNA2 (gfx103x, measured on HIP 7.16). image_of BACKEND [SERVER]
rocm_image() { case "$1" in gfx115*|gfx103*) echo "kindi-rocm7:${IMAGE_TAG}" ;; *) echo "kindi-rocm:${IMAGE_TAG}" ;; esac; }
# The 1.0 models on AMD GPUs (HIP engines with PyTorch for ROCm): their own image, named here in one place, so that the
# image chosen for 1.0 (the full kindi-rocm image with PyTorch, or a slim PyTorch-only image) is a one-line change.
ROCM_1X_IMAGE="${KINDI_ROCM_1X_IMAGE:-kindi-rocm-torch}"        # the image name (its tag is IMAGE_TAG), or a full reference
                                                          # (name:tag or name@sha256:...) used as it is
ROCM_1X_DOCKERFILE="${KINDI_ROCM_1X_DOCKERFILE:-docker/Dockerfile.rocm-torch}"   # the slim image (Ubuntu + PyTorch for ROCm 6.4; no host ROCm), d1-amd 12-03
rocm_1x_ref() { case "$ROCM_1X_IMAGE" in *:*|*@*) echo "$ROCM_1X_IMAGE" ;; *) echo "${ROCM_1X_IMAGE}:${IMAGE_TAG}" ;; esac; }
image_of() {
  if [ "$1" = rocm ] && is_1x "${SV_M[${2:-0}]:-}"; then rocm_1x_ref
  elif [ "$1" = rocm ]; then rocm_image "${AGFX[${SV_C[${2:-0}]}]:-gfx1100}"
  else echo "kindi:${IMAGE_TAG}"; fi
}
UIDGID="$(id -u):$(id -g)"
# the images run as a fixed user (1000:1000); rootful Docker runs them as this user, rootless Docker as the
# container's root, which is this user on the host (the image's own user would be a subuid that cannot write $DIR)
USERARG=(-u "$UIDGID"); [ "$ROOTLESS" = 1 ] && USERARG=(-u 0:0)
# issue #110: on SELinux hosts (Fedora, RHEL) the container cannot read $DIR without a label. :z (shared), not :Z,
# because every model's server mounts the same folder
VOLOPT=""
if command -v selinuxenabled >/dev/null 2>&1 && selinuxenabled; then VOLOPT=":z"; ok "SELinux is on: $DIR is mounted with :z"; fi

# ------------------------------------------------------------------------------------------------ 4. image
src_id=""
# one image for each backend; the AMD backend can need both ROCm images (an RDNA3 and an RDNA 3.5 GPU)
IMAGES=""
for i in $(seq 0 $((NS - 1))); do
  e="${SV_B[$i]}|$(image_of "${SV_B[$i]}" "$i")"; case " $IMAGES " in *" $e "*) ;; *) IMAGES="$IMAGES $e" ;; esac
done
for e in $IMAGES; do
  b=${e%%|*}; IMAGE=${e#*|}; PREBUILT=0
  if [ "$b" = rocm ] && [[ "$IMAGE" == kindi-rocm7:* ]]; then
    DOCKERFILE=docker/Dockerfile.rocm7
    step "Build the Kindi image (${IMAGE})" "The image holds ROCm 7 (HIP 7.16, for RDNA 3.5 GPUs: the Radeon 840M and 8060S), CuPy 14.2 and Kindi. The first build downloads about 9 GB and takes 10-20 minutes."
  elif [ "${KINDI_PREBUILT_IMAGE:-0}" = 1 ] && $DOCKER image inspect "$IMAGE" >/dev/null 2>&1; then
    # KINDI_PREBUILT_IMAGE=1: an image that is already on this machine (pulled, or built and tested before) is used as
    # it is: not rebuilt, not relabelled
    step "Use the Kindi image (${IMAGE})" "KINDI_PREBUILT_IMAGE=1: the local image $($DOCKER image inspect -f '{{.Id}}' "$IMAGE" | cut -c1-19) is used as it is."
    PREBUILT=1
    [ -n "${SRC:-}" ] || { if [ -n "$SOURCE" ] && [ -d "$SOURCE" ]; then SRC="$SOURCE"; else SRC=""; fi; }   # (later steps read SRC)
  elif [ "$b" = rocm ] && [ "$IMAGE" = "$(rocm_1x_ref)" ] && [ "$ROCM_1X_DOCKERFILE" != docker/Dockerfile.rocm ]; then
    DOCKERFILE=$ROCM_1X_DOCKERFILE
    step "Build the Kindi image (${IMAGE})" "The image holds PyTorch for ROCm 6.4 (the HIP engines of the 1.0 models) and Kindi; no ROCm install on the host. The first build downloads about 5 GB and takes about 10 minutes."
  elif [ "$b" = rocm ]; then
    DOCKERFILE=docker/Dockerfile.rocm
    step "Build the Kindi image (${IMAGE})" "The image holds ROCm 6.3, CuPy 14.2 (built for ROCm) and Kindi. The first build downloads about 6 GB and takes 30-45 minutes."
  else
    DOCKERFILE=docker/Dockerfile
    step "Build the Kindi image (${IMAGE})" "The image holds CUDA 10.2, CuPy 9.6 and Kindi. The first build downloads about 3 GB and takes 10-15 minutes."
  fi
  if [ "${PREBUILT:-0}" = 0 ]; then
  if [ -n "$SOURCE" ] && [ -d "$SOURCE" ]; then SRC="$SOURCE"
  else
    SRC="$DIR/src-${KINDI_VERSION}"
    tarball="${SOURCE:-$SOURCE_URL}"
    # an explicit --source tarball or URL is unpacked again on every run: a rerun with newer source must not keep
    # the tree of the first run (the default release tarball of this version does not change, so it is kept)
    if [ ! -f "$SRC/$DOCKERFILE" ] || [ -n "$SOURCE" ]; then
      [ -n "$SOURCE" ] && run rm -rf "$SRC"
      run mkdir -p "$SRC"
      if [ -f "$tarball" ]; then run tar -xzf "$tarball" -C "$SRC" --strip-components=1
      else run sh -c "curl -fsSL '$tarball' | tar -xz -C '$SRC' --strip-components=1"; fi
    fi
  fi
  [ "$DRY" = 1 ] || src_id=$(cd "$SRC" && find kindi docker -type f | sort | xargs cat | sha256sum | cut -c1-12)
  have=$($DOCKER image inspect -f '{{index .Config.Labels "kindi.source"}}' "$IMAGE" 2>/dev/null || true)
  if [ -n "$have" ] && [ "$have" = "$src_id" ]; then ok "${IMAGE} is up to date (source ${src_id})"
  else
    [ -n "$have" ] && info "the image is from other source (${have}): upgrading"
    run $DOCKER build -q --label "kindi.source=${src_id}" -t "$IMAGE" -f "$SRC/$DOCKERFILE" "$SRC" >/dev/null
    ok "built ${IMAGE}"
  fi
  fi; PREBUILT=0
  # every module must load before anything runs on a GPU (a broken file otherwise shows only at the server start)
  if [ "$DRY" = 0 ]; then
    if ! out=$($DOCKER run --rm --entrypoint python3 "$IMAGE" -c "import kindi.server, kindi.verify, kindi.convert" 2>&1); then
      echo "$out" | tail -5 | sed 's/^/    /'; die "the Kindi source in ${IMAGE} does not load (see above)"
    fi
    ok "the Kindi modules load"
  fi
done
# the daemon finds the NVIDIA toolkit only when it starts: check '--gpus' before convert and verify
nv=0; for b in $BACKENDS; do [ "$b" != cpu ] && [ "$b" != rocm ] && nv=1; done
if [ "$GPU_MODE" = cdi ] && [ "$nv" = 1 ] && [ "$DRY" = 0 ]; then
  podman run --rm --device nvidia.com/gpu=all --entrypoint true "kindi:${IMAGE_TAG}" >/dev/null 2>&1     || die "'podman run --device nvidia.com/gpu=all' does not work: make the CDI file again (sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml)"
  ok "podman run --device nvidia.com/gpu=all works"
fi
if [ "$GPU_MODE" = toolkit ] && [ "$nv" = 1 ] && [ "$DRY" = 0 ]; then
  gpu_ok() { $DOCKER run --rm --gpus all --entrypoint true "kindi:${IMAGE_TAG}" >/dev/null 2>&1; }
  if ! gpu_ok; then
    warn "Docker cannot give the container the GPUs ('could not select device driver'): restart the Docker daemon after the toolkit install"
    if ask "Restart the Docker daemon now?"; then [ "$ROOTLESS" = 1 ] || need_sudo; restart_docker; fi
    if [ "$ROOTLESS" = 1 ]; then rc="systemctl --user restart docker"; else rc="sudo systemctl restart docker"; fi
    gpu_ok || die "'docker run --gpus all' does not work. Run '${rc}', then run this installer again"
  fi
  ok "docker run --gpus all works"
fi

# ------------------------------------------------------------------------------------------------ 5. download
step "Download the model$([ "${#PACKS[@]}" -gt 1 ] && echo s)" "From Hugging Face (Prism ML; unsloth for Nemotron Bolt; boro64 for Nemotron Lightning; ahtx for Nanbeige). The sha256 of each file must match the value in this script."
[ "$DRY" = 1 ] || mkdir -p "$DIR/models"
for p in ${PACKS[@]+"${PACKS[@]}"}; do
  # one file, or the shards of a split GGUF (SHARDS[]: "file sha256 size" a line)
  if [ -n "${SHARDS[$p]:-}" ]; then shard_lines="${SHARDS[$p]}"; else shard_lines="${GGUF[$p]} ${SHA[$p]} ${SIZE[$p]}"; fi
  while read -r sf ssha ssize; do
    f="$DIR/models/$sf"; surl="${URL[$p]%/*}/$sf"
    # a file that is already here (also a link to a file elsewhere: stat -L reads the target's size) is reused when its
    # size matches and its sha256 was checked before, or is checked now; only a different file is downloaded again
    if [ -f "$f" ] && [ "$(stat -L -c %s "$f")" = "$ssize" ]; then
      if [ -f "$f.sha256-ok" ]; then ok "$sf is here (checked before)"; continue; fi
      if [ "$DRY" = 1 ]; then ok "$sf is here (its sha256 is checked when the installer runs)"; continue; fi
      info "$sf is here: checking its sha256"
      if [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$ssha" ]; then
        touch "$f.sha256-ok" 2>/dev/null || true; ok "$sf is here: sha256 ${ssha:0:16}... matches"; continue
      fi
      warn "$sf is here, but its sha256 is not the expected one: it is downloaded again"
    fi
    info "$sf: $(human "$ssize")"
    if [ -t 2 ]; then prog=--progress-bar; else prog=-sS; fi     # no progress bar in a log file
    run curl -fL --retry 5 --retry-delay 5 -C - "$prog" -o "$f.part" "$surl"
    if [ "$DRY" = 0 ]; then
      got=$(sha256sum "$f.part" | cut -d' ' -f1)
      [ "$got" = "$ssha" ] || { rm -f "$f.part"; die "$sf: sha256 ${got} is not the expected ${ssha} (deleted; run again)"; }
      mv "$f.part" "$f"; touch "$f.sha256-ok"
    fi
    ok "$sf: sha256 ${ssha:0:16}... matches"
  done <<< "$shard_lines"
done

# the MTP head, for tensor-core profiles (sha256 pinned above); without it the servers run as before
if [ "${NEED_MTP:-0}" = 1 ] && ! mtp_ready; then
  if [[ "$MTP_URL" == *downloads.invalid* ]]; then
    info "MTP head: no download location is set yet (KINDI_MTP_URL); MTP stays off"
  else
    [ "$DRY" = 1 ] || mkdir -p "$DIR/mtp"
    f="$DIR/mtp/$MTPF"
    if run curl -fL --retry 5 --retry-delay 5 -C - -sS -o "$f.part" "$MTP_URL/$MTPF"; then
      if [ "$DRY" = 0 ]; then
        got=$(sha256sum "$f.part" | cut -d' ' -f1)
        if [ "$got" = "$MTPSHA" ]; then mv "$f.part" "$f"; touch "$f.sha256-ok"
        else rm -f "$f.part"; info "MTP head: sha256 ${got} is not the expected ${MTPSHA} (deleted); MTP stays off"; fi
      fi
    else
      info "MTP head: the download failed; MTP stays off"
    fi
  fi
fi
mtp_ready && ok "MTP is on: KINDI_SPEC=auto with ${MTPF} (sha256 ${MTPSHA:0:16}...; docs/MTP.md)"

# the DSpark head of Inkling-2-Mini (sha256 pinned above); without it Inkling drafts from the suffix index alone
if [ "${NEED_DSPARK:-0}" = 1 ] && ! dspark_ready; then
  info "DSpark draft head of Inkling-2-Mini: $(human "$DSKSIZE"); --no-dspark leaves it out"
  f="$DIR/models/$DSKF"
  if [ -f "$f" ] && [ "$(stat -L -c %s "$f")" = "$DSKSIZE" ] && [ "$DRY" = 0 ] \
     && [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$DSKSHA" ]; then
    touch "$f.sha256-ok"
  elif run curl -fL --retry 5 --retry-delay 5 -C - -sS -o "$f.part" "$DSK_URL"; then
    if [ "$DRY" = 0 ]; then
      got=$(sha256sum "$f.part" | cut -d' ' -f1)
      if [ "$got" = "$DSKSHA" ]; then mv "$f.part" "$f"; touch "$f.sha256-ok"
      else rm -f "$f.part"; info "DSpark head: sha256 ${got} is not the expected ${DSKSHA} (deleted); Inkling drafts without it"; fi
    fi
  else
    info "DSpark head: the download failed; Inkling drafts without it (run the installer again to retry)"
  fi
fi
dspark_ready && ok "DSpark is on: Inkling-2-Mini drafts with its head (sha256 ${DSKSHA:0:16}...)"
# --no-dspark after an earlier install: the server finds any dspark-*.gguf beside the model, so set the head aside
if [ "${NO_DSPARK:-0}" = 1 ] && [ -f "$DIR/models/$DSKF" ] && [ "$DRY" = 0 ]; then
  mkdir -p "$DIR/models/unused" && mv "$DIR/models/$DSKF" "$DIR/models/$DSKF.sha256-ok" "$DIR/models/unused/" 2>/dev/null
  info "DSpark head moved to $DIR/models/unused (--no-dspark)"
fi

# --no-dflash after an earlier install: the server uses models/dflash2 when it is there, so set it aside
if [ "${NO_DFLASH:-0}" = 1 ] && [ -d "$DIR/models/dflash2" ] && [ "$M" = inkling ]; then
  [ "$DRY" = 1 ] || { mkdir -p "$DIR/models/unused" && rm -rf "$DIR/models/unused/dflash2" && mv "$DIR/models/dflash2" "$DIR/models/unused/"; }
  info "DFlash 2 moved to $DIR/models/unused (--no-dflash)"
fi
# the DFlash 2 drafter of Inkling-2-Mini (sha256 pinned above); without it Inkling drafts with DSpark
if [ "${NEED_DFLASH:-0}" = 1 ] && ! dflash_ready; then
  info "DFlash 2 drafter of Inkling-2-Mini (inco.ai, Apache-2.0): $(human "${DF2SIZE[1]}")"
  [ "$DRY" = 1 ] || mkdir -p "$DIR/models/dflash2"
  for j in 0 1; do
    f="$DIR/models/dflash2/${DF2F[$j]}"
    [ -f "$f.sha256-ok" ] && continue
    if run curl -fL --retry 5 --retry-delay 5 -C - -sS -o "$f.part" "$DF2_URL/${DF2F[$j]}"; then
      if [ "$DRY" = 0 ]; then
        got=$(sha256sum "$f.part" | cut -d' ' -f1); sz=$(stat -c %s "$f.part")
        if [ "$got" = "${DF2SHA[$j]}" ] && [ "$sz" = "${DF2SIZE[$j]}" ]; then mv "$f.part" "$f"; touch "$f.sha256-ok"
        else rm -f "$f.part"; info "DFlash 2 ${DF2F[$j]}: sha256 ${got} / ${sz} bytes is not the expected file (deleted)"; fi
      fi
    else
      info "DFlash 2 ${DF2F[$j]}: the download failed (run the installer again to retry)"
    fi
  done
fi
dflash_ready && ok "DFlash 2 is in place: Inkling-2-Mini drafts with it when the context allows (sha256 ${DF2SHA[1]:0:16}...)"

# the DSpine drafter for the 27B on tensor-core cards (sha256 pinned above); without it the 27B drafts with the 2B
if [ "${NEED_DSPINE:-0}" = 1 ] && ! dspine_ready; then
  info "DSpine drafter: Tencent's Qwen3.8-27B-DSpine-b16, Apache-2.0 ($(human "$DSPSIZE")); --no-dspine leaves it out"
  [ "$DRY" = 1 ] || mkdir -p "$DIR/dspine"
  okd=1
  for j in 0 1 2; do
    f="$DIR/dspine/${DSPF[$j]}"
    [ -f "$f.sha256-ok" ] && continue
    if [ -t 2 ]; then prog=--progress-bar; else prog=-sS; fi
    if run curl -fL --retry 5 --retry-delay 5 -C - "$prog" -o "$f.part" "$DSP_URL/${DSPF[$j]}"; then
      if [ "$DRY" = 0 ]; then
        got=$(sha256sum "$f.part" | cut -d' ' -f1)
        if [ "$got" = "${DSPSHA[$j]}" ]; then mv "$f.part" "$f"; touch "$f.sha256-ok"
        else rm -f "$f.part"; okd=0; info "DSpine ${DSPF[$j]}: sha256 ${got} is not the expected ${DSPSHA[$j]} (deleted)"; fi
      fi
    else
      okd=0; info "DSpine ${DSPF[$j]}: the download failed"
    fi
  done
  [ "$okd" = 1 ] || info "DSpine stays off: the 27B drafts with the 2B (run the installer again to retry)"
fi
if dspine_ready; then
  ok "DSpine is on: KINDI_SPEC=auto drafts the 27B with Tencent's DSpine (sha256 ${DSPSHA[2]:0:16}...; docs/DSPINE.md)"
  info "NOTICE: the DSpine weights are (c) Tencent, under the Apache License 2.0 ($DIR/dspine/LICENSE); Kindi's drafter"
  info "        code is Kindi's own. The weights are downloaded from Hugging Face, not redistributed by Kindi."
  [ "$DRY" = 1 ] || cat > "$DIR/dspine/NOTICE" <<NOTICE_EOF
DSpine draft model weights: tencent/Qwen3.8-27B-DSpine-b16 (Hugging Face), Copyright Tencent, licensed under the
Apache License, Version 2.0 (LICENSE in this folder). Downloaded at revision 5f54174d301dbca65d9aa4448dc47e56732d9a12.
Kindi uses them unmodified (quantized to int4 in memory at load); Kindi's drafter code (kindi/dspine.py, kindi/dspine.cu)
is its own implementation.
NOTICE_EOF
fi

# ------------------------------------------------------------------------------------------------ 6. convert + verify
step "Convert and verify" "kindi convert builds Kindi's weight pack; kindi verify checks the output against llama.cpp, token for token, once for each model on each kind of card."
state_of() {      # the cache folder of server i: one per model, and one per card when a model runs more than once
  local i=$1 j n=0
  for j in $(seq 0 $((NS - 1))); do [ "${SV_M[$j]}" = "${SV_M[$i]}" ] && n=$((n + 1)); done
  if [ "$n" -gt 1 ]; then echo "state-${SV_M[$i]}-${SV_B[$i]}${SV_C[$i]//,/-}"; else echo "state-${SV_M[$i]}"; fi
}
base_of() {
  local sd; sd=$(state_of "$1")
  BASE=(${USERARG[@]+"${USERARG[@]}"} -v "$DIR:/data${VOLOPT:-}" -e HOME=/tmp -e "CUPY_CACHE_DIR=/data/${sd}/cupy" -e "CUDA_CACHE_PATH=/data/${sd}/cudacache"
        -e "KINDI_STATE_DIR=/data/${sd}" -e KINDI_CPU_CACHE=/data/cpu)
}
for p in ${PACKS[@]+"${PACKS[@]}"}; do
  pk="$DIR/pack-$p"
  if [ -f "$pk/kindi_pack.json" ] && grep -q "${SHA[$p]}" "$pk/kindi_pack.json"; then ok "pack-$p is up to date"; continue; fi
  base_of 0; ci=$(image_of "${SV_B[0]}" 0)
  run $DOCKER run --rm ${BASE[@]+"${BASE[@]}"} "$ci" convert "/data/models/${GGUF[$p]}" --out "/data/pack-$p" --force
  ok "pack-$p converted"
done
# this installer's servers hold the GPUs: stop them for the checks (the chosen ones start again below)
for c in $OURS $(printf '%s ' "${SV_NAME[@]}"); do
  if $DOCKER ps --format '{{.Names}}' 2>/dev/null | grep -x "$c" >/dev/null; then info "stopping '${c}' for the check"; run $DOCKER stop "$c" >/dev/null; fi
done
SPEED=(); declare -A SPK
for i in $(seq 0 $((NS - 1))); do
  profile_of "$i"; M=${SV_M[$i]}; b=${SV_B[$i]}
  if [ "$b" = rocm ]; then kind="amd/${AGFX[${SV_C[$i]}]}"; elif [ "$b" = cpu ]; then kind=cpu
  else k=$(card_k "${SV_C[$i]%%,*}"); kind="${GNAME[$k]}/${GMEM[$k]}/${SV_C[$i]//[0-9]/}"; fi
  key="$M/$PROFILE/$kind"
  if [ -n "${SPK[$key]:-}" ]; then SPEED+=("${SPK[$key]}"); ok "server $((i + 1)): checked above (the same model on the same kind of card)"; continue; fi
  is27b "$M" && [ "$PROFILE" != k1200x2 ] && [ "$PROFILE" != kepler ] && info "the first 27B start writes its 5-trit weights into the pack (5.6 GB, up to 15 minutes)"
  base_of "$i"; gpu_args "$b"; IMAGE=$(image_of "$b" "$i")
  VERIFY_OUT="$DIR/verify-$((i + 1)).log"; sp="?"
  if [ "$b" = rocm ] && [ "$M" = inkling ]; then
    # kindi verify does not read an Inkling pack yet; the engine's own gate passed on AMD (524 of 528 tokens)
    info "server $((i + 1)): kindi verify does not check Inkling-2-Mini yet on AMD GPUs (its engine gate passed: 524 of 528 tokens); skipped"
    SPEED+=("?"); continue
  fi
  if [ "$DRY" = 1 ]; then info "\$ $DOCKER run --rm ${BASE[*]} ${GARGS[*]:-} ${ENV[*]:-} -e KINDI_PACK=/data/pack-$M $IMAGE verify"
  else
    VX=(); [ -n "$CPUS" ] && VX=(--cpus "$CPUS")
    if $DOCKER run --rm ${VX[@]+"${VX[@]}"} ${BASE[@]+"${BASE[@]}"} ${GARGS[@]+"${GARGS[@]}"} ${ENV[@]+"${ENV[@]}"} -e "KINDI_PACK=/data/pack-$M" -e KINDI_HEAD=exact "$IMAGE" verify > "$VERIFY_OUT" 2>&1; then
      grep -E "PASS|FAIL" "$VERIFY_OUT" | sed 's/^\[[^]]*\] /    /' | sed -n 1,6p
      # Lightning and some verifier paths report agreement without an aggregate token rate.
      sp=$(awk 'match($0, /[0-9.]+ tokens\/s over the run/) {print substr($0, RSTART, RLENGTH); exit}' "$VERIFY_OUT")
      sp=${sp%% *}
      speed_note=""
      [ -z "$sp" ] || speed_note=" ($sp tokens/s over the check)"
      if [ "$M" = nanbeige ] || [ "$M" = lightning ]; then ok "server $((i + 1)): agrees with llama.cpp on each prompt, up to a llama.cpp tie$speed_note"
      elif [ "$M" = nemotron ]; then ok "server $((i + 1)): agrees with llama.cpp on the first 12 tokens or more of each prompt$speed_note"
      else ok "server $((i + 1)): token-exact with llama.cpp$speed_note"; fi
    else
      tail -15 "$VERIFY_OUT" | sed 's/^/    /'
      die "kindi verify did not pass for server $((i + 1)) (log: ${VERIFY_OUT}). No server is started."
    fi
  fi
  sp=${sp:-?}; SPEED+=("$sp"); SPK[$key]=$sp
done

# ------------------------------------------------------------------------------------------------ 7. service
# network access: 127.0.0.1 only (the default), or the local network with --lan. The API key goes to the
# containers through an env file (mode 600), so it is not on a command line or in the dry-run output.
BIND=127.0.0.1; KEYFILE="$DIR/api-key"; KEYENV="$DIR/api-key.env"; KEY=""
if [ "$APIKEY" = none ]; then KEY=""
elif [ -n "$APIKEY" ]; then KEY=$APIKEY
elif [ "$LAN" = 1 ]; then
  if [ -s "$KEYFILE" ]; then KEY=$(cat "$KEYFILE")      # the key of an earlier --lan install: clients keep working
  else KEY="kindi-$(od -An -N24 -tx1 /dev/urandom | tr -d ' \n')"; fi
fi
[ "$LAN" = 1 ] && BIND=0.0.0.0
if [ "$DRY" = 0 ]; then
  if [ -n "$KEY" ]; then
    (umask 077; printf '%s\n' "$KEY" > "$KEYFILE"; printf 'KINDI_API_KEY=%s\n' "$KEY" > "$KEYENV")
  else rm -f "$KEYENV"; fi
fi
if [ "$LAN" = 1 ]; then
  step "Start the server$([ "$NS" -gt 1 ] && echo s)" "Docker containers with restart=unless-stopped: they start again after a reboot. --lan: other computers on this network can reach them."
  warn "--lan: anyone who can reach this computer on the network can use these servers$([ -n "$KEY" ] && echo " if they have the API key" || echo ", with no key (--api-key none)")."
  warn "Use --lan only on a network that you trust. Do not forward these ports from the internet."
  [ -z "$KEY" ] && warn "No API key: any program on the network can send requests and read the answers."
else
  step "Start the server$([ "$NS" -gt 1 ] && echo s)" "Docker containers with restart=unless-stopped: they start again after a reboot. Only this machine can reach them (127.0.0.1)."
fi
if [ -f "$DIR/kindi-use.json" ]; then   # a `kindi use` choice made in an earlier container: this install chooses again
  info "this install replaces the earlier 'kindi use' choice ($DIR/kindi-use.json)"; run rm -f "$DIR/kindi-use.json"
fi
for c in $OURS; do      # an earlier install's servers that this setup does not keep
  case " ${SV_NAME[*]} " in *" $c "*) ;; *)
    if $DOCKER ps -a --format '{{.Names}}' | grep -x "$c" >/dev/null; then info "removing the earlier server '${c}'"; run $DOCKER rm -f "$c" >/dev/null; fi ;; esac
done
GOT_CTX=(); GOT_VER=$KINDI_VERSION; GOT_SHA=""; JSON=""
for i in $(seq 0 $((NS - 1))); do
  profile_of "$i"; M=${SV_M[$i]}; b=${SV_B[$i]}; nm=${SV_NAME[$i]}; pt=${SV_PORT[$i]}
  base_of "$i"; gpu_args "$b"; IMAGE=$(image_of "$b" "$i")
  $DOCKER ps -a --format '{{.Names}}' 2>/dev/null | grep -x "$nm" >/dev/null && run $DOCKER rm -f "$nm" >/dev/null
  SARGS=(-d --name "$nm" --restart unless-stopped ${BASE[@]+"${BASE[@]}"} ${GARGS[@]+"${GARGS[@]}"} ${ENV[@]+"${ENV[@]}"} -p "${BIND}:${pt}:8093"
         -e "KINDI_PACK=/data/pack-$M" -e "KINDI_CTX=$C" -e KINDI_HEAD=exact -e "KINDI_MODEL_NAME=$(model_name "$M")" -e KINDI_HOST=0.0.0.0)
  [ -n "$KEY" ] && SARGS+=(--env-file "$KEYENV")
  [ -n "$MEM" ] && SARGS+=(--memory "$MEM")
  [ -n "$CPUS" ] && SARGS+=(--cpus "$CPUS")
  run $DOCKER run ${SARGS[@]+"${SARGS[@]}"} "$IMAGE" serve >/dev/null
  HEALTH=""
  if [ "$DRY" = 0 ]; then
    printf "    waiting for %s" "$nm"
    for t in $(seq 1 450); do
      HEALTH=$(curl -fs -m 2 "http://127.0.0.1:${pt}/health" 2>/dev/null || true)
      echo "$HEALTH" | grep -q '"ok":true' && break
      # stopped, or restarting after a crash (restart=unless-stopped keeps a crashing container in 'docker ps')
      st=$($DOCKER inspect -f '{{.State.Running}} {{.State.Restarting}} {{.RestartCount}}' "$nm" 2>/dev/null || echo "false false 0")
      if [ "${st%% *}" != true ] || [ "${st##* }" != 0 ]; then
        echo; $DOCKER logs --tail 20 "$nm" 2>&1 | sed 's/^/    /'; die "the server ${nm} stopped (see above)"
      fi
      [ $((t % 10)) = 0 ] && printf "."
      sleep 2
    done
    echo
    echo "$HEALTH" | grep -q '"ok":true' || die "the server ${nm} did not answer in 15 minutes ($DOCKER logs ${nm})"
  fi
  gc=$(echo "$HEALTH" | sed -n 's/.*"ctx":\([0-9]*\).*/\1/p'); GOT_CTX+=("${gc:-$C}")
  v=$(echo "$HEALTH" | sed -n 's/.*"kindi": *"\([^"]*\)".*/\1/p'); [ -n "$v" ] && GOT_VER=$v
  v=$(echo "$HEALTH" | sed -n 's/.*"commit": *"\([0-9a-f]*\)".*/\1/p'); [ -n "$v" ] && GOT_SHA=$v
  ok "${nm} answers on http://127.0.0.1:${pt}"
  JSON="${JSON:+$JSON,
}  {\"container\": \"${nm}\", \"image\": \"${IMAGE}\", \"port\": ${pt}, \"backend\": \"${b}\", \"profile\": \"${PROFILE}\", \"model\": \"${M}\", \"ctx\": ${GOT_CTX[$i]}, \"gpus\": \"${SV_C[$i]}\"}"
done

if [ "$PLAN_MODE" = 0 ] && [ "$DRY" = 0 ] && command -v python3 >/dev/null && [ -n "${SRC:-}" ] && [ -f "$SRC/kindi/place.py" ]; then
  # the setup chosen from the list as a plan file too: the cards each server holds (the DeepSeek installer and
  # kindi plan --check read it, so no card is claimed twice)
  pl=(); for i in $(seq 0 $((NS - 1))); do [ "${SV_B[$i]}" = cuda ] && pl+=("${SV_M[$i]}:${SV_C[$i]}@${SV_PORT[$i]}"); done
  if [ "${#pl[@]}" -gt 0 ]; then
    if PYTHONPATH="$SRC" python3 -m kindi.place --place "${pl[@]}" --out "$DIR/plan.json" >/dev/null 2>&1; then
      ok "the cards of each server: ${DIR}/plan.json"
    else
      warn "the plan file was not written (kindi plan --place ${pl[*]} says why)"
    fi
  fi
fi
ROUTE=0
if [ "$ROUTE_PORT" != 0 ] && [ $((NS + ${DSV_PLAN:-0})) -ge 2 ] && [ "$DRY" = 0 ] && [ -f "$DIR/plan.json" ]; then
  ROUTE=1
  JSON="${JSON:+$JSON,
}  {\"container\": \"${NAME}-route\", \"image\": \"$(image_of cuda)\", \"port\": ${ROUTE_PORT}, \"backend\": \"route\", \"profile\": \"route\", \"model\": \"\", \"ctx\": 0, \"gpus\": \"\"}"
fi
[ "$DRY" = 1 ] || cat > "$STATE" <<EOF
{"version": "${KINDI_VERSION}", "source": "${src_id}", "gpu_access": "${GPU_MODE}", "installed": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
 "servers": [
${JSON}
 ]}
EOF

if [ "$PLAN_MODE" = 1 ] && [ "${FN_PLAN:-0}" = 1 ]; then
  step "$(model_label "${FN_MODEL:-flashnext}") (native install)" "The plan's $(model_label "${FN_MODEL:-flashnext}") server: tools/install_flashnext.sh with the plan's cards and port."
  native_runtime_note "$(model_label "${FN_MODEL:-flashnext}")" "(the plan's container servers use it)"
  run bash "$SRC/tools/install_flashnext.sh" --model "${FN_MODEL:-flashnext}" --plan "$PLAN" --dir "$DIR/${FN_MODEL:-flashnext}" $([ "$YES" = 1 ] && echo --yes) \
    $([ "$DRY" = 1 ] && echo --dry-run) $([ "${NO_MTP:-0}" = 1 ] && echo --no-mtp) \
    || warn "the $(model_label "${FN_MODEL:-flashnext}") install stopped (see above); the other servers run"
fi
if [ "$PLAN_MODE" = 1 ] && [ "$DSV_PLAN" = 1 ]; then
  step "DeepSeek V4.1 Flash (native install)" "The plan's DeepSeek server: tools/install_dsv41.sh with the plan's main card, expert cards and port."
  native_runtime_note "DeepSeek V4.1 Flash" "(the plan's container servers use it)"
  run bash "$SRC/tools/install_dsv41.sh" --plan "$PLAN" $([ "$YES" = 1 ] && echo --yes) $([ "$DRY" = 1 ] && echo --dry-run) \
    || warn "the DeepSeek install stopped (see above); the other servers run"
fi

if [ "$ROUTE" = 1 ]; then
  step "Start the front door" "kindi route on port ${ROUTE_PORT}: one OpenAI endpoint for all servers; the request's \"model\" picks the server."
  $DOCKER ps -a --format '{{.Names}}' 2>/dev/null | grep -x "${NAME}-route" >/dev/null && run $DOCKER rm -f "${NAME}-route" >/dev/null
  RARGS=(-d --name "${NAME}-route" --restart unless-stopped --network host -u "$UIDGID" -v "$DIR/plan.json:/plan.json:ro" --memory 256m)
  [ -n "$KEY" ] && RARGS+=(--env-file "$KEYENV")
  run $DOCKER run "${RARGS[@]}" "$(image_of cuda)" route --plan /plan.json --host "$BIND" --port "$ROUTE_PORT" >/dev/null
  for t in $(seq 1 20); do curl -fs -m 2 "http://127.0.0.1:${ROUTE_PORT}/v1/models" ${KEY:+-H "Authorization: Bearer $KEY"} >/dev/null 2>&1 && break; sleep 1; done
  if curl -fs -m 2 "http://127.0.0.1:${ROUTE_PORT}/v1/models" ${KEY:+-H "Authorization: Bearer $KEY"} >/dev/null 2>&1; then
    ok "front door: http://127.0.0.1:${ROUTE_PORT}/v1 (\"model\": $(python3 -c 'import json,sys; print(", ".join(sorted(json.load(open(sys.argv[1]))["front"]["models"])))' "$DIR/plan.json" 2>/dev/null))"
  else
    warn "the front door does not answer ($DOCKER logs ${NAME}-route); each server still answers on its own port"
  fi
fi

# ------------------------------------------------------------------------------------------------ Kindi Bridge (optional)
BRIDGE_DONE=0
[ "$BRIDGE" = ask ] && [ -f "$BRIDGE_RECORD" ] && BRIDGE=yes      # installed before: upgrade it too
if [ "$BRIDGE" = ask ] && [ "$YES" = 0 ] && [ "$DRY" = 0 ] && [ -r /dev/tty ]; then
  echo
  info "Optional: Kindi Bridge, a terminal workspace for agents on Kindi (conversations, scheduled prompts,"
  info "completion checks, local knowledge folders and live Kindi telemetry). You can add it later with --with-bridge."
  ask "Install Kindi Bridge too?" && BRIDGE=yes
fi
[ "$BRIDGE" = yes ] && bridge_install "${SV_PORT[0]}"

# ------------------------------------------------------------------------------------------------ done
echo
echo "${G}${B}Kindi is running$([ "$NS" -gt 1 ] && echo ": ${NS} servers").${N}"
echo
echo "  Kindi      ${GOT_VER}${GOT_SHA:+ (commit ${GOT_SHA})}"
for i in $(seq 0 $((NS - 1))); do
  echo "  ${SV_NAME[$i]}  http://127.0.0.1:${SV_PORT[$i]}/v1  $(model_name "${SV_M[$i]}") on $([ "${SV_B[$i]}" = cpu ] && echo "the CPU" || echo "$([ "${SV_B[$i]}" = rocm ] && echo "AMD ")GPU ${SV_C[$i]}"), ${GOT_CTX[$i]:-?} tokens$([ -n "${SPEED[$i]:-}" ] && [ "${SPEED[$i]}" != "?" ] && echo ", ${SPEED[$i]} tokens/s in the check")"
done
URL="http://127.0.0.1:${SV_PORT[0]}/v1"; MODEL_NAME=$(model_name "${SV_M[0]}")
AUTH_H=""; [ -n "$KEY" ] && AUTH_H=" -H \"Authorization: Bearer \$(cat ${KEYFILE})\""
if [ "$LAN" = 1 ]; then
  LANIP=$(hostname -I 2>/dev/null | awk '{print $1}')
  echo
  echo "  Local network: $(for i in $(seq 0 $((NS - 1))); do printf 'http://%s:%s/v1  ' "${LANIP:-<this computer>}" "${SV_PORT[$i]}"; done)"
  if [ -n "$KEY" ]; then echo "  API key: in ${KEYFILE} (clients send it as: Authorization: Bearer <key>)"
  else echo "  API key: none (--api-key none)"; fi
  command -v ufw >/dev/null && ufw status 2>/dev/null | grep -q "Status: active" && \
    echo "  The ufw firewall is on: allow the port(s) for your network: sudo ufw allow from <your network>/24 to any port ${SV_PORT[0]}"
fi
cat <<EOF

  Each server is an OpenAI-compatible endpoint; status: /health on its port. Logs: ${DOCKER} logs -f ${SV_NAME[0]}
  The containers restart unless stopped.

Try it:
  curl ${URL}/chat/completions -H 'Content-Type: application/json'${AUTH_H} \\
    -d '{"messages": [{"role": "user", "content": "Hello!"}], "max_tokens": 512}'

OpenAI clients:
  export OPENAI_BASE_URL=${URL}  OPENAI_API_KEY=$([ -n "$KEY" ] && echo "\$(cat ${KEYFILE})" || echo none)

pi (~/.pi/agent/models.json; one provider for each server):
  {"providers": {
$(for i in $(seq 0 $((NS - 1))); do mn=$(model_name "${SV_M[$i]}"); pv=${SV_NAME[$i]}
  printf '    "%s": {"baseUrl": "http://127.0.0.1:%s/v1", "api": "openai-completions", "apiKey": "%s",\n' "$pv" "${SV_PORT[$i]}" "$([ -n "$KEY" ] && echo "<the key in ${KEYFILE}>" || echo none)"
  printf '      "compat": {"supportsDeveloperRole": false, "supportsReasoningEffort": false,\n'
  printf '                 "thinkingFormat": "qwen-chat-template", "thinkingTokenBudgetField": "thinking_budget_tokens"},\n'
  printf '      "models": [{"id": "%s", "name": "%s", "reasoning": true, "input": ["text"],\n' "$mn" "$mn"
  printf '                  "contextWindow": %s, "maxTokens": 4096}]}%s\n' "${GOT_CTX[$i]:-24576}" "$([ "$i" -lt $((NS - 1)) ] && echo ,)"
done)
  }}
  (the thinking format sends chat_template_kwargs.enable_thinking, which both Kindi model families read)

Run this installer again to upgrade, repair or change the setup. Remove Kindi: bash install.sh --uninstall [--purge]
EOF
if [ "$BRIDGE_DONE" = 1 ]; then cat <<EOF

Kindi Bridge:
  kindi-bridge        opens the workspace (Agents > New agent starts an agent on Kindi; Help > Getting started)
  Over SSH: ssh -t HOST kindi-bridge. Detach with View > Detach: the agents keep running.
EOF
fi
}
