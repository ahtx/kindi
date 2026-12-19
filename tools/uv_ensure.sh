#!/bin/bash
# uv for Kindi's native installers. ensure_uv finds uv (on PATH or in ~/.local/bin); when it is missing it says so
# and installs it with Astral's standalone installer, pinned to one uv version: the installer script is checked
# against the sha256 below, and that script checks the sha256 of the uv archive that it downloads. uv goes into
# ~/.local/bin; the shell profile is not changed. With install=0 (--no-uv-install) a missing uv stops the install
# and prints the command instead.
#
#   source tools/uv_ensure.sh; ensure_uv PREFIX DRY INSTALL   -> sets UV to the uv program
#   bash tools/uv_ensure.sh [--dry-run] [--no-uv-install]       (the same, on its own)
#
# To move to a newer uv: set KINDI_UV_VERSION and KINDI_UV_INSTALLER_SHA256 to the version and the sha256 of
# https://astral.sh/uv/VERSION/install.sh.
KINDI_UV_VERSION=${KINDI_UV_VERSION:-0.13.15}
KINDI_UV_INSTALLER_SHA256=${KINDI_UV_INSTALLER_SHA256:-5a0906a450d34d1fe2a5436538ca85129d0bd906a358aad064e0a4936ea4c277}

ensure_uv() {
    local prefix=$1 dry=${2:-0} install=${3:-1}
    local bin="$HOME/.local/bin" url="https://astral.sh/uv/$KINDI_UV_VERSION/install.sh" tmp got
    UV=$(command -v uv 2>/dev/null || true)
    [ -n "$UV" ] || { [ -x "$bin/uv" ] && UV=$bin/uv; }
    if [ -n "$UV" ]; then
        echo "$prefix: uv: $UV"
        return 0
    fi
    if [ "$install" = 0 ]; then
        echo "$prefix: ERROR: uv is missing (--no-uv-install). Install it with: curl -LsSf $url | sh" >&2
        [ "$dry" = 1 ] && return 0
        return 1
    fi
    echo "$prefix: uv is missing: installing uv $KINDI_UV_VERSION into $bin with Astral's standalone installer"
    echo "$prefix:   ($url, sha256 checked; the shell profile is not changed; --no-uv-install to skip this)"
    UV=$bin/uv
    if [ "$dry" = 1 ]; then
        echo "  [dry-run] download $url, check its sha256, run it with UV_INSTALL_DIR=$bin UV_NO_MODIFY_PATH=1"
        return 0
    fi
    command -v sha256sum >/dev/null || { echo "$prefix: ERROR: sha256sum is missing (coreutils)" >&2; return 1; }
    tmp=$(mktemp "${TMPDIR:-/tmp}/kindi-uv-install.XXXXXX") || return 1
    if command -v curl >/dev/null; then
        curl -fsSL --retry 3 -o "$tmp" "$url" || { rm -f "$tmp"; echo "$prefix: ERROR: could not download $url" >&2; return 1; }
    elif command -v wget >/dev/null; then
        wget -qO "$tmp" "$url" || { rm -f "$tmp"; echo "$prefix: ERROR: could not download $url" >&2; return 1; }
    else
        rm -f "$tmp"; echo "$prefix: ERROR: curl or wget is needed to install uv" >&2; return 1
    fi
    got=$(sha256sum "$tmp" | cut -d' ' -f1)
    if [ "$got" != "$KINDI_UV_INSTALLER_SHA256" ]; then
        rm -f "$tmp"
        echo "$prefix: ERROR: the uv installer's sha256 is $got, not $KINDI_UV_INSTALLER_SHA256: not run" >&2
        return 1
    fi
    mkdir -p "$bin"
    if ! env UV_INSTALL_DIR="$bin" UV_NO_MODIFY_PATH=1 sh "$tmp" --quiet; then
        rm -f "$tmp"; echo "$prefix: ERROR: the uv installer failed" >&2; return 1
    fi
    rm -f "$tmp"
    [ -x "$UV" ] || { echo "$prefix: ERROR: the uv installer did not leave $UV" >&2; return 1; }
    echo "$prefix: installed $("$UV" --version 2>/dev/null || echo uv) at $UV"
    case ":$PATH:" in *":$bin:"*) ;; *) echo "$prefix: note: $bin is not on PATH; this install calls $UV directly";; esac
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    set -euo pipefail
    dry=0 install=1
    for a in "$@"; do
        case "$a" in
            --dry-run) dry=1;;
            --no-uv-install) install=0;;
            -h|--help) sed -n "2,/^KINDI_UV_VERSION/p" "$0" | sed "$ d"; exit 0;;
            *) echo "unknown option: $a" >&2; exit 2;;
        esac
    done
    ensure_uv kindi "$dry" "$install"
fi
