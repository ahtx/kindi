#!/usr/bin/env bash
# Build native C helpers for kindi_hip on Linux (libhip_replay.so + kindi-hip).
# Zero Docker, zero core kindi/ edits.
set -euo pipefail

NATIVE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$NATIVE_DIR/../.." && pwd)"

CC="${CC:-}"
if [[ -z "$CC" ]]; then
  if command -v gcc >/dev/null 2>&1; then
    CC=gcc
  elif command -v clang >/dev/null 2>&1; then
    CC=clang
  else
    echo "error: neither gcc nor clang found (note: libhip_replay.so is optional)" >&2
    exit 1
  fi
fi

echo "[kindi-hip] Building with $CC..."
"$CC" -O3 -shared -fPIC -Wall "$NATIVE_DIR/hip_replay.c" -o "$NATIVE_DIR/libhip_replay.so"
"$CC" -O2 -Wall "$NATIVE_DIR/kindi_hip_launcher.c" -o "$REPO_ROOT/kindi-hip"

echo "[kindi-hip] Built:"
echo "  $NATIVE_DIR/libhip_replay.so"
echo "  $REPO_ROOT/kindi-hip"
echo "[kindi-hip] Run: ./kindi-hip probe"
