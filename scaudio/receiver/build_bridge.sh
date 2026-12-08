#!/usr/bin/env sh
set -eu

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
if [ -d /data/data/com.termux/files/usr/tmp ] && [ -z "${TMPDIR:-}" ]; then
    export TMPDIR=/data/data/com.termux/files/usr/tmp
fi

ARCH="$(uname -m)"
case "$ARCH" in
    aarch64|arm64) TARGET_TRIPLE="aarch64-linux-android26" ;;
    armv7l|armv8l|arm) TARGET_TRIPLE="armv7a-linux-androideabi26" ;;
    x86_64) TARGET_TRIPLE="x86_64-linux-android26" ;;
    *) TARGET_TRIPLE="${ARCH}-linux-android26" ;;
esac

clang --target="$TARGET_TRIPLE" -shared -fPIC -O2 -Wall -Wextra -Werror \
    "$SCRIPT_DIR/aaudio_bridge.c" \
    -o "$SCRIPT_DIR/aaudio_bridge.so" \
    -laaudio -lm

echo "built $SCRIPT_DIR/aaudio_bridge.so ($TARGET_TRIPLE)"
