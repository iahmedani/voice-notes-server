#!/bin/bash
set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC="$SCRIPT_DIR/vn-audio-capture/main.swift"
OUT="$SCRIPT_DIR/vn-audio-capture/vn-audio-capture"

echo "Building vn-audio-capture..."

SDK_PATH="$(xcrun --sdk macosx --show-sdk-path)"
echo "SDK: $SDK_PATH"

xcrun swiftc "$SRC" \
    -o "$OUT" \
    -sdk "$SDK_PATH" \
    -framework ScreenCaptureKit \
    -framework AVFoundation \
    -framework CoreMedia \
    -target arm64-apple-macosx14.0 \
    -O

echo "Built: $OUT"
