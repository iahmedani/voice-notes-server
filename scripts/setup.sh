#!/bin/bash
set -e
VAULT="${VAULT_PATH:-$(find "$HOME" -maxdepth 5 -name ".obsidian" -type d 2>/dev/null | head -1 | sed 's|/.obsidian||')}"
PLUGIN_DIR="$VAULT/.obsidian/plugins/voice-notes-local"
PY_DIR="$HOME/.voice-notes-whisper"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

echo ""
echo "Voice Notes v3 — Setup"
echo ""

[ ! -d "$VAULT" ] && echo "Vault not found: $VAULT" && exit 1
command -v ffmpeg &>/dev/null || brew install ffmpeg
command -v python3 &>/dev/null || { echo "Python3 required"; exit 1; }
command -v node &>/dev/null || { echo "Node.js required"; exit 1; }

echo "Building plugin..."
cd "$ROOT"
[ ! -d node_modules ] && npm install --silent
node esbuild.config.mjs production
mkdir -p "$PLUGIN_DIR"
cp main.js manifest.json "$PLUGIN_DIR/"
touch "$PLUGIN_DIR/styles.css"
echo "Plugin installed"

# Build Swift audio capture helper (macOS 14+ ScreenCaptureKit)
echo "Building audio capture helper..."
if command -v swiftc &>/dev/null; then
    NATIVE_DIR="$ROOT/native"
    SWIFT_SRC="$NATIVE_DIR/vn-audio-capture/main.swift"
    SWIFT_OUT="$PLUGIN_DIR/vn-audio-capture"
    if [ -f "$SWIFT_SRC" ]; then
        swiftc "$SWIFT_SRC" \
            -o "$SWIFT_OUT" \
            -framework ScreenCaptureKit \
            -framework AVFoundation \
            -framework CoreMedia \
            -target arm64-apple-macosx14.0 \
            -O 2>/dev/null && echo "Audio capture helper built" || echo "Swift build skipped (macOS 14+ SDK required)"
        # Also copy to Python dir for standalone use
        [ -f "$SWIFT_OUT" ] && cp "$SWIFT_OUT" "$PY_DIR/"
    else
        echo "Swift source not found, skipping"
    fi
else
    echo "swiftc not found, skipping audio capture helper (install Xcode CLI tools)"
fi

echo "Setting up Python..."
mkdir -p "$PY_DIR"
[ ! -d "$PY_DIR/venv" ] && python3 -m venv "$PY_DIR/venv"
source "$PY_DIR/venv/bin/activate"
pip install --quiet --upgrade pip
pip install --quiet -r "$ROOT/docker/requirements.txt"
cp "$ROOT/docker/server.py" "$PY_DIR/"
cp "$ROOT/docker/diarization.py" "$PY_DIR/"
deactivate
echo "Python ready"

cat > "$PY_DIR/start-server.sh" << 'LAUNCHER'
#!/bin/bash
cd "$HOME/.voice-notes-whisper"
source venv/bin/activate
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
python server.py --backend mlx --no-diarization "$@"
LAUNCHER
chmod +x "$PY_DIR/start-server.sh"

cat > "$PY_DIR/stop-server.sh" << 'STOPPER'
#!/bin/bash
pkill -f "server.py" 2>/dev/null && echo "Server stopped" || echo "Not running"
STOPPER
chmod +x "$PY_DIR/stop-server.sh"

echo ""
echo "===== Setup complete! ====="
echo ""
echo "OPTION A — Native (fast, MLX GPU):"
echo "  ~/.voice-notes-whisper/start-server.sh"
echo ""
echo "OPTION B — Docker (portable, CPU):"
echo "  cd $ROOT && docker compose up -d"
echo ""
echo "Then in Obsidian: enable plugin + click mic"
echo ""
