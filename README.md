# Voice Notes Server

Local Whisper transcription server for the [Voice Notes](https://github.com/iahmedani/obsidian-voice-notes) Obsidian plugin. Runs entirely on your machine — your audio never leaves your device.

## Features

- Local Whisper transcription (MLX on Apple Silicon, faster-whisper on CPU)
- Speaker diarization via pyannote-audio
- AI summarization proxy (Anthropic, OpenAI, Ollama)
- Action item extraction from meeting transcripts
- Translation support

## Quick start

### Option 1: Native macOS (Apple Silicon GPU — fastest)

```bash
# Clone and set up
git clone https://github.com/iahmedani/voice-notes-server.git
cd voice-notes-server
bash scripts/setup.sh

# Start the server
~/.voice-notes-whisper/start-server.sh --model mlx-community/whisper-large-v3-turbo
```

### Option 2: Docker (any OS, CPU)

```bash
git clone https://github.com/iahmedani/voice-notes-server.git
cd voice-notes-server

# Set your HuggingFace token (for speaker diarization)
cp .env.example .env
# Edit .env with your token

# Start
docker compose up -d
```

The server runs on `http://127.0.0.1:5678`.

## API endpoints

| Endpoint | Method | Description |
| --- | --- | --- |
| `/health` | GET | Server status and available features |
| `/transcribe` | POST | Transcribe audio (PCM float32 base64) |
| `/summarize` | POST | Generate AI meeting summary |
| `/translate` | POST | Translate text to English |
| `/extract-actions` | POST | Extract action items from transcript |

## Models

### Native (MLX — Apple Silicon)

| Model | Speed | Quality |
| --- | --- | --- |
| `mlx-community/whisper-large-v3-turbo` | Fastest | Very good |
| `mlx-community/distil-whisper-large-v3` | Fast | Good |
| `mlx-community/whisper-large-v3` | Slow | Best |

### Docker (faster-whisper — CPU)

Default: `Systran/faster-distil-whisper-large-v3`

## Speaker diarization

For server-side speaker diarization (used when stereo audio is not available):

1. Get a HuggingFace token at https://huggingface.co/settings/tokens
2. Accept the model terms at https://huggingface.co/pyannote/speaker-diarization-community-1
3. Set `HF_TOKEN` environment variable
4. Start server without `--no-diarization`

Note: The Obsidian plugin handles speaker identification automatically when using ScreenCaptureKit (macOS 14+) by comparing system audio vs mic energy. Server-side diarization is only needed for mic-only captures.

## Configuration

```bash
# Start with specific model
~/.voice-notes-whisper/start-server.sh --model mlx-community/whisper-large-v3-turbo

# Start with diarization enabled (needs HF_TOKEN)
export HF_TOKEN=hf_your_token
~/.voice-notes-whisper/start-server.sh --model mlx-community/whisper-large-v3-turbo

# All options
python server.py --help
```

## System audio capture (macOS)

The `native/` directory contains a Swift binary that captures system audio via ScreenCaptureKit (macOS 14+). It's compiled automatically by `scripts/setup.sh` and used by the Obsidian plugin for meeting mode.

## License

MIT
