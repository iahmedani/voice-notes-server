#!/usr/bin/env python3
"""Voice Notes Server v5 — FastAPI + uvicorn, MLX / faster-whisper backends"""
import argparse, asyncio, base64, json, logging, os, platform, re, tempfile, threading, time, warnings

warnings.filterwarnings("ignore", message="torchcodec is not installed correctly")
os.environ.setdefault("TORCHCODEC_DISABLE_IMPORT", "1")

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import numpy as np
import soundfile as sf
import requests as http_requests
import uvicorn
import diarization

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("whisper-server")

# ── globals ──
BACKEND = None          # "mlx" or "faster-whisper"
MODEL_NAME = None
whisper_model = None    # faster-whisper WhisperModel instance (unused for mlx)
IS_DOCKER = False

DEFAULT_MODELS = {
    "mlx": "mlx-community/distil-whisper-large-v3",
    "faster-whisper": "Systran/faster-distil-whisper-large-v3",
}

# Map legacy MLX model names to faster-whisper equivalents
MLX_TO_FW = {
    "mlx-community/whisper-tiny": "tiny",
    "mlx-community/whisper-base": "base",
    "mlx-community/whisper-small": "small",
    "mlx-community/whisper-medium": "medium",
    "mlx-community/whisper-large-v3-turbo": "large-v3-turbo",
    "mlx-community/distil-whisper-large-v3": "Systran/faster-distil-whisper-large-v3",
}

MEETING_NOTES_PROMPT = """Act as a highly organized project manager. Please convert the following meeting transcript into concise, professional, and actionable meeting notes to be shared with the team.

Format the output using the following sections:

1. **TL;DR / Executive Summary**: A 2-3 sentence overview of the meeting's main purpose and final outcome.

2. **Key Decisions Made**: A bulleted list of any final agreements or approvals.

3. **Action Items**: A clear table containing three columns: Task, Assignee, and Deadline (if mentioned).

4. **Key Discussion Points**: A brief summary of the main topics discussed. Please filter out small talk, filler words, and off-topic tangents.

5. **Parking Lot**: Any unresolved questions or topics pushed to the next meeting.

Here is the transcript:

{transcript}"""

EXTRACT_ACTIONS_PROMPT = """Analyze the following meeting transcript and extract structured information.
Return ONLY valid JSON in this exact format (no markdown, no explanation):
{{
  "action_items": [
    {{"task": "description", "owner": "speaker name or empty string", "due": "deadline or empty string", "priority": "high|medium|low"}}
  ],
  "decisions": ["decision 1", "decision 2"],
  "follow_ups": ["follow-up item 1"]
}}

If no items found for a category, return an empty array.

Transcript:
{transcript}"""


# ── model loading ──

# Single lock for ALL Whisper/MLX operations — MLX is not thread-safe
_inference_lock = threading.Lock()

def load_whisper(model_name):
    global MODEL_NAME, whisper_model
    with _inference_lock:
        if MODEL_NAME == model_name:
            return
        log.info(f"Loading Whisper: {model_name} (backend={BACKEND})")
        start = time.time()

        if BACKEND == "mlx":
            import mlx_whisper
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as f:
                sf.write(f.name, np.zeros(16000, dtype=np.float32), 16000)
                mlx_whisper.transcribe(f.name, path_or_hf_repo=model_name, language="en")
        else:
            from faster_whisper import WhisperModel
            fw_name = MLX_TO_FW.get(model_name, model_name)
            whisper_model = WhisperModel(fw_name, device="cpu", compute_type="int8")

        MODEL_NAME = model_name
        log.info(f"Whisper loaded in {time.time()-start:.1f}s")


def _transcribe_audio(wav_path, language, model_name):
    """Run Whisper inference (blocking, serialized). Returns (text, segments_list, detected_language)."""
    with _inference_lock:
        if BACKEND == "mlx":
            import mlx_whisper
            kwargs = {"path_or_hf_repo": model_name, "verbose": False}
            if language and language != "auto":
                kwargs["language"] = language
            result = mlx_whisper.transcribe(wav_path, **kwargs)
            text = result.get("text", "").strip()
            segments = [
                {"start": round(s.get("start", 0), 2), "end": round(s.get("end", 0), 2), "text": s.get("text", "").strip()}
                for s in result.get("segments", [])
            ]
            detected_lang = result.get("language", language if language != "auto" else "en")
            return text, segments, detected_lang
        else:
            lang = language if language != "auto" else None
            segments_gen, info = whisper_model.transcribe(wav_path, language=lang)
            segments_list = list(segments_gen)
            text = " ".join(s.text.strip() for s in segments_list)
            segments = [{"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()} for s in segments_list]
            detected_lang = info.language if hasattr(info, "language") else (language if language != "auto" else "en")
            return text, segments, detected_lang


# ── docker url fixup ──

def _fix_docker_url(url):
    if not url or not IS_DOCKER:
        return url
    return url.replace("127.0.0.1", "host.docker.internal").replace("localhost", "host.docker.internal")


# ── LLM provider helpers ──

def _call_anthropic(api_key, model, prompt, base_url=""):
    if not api_key:
        raise ValueError("Anthropic API key required")
    url = (_fix_docker_url(base_url).rstrip("/") if base_url else "https://api.anthropic.com") + "/v1/messages"
    r = http_requests.post(url, headers={"x-api-key": api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
                           json={"model": model, "max_tokens": 4096, "messages": [{"role": "user", "content": prompt}]}, timeout=120)
    r.raise_for_status()
    return r.json()["content"][0]["text"]


def _call_openai(api_key, model, base_url, prompt):
    if not api_key:
        raise ValueError("OpenAI API key required")
    url = (_fix_docker_url(base_url).rstrip("/") if base_url else "https://api.openai.com") + "/v1/chat/completions"
    r = http_requests.post(url, headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                           json={"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 4096}, timeout=120)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def _call_ollama(model, base_url, prompt):
    url = _fix_docker_url(base_url) or ("http://host.docker.internal:11434" if IS_DOCKER else "http://127.0.0.1:11434")
    r = http_requests.post(url.rstrip("/") + "/api/generate", json={"model": model, "prompt": prompt, "stream": False}, timeout=300)
    r.raise_for_status()
    return r.json().get("response", "")


def _dispatch_llm(provider, api_key, model, base_url, prompt):
    """Route to the right LLM provider. Returns response text or raises."""
    if provider == "anthropic":
        return _call_anthropic(api_key, model or "claude-sonnet-4-20250514", prompt, base_url)
    elif provider == "openai":
        return _call_openai(api_key, model or "gpt-4o", base_url, prompt)
    elif provider == "ollama":
        return _call_ollama(model or "llama3.2", base_url, prompt)
    else:
        raise ValueError(f"Unknown provider: {provider}")


# ── endpoints ──

@app.get("/health")
async def health():
    features = ["transcribe", "summarize", "translate", "extract-actions"]
    if diarization.is_available():
        features.append("diarization")
    device = "Apple Silicon (MLX)" if BACKEND == "mlx" else "CPU (faster-whisper / Docker)"
    return {"status": "ok", "model": MODEL_NAME or "not loaded", "device": device,
            "diarization": diarization.is_available(), "features": features}


@app.post("/transcribe")
async def transcribe(request: Request):
    try:
        data = await request.json()
        if not data:
            return JSONResponse({"error": "No JSON body"}, status_code=400)

        language = data.get("language", "en")
        model = data.get("model", MODEL_NAME or DEFAULT_MODELS[BACKEND])
        is_chunk = data.get("is_chunk", False)
        do_diarize = data.get("diarize", False) and not is_chunk
        num_speakers = data.get("num_speakers")
        min_speakers = data.get("min_speakers")
        max_speakers = data.get("max_speakers")

        if model != MODEL_NAME:
            await asyncio.to_thread(load_whisper, model)

        audio_b64 = data.get("audio_pcm_base64") or data.get("audio_base64")
        if not audio_b64:
            return JSONResponse({"error": "Missing audio data"}, status_code=400)

        audio_bytes = base64.b64decode(audio_b64)
        sample_rate = int(data.get("sample_rate", 16000))
        audio_format = data.get("format", "float32")

        if audio_format == "float32":
            remainder = len(audio_bytes) % 4
            if remainder:
                audio_bytes += b'\x00' * (4 - remainder)
            audio_array = np.frombuffer(audio_bytes, dtype=np.float32)
        elif audio_format == "int16":
            audio_array = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        else:
            return JSONResponse({"error": f"Unknown format: {audio_format}"}, status_code=400)

        if len(audio_array) == 0 or np.sqrt(np.mean(audio_array**2)) < 0.001:
            return {"text": "", "segments": [], "duration": 0, "processing_time": 0}

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            sf.write(tmp.name, audio_array, sample_rate)
            wav_path = tmp.name

        try:
            start_time = time.time()
            text, segments, detected_lang = await asyncio.to_thread(_transcribe_audio, wav_path, language, model)

            speakers_detected = 0
            if do_diarize and diarization.is_available():
                dia_result = await asyncio.to_thread(diarization.diarize, wav_path, num_speakers, min_speakers, max_speakers)
                if dia_result:
                    segments, diarized_text, speakers_detected = diarization.align_with_transcript(segments, dia_result)
                    if diarized_text:
                        text = diarized_text

            duration = len(audio_array) / sample_rate
            processing_time = time.time() - start_time
        finally:
            try:
                os.unlink(wav_path)
            except Exception:
                pass

        log.info(f"{'Chunk' if is_chunk else 'Full'}: {duration:.1f}s -> {processing_time:.1f}s -> {len(text.split())} words"
                 + (f" | {speakers_detected} speakers" if speakers_detected else ""))

        resp = {"text": text, "segments": segments, "duration": round(duration, 2),
                "processing_time": round(processing_time, 2), "detected_language": detected_lang}
        if speakers_detected:
            resp["speakers_detected"] = speakers_detected
            resp["diarized"] = True
        return resp
    except Exception as e:
        log.error(f"Transcription error: {e}", exc_info=True)
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/summarize")
async def summarize(request: Request):
    try:
        data = await request.json()
        if not data or "transcript" not in data:
            return JSONResponse({"error": "Missing transcript"}, status_code=400)
        transcript = data["transcript"]
        provider = data.get("provider", "anthropic")
        api_key = data.get("api_key", "")
        model = data.get("model", "")
        base_url = data.get("base_url", "")
        custom_prompt = data.get("custom_prompt", "")
        prompt = custom_prompt if custom_prompt else MEETING_NOTES_PROMPT.format(transcript=transcript)
        log.info(f"Summarizing with {provider} / {model}")
        result = await asyncio.to_thread(_dispatch_llm, provider, api_key, model, base_url, prompt)
        return {"summary": result, "provider": provider, "model": model}
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    except Exception as e:
        log.error(f"Summarize error: {e}", exc_info=True)
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/translate")
async def translate(request: Request):
    try:
        data = await request.json()
        if not data or "text" not in data:
            return JSONResponse({"error": "Missing text"}, status_code=400)
        text = data["text"]
        source_language = data.get("source_language", "unknown")
        provider = data.get("provider", "anthropic")
        api_key = data.get("api_key", "")
        model = data.get("model", "")
        base_url = data.get("base_url", "")
        prompt = f"Translate the following {source_language} text to English. Return only the translation, nothing else:\n\n{text}"
        log.info(f"Translating {source_language} -> English with {provider}")
        result = await asyncio.to_thread(_dispatch_llm, provider, api_key, model, base_url, prompt)
        return {"translation": result, "source_language": source_language, "provider": provider}
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    except Exception as e:
        log.error(f"Translation error: {e}", exc_info=True)
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/extract-actions")
async def extract_actions(request: Request):
    try:
        data = await request.json()
        if not data or "transcript" not in data:
            return JSONResponse({"error": "Missing transcript"}, status_code=400)
        transcript = data["transcript"]
        provider = data.get("provider", "anthropic")
        api_key = data.get("api_key", "")
        model = data.get("model", "")
        base_url = data.get("base_url", "")
        prompt = EXTRACT_ACTIONS_PROMPT.format(transcript=transcript)
        log.info(f"Extracting actions with {provider} / {model}")
        result = await asyncio.to_thread(_dispatch_llm, provider, api_key, model, base_url, prompt)
        try:
            parsed = json.loads(result)
        except json.JSONDecodeError:
            match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', result)
            if match:
                parsed = json.loads(match.group(1))
            else:
                parsed = {"action_items": [], "decisions": [], "follow_ups": [], "raw": result}
        return parsed
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    except Exception as e:
        log.error(f"Extract actions error: {e}", exc_info=True)
        return JSONResponse({"error": str(e)}, status_code=500)


# ── startup ──

def main():
    global BACKEND, IS_DOCKER

    parser = argparse.ArgumentParser(description="Voice Notes Server v5")
    parser.add_argument("--backend", choices=["mlx", "faster-whisper"], default=None,
                        help="Inference backend (auto-detected if omitted)")
    parser.add_argument("--model", default=None, help="Whisper model name (default per backend)")
    parser.add_argument("--port", type=int, default=5678)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--hf-token", default=os.environ.get("HF_TOKEN", ""))
    parser.add_argument("--no-diarization", action="store_true")
    args = parser.parse_args()

    # Auto-detect backend
    if args.backend:
        BACKEND = args.backend
    elif platform.system() == "Darwin" and platform.machine() == "arm64":
        BACKEND = "mlx"
    else:
        BACKEND = "faster-whisper"

    IS_DOCKER = os.path.exists("/.dockerenv")
    model = args.model or DEFAULT_MODELS[BACKEND]

    print(f"\n{'='*55}")
    print(f"  Voice Notes Server v5")
    print(f"  Backend     : {BACKEND}")
    print(f"  Whisper     : {model}")
    print(f"  Diarization : {'disabled' if args.no_diarization else 'pyannote-audio'}")
    print(f"  URL         : http://{args.host}:{args.port}")
    print(f"{'='*55}\n")

    load_whisper(model)

    if not args.no_diarization:
        hf_token = args.hf_token or os.environ.get("HF_TOKEN", "")
        if hf_token:
            diarization.load_pipeline(hf_token)
        else:
            log.info("No HF_TOKEN — diarization disabled")
            log.info("To enable: export HF_TOKEN=hf_xxx")
            if BACKEND == "mlx":
                log.info("Accept: https://huggingface.co/pyannote/speaker-diarization-community-1")
            else:
                log.info("Set HF_TOKEN in docker-compose.yml to enable")

    print(f"\nServer ready | Diarization: {'ON' if diarization.is_available() else 'OFF'}\n")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
