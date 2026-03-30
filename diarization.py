"""
Speaker Diarization module using pyannote-audio.
Requires: pip install pyannote.audio torch torchaudio
Requires: HuggingFace token with access to pyannote models
"""

import logging
import time

log = logging.getLogger("whisper-server")

PIPELINE = None


def load_pipeline(hf_token):
    """Load pyannote speaker diarization pipeline.

    First tries loading from local HF cache (offline, no network).
    Falls back to downloading from HuggingFace Hub if not cached.
    """
    global PIPELINE
    if PIPELINE is not None:
        return True
    if not hf_token:
        log.warning("No HuggingFace token — diarization unavailable")
        return False
    try:
        import os
        from pyannote.audio import Pipeline

        from huggingface_hub import try_to_load_from_cache
        model_id = "pyannote/speaker-diarization-community-1"
        log.info("Loading pyannote diarization pipeline...")
        start = time.time()

        # Check if model is cached by looking for its config file
        cached = try_to_load_from_cache(model_id, "config.yaml")
        if cached is not None:
            log.info("Found model in local cache, loading offline...")
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            try:
                PIPELINE = Pipeline.from_pretrained(model_id, token=hf_token)
                log.info(f"Diarization pipeline loaded from cache in {time.time() - start:.1f}s")
                return True
            except Exception as e:
                log.warning(f"Offline load failed ({e}), trying online...")
            finally:
                os.environ.pop("HF_HUB_OFFLINE", None)
                os.environ.pop("TRANSFORMERS_OFFLINE", None)

        # Not cached or offline load failed — download from HuggingFace
        log.info("Downloading model from HuggingFace...")
        PIPELINE = Pipeline.from_pretrained(model_id, token=hf_token)
        log.info(f"Diarization pipeline loaded in {time.time() - start:.1f}s")
        return True
    except ImportError:
        log.error("pyannote.audio not installed. Run: pip install pyannote.audio torch torchaudio")
        return False
    except Exception as e:
        log.error(f"Failed to load diarization: {e}")
        return False


def is_available():
    return PIPELINE is not None


def diarize(wav_path, num_speakers=None, min_speakers=None, max_speakers=None):
    """Run speaker diarization on a WAV file. Returns pyannote Annotation or None."""
    if PIPELINE is None:
        return None

    kwargs = {}
    if num_speakers:
        kwargs["num_speakers"] = num_speakers
    if min_speakers:
        kwargs["min_speakers"] = min_speakers
    if max_speakers:
        kwargs["max_speakers"] = max_speakers

    log.info(f"Running diarization... {kwargs if kwargs else '(auto-detect speakers)'}")
    start = time.time()

    # Load audio as waveform tensor (bypasses broken torchcodec in Docker)
    import torch
    import soundfile as sf_lib
    audio_data, sr = sf_lib.read(wav_path, dtype="float32")
    waveform = torch.from_numpy(audio_data).unsqueeze(0)
    if sr != 16000:
        import torchaudio
        waveform = torchaudio.functional.resample(waveform, sr, 16000)
        sr = 16000
    audio_input = {"waveform": waveform, "sample_rate": sr}
    result = PIPELINE(audio_input, **kwargs)

    log.info(f"Diarization complete in {time.time() - start:.1f}s")
    return result


def align_with_transcript(whisper_segments, diarization_result):
    """
    Merge Whisper segments with pyannote speaker labels.
    Returns segments with 'speaker' field added.
    Also returns formatted text with speaker labels.
    """
    if diarization_result is None:
        return whisper_segments, None, 0

    # Build speaker timeline
    speaker_timeline = []
    dia = getattr(diarization_result, 'speaker_diarization', diarization_result)
    for turn, _, speaker in dia.itertracks(yield_label=True):
        speaker_timeline.append({
            "start": turn.start,
            "end": turn.end,
            "speaker": speaker,
        })

    # Assign speaker to each whisper segment via max overlap
    labeled_segments = []
    for seg in whisper_segments:
        seg_start = seg["start"]
        seg_end = seg["end"]
        seg_mid = (seg_start + seg_end) / 2

        best_speaker = "UNKNOWN"
        best_overlap = 0

        for sp in speaker_timeline:
            overlap_start = max(seg_start, sp["start"])
            overlap_end = min(seg_end, sp["end"])
            overlap = max(0, overlap_end - overlap_start)
            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = sp["speaker"]

        # Fallback: midpoint check
        if best_overlap == 0:
            for sp in speaker_timeline:
                if sp["start"] <= seg_mid <= sp["end"]:
                    best_speaker = sp["speaker"]
                    break

        labeled_segments.append({
            "start": seg["start"],
            "end": seg["end"],
            "text": seg["text"],
            "speaker": best_speaker,
        })

    # Count unique speakers
    speakers = set(s["speaker"] for s in labeled_segments if s["speaker"] != "UNKNOWN")
    num_speakers = len(speakers)

    # Build formatted text with speaker labels
    text_parts = []
    current_speaker = None
    for seg in labeled_segments:
        sp = seg.get("speaker", "UNKNOWN")
        if sp != current_speaker:
            current_speaker = sp
            text_parts.append(f"\n\n**{sp}:** {seg['text']}")
        else:
            text_parts.append(seg["text"])

    diarized_text = " ".join(text_parts).strip()

    return labeled_segments, diarized_text, num_speakers
