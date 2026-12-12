"""Persist ASR text and timestamps for an exact recording and transcription request."""

import hashlib
import json
import logging
import math
import os
from numbers import Real
from pathlib import Path
from tempfile import NamedTemporaryFile

from playdiffusion.local_asr import has_repetition_loop
from playdiffusion.qwen_asr_backend import QWEN_ALIGNER, QWEN_BACKEND, QWEN_MODEL

_LOG = logging.getLogger(__name__)
_VERSION = 1  # Bump when transcription options or the result schema change.


def _cache_entry(audio_path, backend_choice, local_model):
    with open(audio_path, "rb") as audio:
        audio_hash = hashlib.file_digest(audio, "sha256").hexdigest()

    remote = backend_choice == "OpenAI Whisper API"
    request = {
        "version": _VERSION,
        "audio_sha256": audio_hash,
        "backend": backend_choice,
        "model": "whisper-1" if remote else local_model,
        "language": "auto" if remote else "en",
    }
    if backend_choice == QWEN_BACKEND:
        request.update(model=QWEN_MODEL, aligner=QWEN_ALIGNER, language="English")
    key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
    root = Path(os.environ.get("PLAYDIFFUSION_ASR_CACHE_DIR", "~/.cache/playdiffusion/asr")).expanduser()
    return root / f"{key}.json", request


def is_cacheable_transcript(backend_choice, text, words):
    if not isinstance(text, str) or not isinstance(words, list):
        return False
    for entry in words:
        if not isinstance(entry, dict) or not isinstance(entry.get("word"), str):
            return False
        times = entry.get("start"), entry.get("end")
        if any(isinstance(t, bool) or not isinstance(t, Real) or not math.isfinite(t) for t in times):
            return False
        if not 0 <= times[0] <= times[1]:
            return False
    if backend_choice == QWEN_BACKEND:
        from playdiffusion.local_inpaint import _aligned_times

        # A Qwen cache hit must be usable by the timestamped local inpainter.
        if not words or not _aligned_times(text.split(), words, words[-1]["end"]):
            return False
    return backend_choice not in ("Local Whisper", QWEN_BACKEND) or not has_repetition_loop(text, words)


def lookup_asr(audio_path, backend_choice, local_model):
    """Return (text, word_times) for this recording and configuration, or None."""
    try:
        path, request = _cache_entry(audio_path, backend_choice, local_model)
        with path.open(encoding="utf-8") as file:
            record = json.load(file)
        if isinstance(record, dict) and record.get("request") == request:
            text, words = record.get("text"), record.get("word_times")
            if is_cacheable_transcript(backend_choice, text, words):
                return text, words
    except FileNotFoundError:
        pass
    except (OSError, ValueError, OverflowError) as error:
        _LOG.warning("Could not read the ASR cache entry: %s", error)
    return None


def store_asr(audio_path, backend_choice, local_model, text, word_times):
    """Atomically store a completed transcription; cache errors leave ASR usable."""
    temp_path = None
    try:
        if not is_cacheable_transcript(backend_choice, text, word_times):
            return False
        path, request = _cache_entry(audio_path, backend_choice, local_model)
        path.parent.mkdir(parents=True, exist_ok=True)
        words = [
            {"word": entry["word"], "start": float(entry["start"]), "end": float(entry["end"])}
            for entry in word_times
        ]
        record = {"request": request, "text": text, "word_times": words}
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temp_path = Path(file.name)
            json.dump(record, file, ensure_ascii=False, allow_nan=False)
        os.replace(temp_path, path)
        return True
    except (OSError, ValueError, TypeError, OverflowError) as error:
        _LOG.warning("Could not save the ASR cache entry: %s", error)
        return False
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError as error:
                _LOG.warning("Could not remove the ASR cache temporary file: %s", error)
