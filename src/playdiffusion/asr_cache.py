"""Persist ASR text and timestamps for an exact recording and transcription request."""

import hashlib
import json
import logging
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import soundfile as sf

from playdiffusion.local_asr import has_repetition_loop
from playdiffusion.qwen_asr_backend import QWEN_ALIGNER, QWEN_BACKEND, QWEN_MODEL

_LOG = logging.getLogger(__name__)
_VERSION = 1  # Bump when transcription options or the result schema change.


def _cache_entry(audio_path, backend_choice, local_model, *, language="en"):
    with open(audio_path, "rb") as audio:
        audio_hash = hashlib.file_digest(audio, "sha256").hexdigest()

    remote = backend_choice == "OpenAI Whisper API"
    request = {
        "version": _VERSION,
        "audio_sha256": audio_hash,
        "backend": backend_choice,
        "model": "whisper-1" if remote else local_model,
        "language": "auto" if remote or language is None else language,
    }
    if backend_choice == QWEN_BACKEND:
        request.update(model=QWEN_MODEL, aligner=QWEN_ALIGNER, language="English")
    key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
    root = Path(os.environ.get("PLAYDIFFUSION_ASR_CACHE_DIR", "~/.cache/playdiffusion/asr")).expanduser()
    return root / f"{key}.json", request


def is_cacheable_transcript(backend_choice, text, words, *, audio_path=None):
    """Only reuse word timings the local editor can map to this recording."""
    from playdiffusion.local_inpaint import _aligned_times

    if not isinstance(text, str) or not isinstance(words, list) or not words:
        return False
    if any(not isinstance(entry, dict) for entry in words):
        return False
    duration = math.inf
    if audio_path is not None:
        try:
            duration = sf.info(audio_path).duration
        except (sf.LibsndfileError, OSError):
            # Some upload containers are decoded by FFmpeg. We can still
            # verify their word mapping and all relative time boundaries.
            pass
    try:
        if not _aligned_times(text.split(), words, duration):
            return False
    except OverflowError:  # An invalid JSON integer may exceed the float range.
        return False
    return backend_choice not in ("Local Whisper", QWEN_BACKEND) or not has_repetition_loop(text, words)


def _usable_reference_text(text):
    return isinstance(text, str) and bool(text.strip()) and not has_repetition_loop(text, [])


def lookup_asr(audio_path, backend_choice, local_model, *, language="en", allow_text_only=False):
    """Return (text, word_times) for this recording and configuration, or None."""
    try:
        path, request = _cache_entry(audio_path, backend_choice, local_model, language=language)
        with path.open(encoding="utf-8") as file:
            record = json.load(file)
        if isinstance(record, dict) and record.get("request") == request:
            text, words = record.get("text"), record.get("word_times")
            if allow_text_only and record.get("text_only") is True and words == [] and _usable_reference_text(text):
                return text, []
            if is_cacheable_transcript(backend_choice, text, words, audio_path=audio_path):
                return text, words
    except FileNotFoundError:
        pass
    except (OSError, ValueError, OverflowError) as error:
        _LOG.warning("Could not read the ASR cache entry: %s", error)
    return None


def store_asr(audio_path, backend_choice, local_model, text, word_times, *, language="en", allow_text_only=False):
    """Atomically store a completed transcription; cache errors leave ASR usable."""
    temp_path = None
    try:
        timed = is_cacheable_transcript(backend_choice, text, word_times, audio_path=audio_path)
        if not timed and not (allow_text_only and _usable_reference_text(text)):
            return False
        path, request = _cache_entry(audio_path, backend_choice, local_model, language=language)
        path.parent.mkdir(parents=True, exist_ok=True)
        words = [
            {"word": entry["word"], "start": float(entry["start"]), "end": float(entry["end"])}
            for entry in word_times
        ] if timed else []
        record = {"request": request, "text": text, "word_times": words}
        if not timed:
            # Speech synthesis only needs the spoken words. Keep unusable
            # alignments out of both the cache and the editor's selectors.
            record["text_only"] = True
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
