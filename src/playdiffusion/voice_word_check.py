"""Optional offline check of words preserved across takes of one short line."""

import os
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np

from .local_asr import has_repetition_loop


_RATE = 16000
_LOCK = Lock()


@lru_cache(maxsize=1)
def _load(path):
    import whisper

    # A model name can trigger a download. An absolute checkpoint path cannot.
    return whisper.load_model(str(path), device="cpu")


def _cached_model():
    root = Path(os.getenv("XDG_CACHE_HOME") or "~/.cache").expanduser().absolute() / "whisper"
    for name in ("small", "base", "tiny"):
        path = root / (name + ".pt")
        try:
            if path.is_file():
                return _load(path)
        except Exception:
            # A larger checkpoint may still be downloading in the ASR tab.
            continue
    return None


def _audio(samples, rate):
    from scipy.signal import resample_poly

    x = np.asarray(samples, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if x.ndim != 1 or rate < 8000 or not .6 * rate <= len(x) <= 15 * rate:
        return None
    if not np.isfinite(x).all() or x.std() < 1e-4:
        return None
    if rate != _RATE:
        x = resample_poly(x, _RATE, rate)
    # Leave space for the first phoneme, including on isolated single words.
    return np.pad(x, (round(.12 * _RATE), 0))


def _decode(model, clips, language=None):
    import torch
    import whisper

    # Exactly one Whisper window per line. Decoding the source separately
    # lets every candidate use the same language without another detection.
    inputs = torch.stack([whisper.log_mel_spectrogram(whisper.pad_or_trim(x), n_mels=model.dims.n_mels)
                          for x in clips])
    options = whisper.DecodingOptions(language=language, fp16=False, temperature=0, without_timestamps=True)
    return model.decode(inputs, options)


def _words(result):
    # Exclude uncertain or looping transcriptions before ranking a take.
    reliable = result.avg_logprob >= -1 and result.no_speech_prob < .6 and result.compression_ratio <= 2.4
    if not reliable or not result.language or not result.text or has_repetition_loop(result.text, []):
        return ""
    text = unicodedata.normalize("NFKC", result.text).casefold()
    text = re.sub(r"(?<=\w)['’](?=\w)", "", text)
    words = re.findall(r"[^\W_]+", text)
    if result.language in ("zh", "yue", "ja", "th", "lo", "km", "my"):
        # A sentence may have no spaces. Compare individual characters.
        return " ".join("".join(words))
    return " ".join(words)


def _agreement(model, source, takes):
    from jiwer import wer

    original, = _decode(model, [source])
    reference = _words(original)
    if not reference or (original.language_probs and original.language_probs[original.language] < .35):
        return None
    indices = [i for i, x in enumerate(takes) if x is not None]
    decoded = _decode(model, [takes[i] for i in indices], original.language)
    scores = [None] * len(takes)
    for i, result in zip(indices, decoded, strict=True):
        words = _words(result)
        if words:
            scores[i] = max(0., 1. - wer(reference, words))
    return scores


def make_word_check():
    """Return a lazy CPU scorer. Unavailable measurements have no ranking weight."""
    # Remember a missing checkpoint just for this conversion. A later request
    # can use weights that the ASR tab has since downloaded.
    get_model = lru_cache(maxsize=1)(_cached_model)

    def word_check(source, mixes, rate):
        try:
            original = _audio(source, rate)
            if original is None:
                return None
            takes = [_audio(x, rate) if len(x) == len(source) else None for x in mixes]
            if not any(x is not None for x in takes):
                return None
            # Whisper installs temporary key/value cache hooks during decode.
            with _LOCK:
                model = get_model()
                if model is not None:
                    return _agreement(model, original, takes)
        except Exception:
            # Keep conversion available even without a working local ASR.
            return None
        return None

    return word_check
