"""Generate just the replacement words using the existing voice-cloning workers."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from . import tts_workflow as tts


BACKENDS = (*tts.COSYVOICE_BACKENDS, "qwen-tts")


def _trim_edges(samples, rate):
    """Keep soft consonants and internal pauses when removing synthesis padding."""
    frame = round(.010 * rate)
    starts = np.arange(0, len(samples), frame)
    power = np.add.reduceat(samples ** 2, starts, dtype=np.float64)
    levels = np.sqrt(power / np.minimum(frame, len(samples) - starts))
    # Only remove very quiet edges. Short edits can consist mostly of a
    # breathy onset or a trailing fricative, so leave a small margin too.
    peak = levels.max()
    if peak < 1e-5:
        raise RuntimeError("The synthesized replacement was too quiet to use.")
    active = np.flatnonzero(levels >= min(.002, .01 * peak))
    margin = round(.025 * rate)
    first = max(0, starts[active[0]] - margin)
    last = starts[active[-1]] + frame + margin
    return samples[first:last]


def synthesize_replacement(backend, text, reference, sample_rate, reference_text):
    """Clone the neighboring voice and return (sample rate, mono replacement)."""
    if backend not in BACKENDS:
        raise ValueError("Choose CosyVoice 3 Base, CosyVoice 3 RL or Qwen3-TTS.")
    text = (text or "").strip()
    transcript = (reference_text or "").strip()
    if not text:
        raise ValueError("Select words to regenerate or enter replacement text.")
    if not transcript:
        raise ValueError("Voice cloning needs neighboring words with an ASR transcript.")
    mono = np.asarray(reference, dtype=np.float32)
    if mono.ndim != 1 or not 8000 <= sample_rate <= 192000:
        raise ValueError("Use a mono voice reference at 8–192 kHz.")
    if not sample_rate <= len(mono) <= 30 * sample_rate:
        raise ValueError(f"{tts.LABELS[backend]} needs 1–30 seconds of surrounding speech. "
                         "Try Both sides under Speaker context.")

    # The shared client opens the reference twice, for validation and encoding.
    # Use a private path so independent edits cannot share conditioning audio.
    with TemporaryDirectory(prefix="inpaint-tts-") as directory:
        path = Path(directory) / "reference.wav"
        sf.write(path, mono, sample_rate, subtype="FLOAT")
        rate, samples = tts.synthesize_service(backend, text, path, transcript, "Auto")
    return rate, _trim_edges(samples, rate)
