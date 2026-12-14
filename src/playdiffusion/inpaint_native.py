"""Use a native speech editor for one selected phrase in a local excerpt."""

import io
import os
from functools import cached_property
from math import gcd
from types import SimpleNamespace

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .qwen_asr_backend import QWEN_ALIGNER, _RATE, _aligned_words, _letters
from .tts_workflow import read_speech


_EDITORS = {
    "firered-instruct": ("FireRedTTS3-Instruct", 7878, 20),
    "voicecraft": ("VoiceCraft", 7879, 16),
}


class NativeAlignment:
    """Share one lazy forced aligner between the edits of a single run."""

    @cached_property
    def model(self):
        import torch
        from qwen_asr import Qwen3ForcedAligner

        gpu = torch.cuda.is_available()
        return Qwen3ForcedAligner.from_pretrained(
            QWEN_ALIGNER, device_map="cuda:0" if gpu else "cpu",
            dtype=torch.float16 if gpu and not torch.cuda.is_bf16_supported() else torch.bfloat16,
            attn_implementation="sdpa",
        )

    def locate(self, samples, rate, target_text, first, stop):
        """Locate the edited words on the new clock, including repeated phrases."""
        import torch

        divisor = gcd(rate, _RATE)
        chunk = resample_poly(samples, _RATE // divisor, rate // divisor)
        aligner = self.model
        with torch.inference_mode():
            stamps, = aligner.align(audio=(chunk, _RATE), text=target_text, language="English")
            _, words = _aligned_words(SimpleNamespace(text=target_text, time_stamps=stamps),
                                      0, len(samples) / rate, chunk=chunk, aligner=aligner)
        return words[first]["start"], words[stop - 1]["end"]


def _spoken_count(tokens):
    # Standalone punctuation attaches to adjacent words in _aligned_words.
    return sum(bool(_letters(token)) for token in tokens)


def native_replacement(backend, mono, rate, source_words, first, stop, replacement_words,
                       start, end, *, alignment=None):
    """Send only this excerpt and isolate its replacement for the shared mixer.

    Word indices are half-open in source_words. Times are seconds relative to
    the excerpt. Supply a NativeAlignment instance to reuse it across edits.
    """
    import httpx

    if backend not in _EDITORS:
        raise ValueError("Choose FireRedTTS3-Instruct or VoiceCraft for native speech editing.")
    label, port, limit = _EDITORS[backend]
    if mono.ndim != 1 or rate <= 0 or not len(mono) or not np.isfinite(mono).all():
        raise ValueError(f"{label} needs a nonempty mono audio excerpt.")
    if len(mono) > limit * rate:
        raise ValueError(f"{label} accepts at most {limit} seconds of context. Select a shorter phrase.")
    if not (0 <= first <= stop <= len(source_words) and 0 <= start <= end <= (len(mono) + .5) / rate):
        raise ValueError(f"Select words and times inside the {label} excerpt.")
    count = _spoken_count(replacement_words)
    if not count:
        raise ValueError(f"Provide spoken replacement words for {label}.")
    prefix = source_words[:first]
    target_text = " ".join([*prefix, *replacement_words, *source_words[stop:]])
    data = {
        "source_text": " ".join(source_words), "target_text": target_text,
        "original": " ".join(source_words[first:stop]), "replacement": " ".join(replacement_words),
        "start": start, "end": end,
    }
    buffer = io.BytesIO()
    sf.write(buffer, mono, rate, format="WAV", subtype="FLOAT")
    variable = "PLAYDIFFUSION_" + backend.replace("-", "_").upper() + "_URL"
    url = os.getenv(variable, f"http://127.0.0.1:{port}").rstrip("/")
    try:
        response = httpx.post(
            url + "/edit", data=data, files={"audio": ("excerpt.wav", buffer.getvalue(), "audio/wav")},
            timeout=httpx.Timeout(1800, connect=5), trust_env=False,
        )
    except httpx.ConnectError as error:
        raise RuntimeError(f"Cannot connect to {label}. Start it with "
                           f"'docker compose up -d --build {backend}'.") from error
    except httpx.RequestError as error:
        raise RuntimeError(f"{label} did not complete the edit. Check the {backend} logs.") from error

    output_rate, samples = read_speech(response, label, backend)
    scope = response.headers.get("X-Edit-Scope")
    if scope == "full":
        # A worker may re-synthesize the entire clip and change the spacing
        # of every word. Never crop its new waveform at the old timestamps.
        left, right = (response.headers.get(f"X-Edit-{key}") for key in ("Start", "End"))
        if left is None and right is None:
            offset = _spoken_count(prefix)
            try:
                left, right = (alignment or NativeAlignment()).locate(
                    samples, output_rate, target_text, offset, offset + count)
            except (ValueError, IndexError) as error:
                raise ValueError(f"Could not align the {label} edit with its new transcript. "
                                 "Try a longer phrase or another editor.") from error
        else:
            try:
                left, right = float(left), float(right)
            except (TypeError, ValueError) as error:
                raise RuntimeError(f"{label} returned invalid edit timings.") from error
        if not 0 <= left < right <= len(samples) / output_rate:
            raise RuntimeError(f"{label} returned edit timings outside the generated recording.")
        samples = samples[round(left * output_rate):round(right * output_rate)]
    elif scope != "replacement":
        raise RuntimeError(f"{label} did not identify the edited region. Rebuild the {backend} service.")
    if not len(samples) or samples.std() < 1e-5:
        raise ValueError(f"{label} returned no audible speech in the edited region.")
    return output_rate, samples
