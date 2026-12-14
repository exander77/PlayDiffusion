"""English Qwen transcription with forced word alignment for local inpainting."""

import logging
import math

from playdiffusion.local_asr import _recovery_speech_intervals


QWEN_BACKEND = "Qwen3-ASR-1.7B"
QWEN_MODEL = "Qwen/Qwen3-ASR-1.7B"
QWEN_ALIGNER = "Qwen/Qwen3-ForcedAligner-0.6B"
_RATE = 16000
_LOG = logging.getLogger(__name__)


def _letters(word):
    return "".join(char for char in word.casefold() if char.isalnum())


def _resolve_collapsed_words(bounds, words, duration):
    """Resolve coincident word boundaries within half an aligner tick (40 ms)."""
    i = 0
    while i < len(bounds):
        point, end = bounds[i]
        if point != end:
            i += 1
            continue
        stop = i + 1
        while stop < len(bounds) and bounds[stop] == [point, point]:
            stop += 1
        low, high = max(0.0, point - .04), min(duration, point + .04)
        previous = bounds[i - 1] if i else None
        following = bounds[stop] if stop < len(bounds) else None
        left = max(low, previous[1]) if previous else low
        right = min(high, following[0]) if following else high
        # A local edit needs one 20 ms codec token per word. Use unclaimed time
        # first. When boundaries touch, share only the adjacent, quantized edges.
        needed = (stop - i) * .02
        if right - left < needed - 1e-8:
            if previous:
                left = max(low, min(previous[1], previous[0] + .02))
            if following:
                right = min(high, max(following[0], following[1] - .02))
            if right - left < needed - 1e-8:
                raise ValueError(f"Qwen could not resolve the timing of {words[i]!r}. Try another ASR backend.")
            if previous:
                previous[1] = min(previous[1], left)
            if following:
                following[0] = max(following[0], right)
        edges = [left + (right - left) * j / (stop - i) for j in range(stop - i)] + [right]
        bounds[i:stop] = [list(pair) for pair in zip(edges, edges[1:])]
        i = stop


def _alignment_bounds(surfaces, alignment, duration):
    items = [item for item in (alignment or []) if _letters(item.text)]
    if len(surfaces) != len(items):
        raise ValueError("Qwen's forced aligner did not time every transcribed word. Try another ASR backend.")
    bounds = []
    previous_end = 0.0
    for word, item in zip(surfaces, items):
        if _letters(word) != _letters(item.text):
            raise ValueError(f"Qwen's alignment does not match the transcript at {word!r}. Try another ASR backend.")
        start, end = float(item.start_time), float(item.end_time)
        # Qwen predicts boundaries on an 80 ms grid. A final step can straddle EOF.
        if not (math.isfinite(end) and previous_end <= start <= min(end, duration) and end <= duration + 0.08):
            raise ValueError(f"Qwen could not locate {word!r} in the audio. Try another ASR backend.")
        previous_end = end
        bounds.append([start, min(end, duration)])
    return bounds


def _refine_alignment(bounds, surfaces, text, chunk, duration, aligner):
    import numpy as np

    # Shift the 80 ms prediction grid by half a tick and align the same text
    # again. This is a second forced alignment, never a second transcription.
    shifted_audio = np.pad(chunk, (round(_RATE * .04), 0))
    alignment, = aligner.align(audio=(shifted_audio, _RATE), text=text, language="English")
    shifted = _alignment_bounds(surfaces, alignment, duration + .04)
    refined = [[min(duration, max(0., round(t - .04, 6))) for t in pair] for pair in shifted]

    collapsed = [start == end for start, end in bounds]
    proposed = [list(pair) for pair in bounds]
    for i, (start, end) in enumerate(refined):
        if collapsed[i] and start < end:
            proposed[i] = [start, end]
            if i and not collapsed[i - 1]:
                proposed[i - 1][1] = min(proposed[i - 1][1], start)
            if i + 1 < len(bounds) and not collapsed[i + 1]:
                proposed[i + 1][0] = max(proposed[i + 1][0], end)

    # Prefer the original confident intervals. If the measured grids disagree
    # enough to cross one another, use a complete valid acoustic alignment.
    previous_end = 0.0
    for i, (start, end) in enumerate(proposed):
        if start < previous_end or end < start or (start == end and not collapsed[i]):
            return refined if all(a < b for a, b in refined) else bounds
        previous_end = end
    return proposed


def _aligned_words(result, offset, duration, *, chunk=None, aligner=None):
    from playdiffusion.local_inpaint import _word_key

    # The English aligner strips punctuation, including hyphens and curly
    # apostrophes. Keep the written transcript as the source for edit text.
    surfaces = []
    prefix = ""
    for token in result.text.split():
        if _letters(token):
            surfaces.append(prefix + token)
            prefix = ""
        elif surfaces:
            surfaces[-1] += token
        else:
            prefix += token

    bounds = _alignment_bounds(surfaces, result.time_stamps, duration)
    if aligner is not None and any(a == b for a, b in bounds):
        try:
            bounds = _refine_alignment(bounds, surfaces, result.text, chunk, duration, aligner)
        except (ValueError, RuntimeError):
            _LOG.warning("Qwen's shifted alignment was unavailable; using the original timestamp grid", exc_info=True)
    _resolve_collapsed_words(bounds, surfaces, duration)
    words = [{"word": _word_key(word), "start": offset + start, "end": offset + end}
             for word, (start, end) in zip(surfaces, bounds)]
    return " ".join(surfaces), words


def _load_model():
    import torch
    from qwen_asr import Qwen3ASRModel

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device != "cpu" and not torch.cuda.is_bf16_supported() else torch.bfloat16
    options = dict(device_map=device, dtype=dtype, attn_implementation="sdpa")
    return Qwen3ASRModel.from_pretrained(
        QWEN_MODEL, **options, forced_aligner=QWEN_ALIGNER, forced_aligner_kwargs=options,
        max_inference_batch_size=1, max_new_tokens=1024,
    )


def transcribe_qwen(audio_path, progress=None):
    from whisper import load_audio

    if progress is not None:
        progress(.02, "Reading audio")
    audio = load_audio(str(audio_path), sr=_RATE)
    if not audio.any():
        return "", []

    import torch
    from qwen_asr.inference.utils import split_audio_into_chunks

    if progress is not None:
        progress(.06, "Finding speech intervals")
    try:
        intervals = _recovery_speech_intervals(audio)
    except Exception:
        _LOG.exception("Speech detection failed; transcribing the complete recording with Qwen")
        intervals = None

    texts, words = [], []
    if progress is not None:
        progress(.12, "Loading Qwen3-ASR and the word aligner")
    model = _load_model()
    with torch.inference_mode():
        for start, end in intervals or [(0.0, len(audio) / _RATE)]:
            a, b = round(start * _RATE), round(end * _RATE)
            # Keep each call below the aligner's 180 s limit. Separate calls
            # preserve the English word break where two output chunks meet.
            for chunk, local_offset in split_audio_into_chunks(audio[a:b], _RATE, max_chunk_sec=60):
                begin = a + round(local_offset * _RATE)
                duration = min(len(chunk), b - begin) / _RATE
                if progress is not None:
                    # Measure completed audio on the original timeline, including skipped silences.
                    chunk_start = begin / _RATE
                    progress(.20 + .75 * begin / len(audio),
                             f"Qwen3-ASR · Transcribing and aligning {chunk_start:.1f}–{chunk_start + duration:.1f} s")
                result, = model.transcribe(audio=(chunk, _RATE), language="English", return_time_stamps=True)
                text, aligned = _aligned_words(result, begin / _RATE, duration, chunk=chunk,
                                              aligner=model.forced_aligner)
                if text:
                    texts.append(text)
                    words.extend(aligned)
    return " ".join(texts), words
