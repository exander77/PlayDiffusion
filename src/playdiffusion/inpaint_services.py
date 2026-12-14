"""Fit optional speech workers' replacements to the recording's word clock."""

from math import gcd

import numpy as np
from scipy.signal import resample_poly

from .edit_spans import EditSpan, has_speech_gap


WORKERS = {
    "cosyvoice-tts": "CosyVoice 3 Base",
    "cosyvoice-rl": "CosyVoice 3 RL",
    "qwen-tts": "Qwen3-TTS",
    "firered-instruct": "FireRedTTS3-Instruct",
    "voicecraft": "VoiceCraft",
}


def _masks(edits, words, widen):
    """Keep the original alignment when repeated words occur in the same window."""
    masks = []
    for edit in edits:
        a, b = edit.ref_start_idx, edit.ref_end_idx
        x, y = edit.hyp_start_idx, edit.hyp_end_idx
        if widen:
            if a and x and not has_speech_gap(words, a):
                a, x = a - 1, x - 1
            if b < len(words) and not has_speech_gap(words, b):
                b, y = b + 1, y + 1
        if masks and a < masks[-1][1]:
            prev_a, prev_b, prev_x, prev_y = masks.pop()
            a, b, x, y = prev_a, max(b, prev_b), prev_x, max(y, prev_y)
        masks.append((a, b, x, y))
    return masks


def _reference(mono, rate, words, text, first, stop, side):
    """Prefer one uninterrupted run of nearby words and skip long pauses."""
    parts = []
    for step, index in ((-1, first - 1), (1, stop)):
        if (step < 0 and side == "after") or (step > 0 and side == "before"):
            continue
        if not 0 <= index < len(words):
            continue
        a, b = index, index + 1
        while 0 <= index + step < len(words):
            if has_speech_gap(words, max(index, index + step)):
                break
            index += step
            a, b = min(a, index), max(b, index + 1)
            if words[b - 1]["end"] - words[a]["start"] >= 4:
                break
        chunk = mono[round(words[a]["start"] * rate):round(words[b - 1]["end"] * rate)]
        if len(chunk) and chunk.std() >= 16 / 32768:
            parts.append((chunk, " ".join(text[a:b])))
    if parts:
        longest = max(parts, key=lambda part: len(part[0]))
        if len(longest[0]) >= rate:
            return longest
        if len(parts) == 2 and sum(len(chunk) for chunk, _ in parts) >= rate:
            left, right = parts
            # Avoid a discontinuity between two short reference fragments.
            a, b = left[0].copy(), right[0].copy()
            fade = np.linspace(1., 0., min(round(.005 * rate), len(a), len(b)))
            a[-len(fade):] *= fade
            b[:len(fade)] *= fade[::-1]
            return np.concatenate([a, np.zeros(round(.06 * rate), np.float32), b]), left[1] + " " + right[1]
    if side == "both":
        # A short line may have no spare second outside the mask. The
        # original performance can still condition TTS with its own text.
        a, b = first, stop
        while a and not has_speech_gap(words, a):
            a -= 1
        while b < len(words) and not has_speech_gap(words, b):
            b += 1
        if not any(has_speech_gap(words, i) for i in range(first + 1, stop)):
            chunk = mono[round(words[a]["start"] * rate):round(words[b - 1]["end"] * rate)]
            if rate <= len(chunk) <= 10 * rate and chunk.std() >= 16 / 32768:
                return chunk, " ".join(text[a:b])
    raise ValueError("This voice needs at least one second of nearby speech. Try Both sides, "
                     "keep neighboring words, select a shorter phrase or use F5-TTS.")


def _native_clip(mono, rate, words, first, stop, limit):
    """Exclude remote dialogue when several independent edits share one crop."""
    left, right = first, stop
    while left > 0 and first - left < 6 and words[first]["start"] - words[left - 1]["start"] <= 5:
        left -= 1
    while right < len(words) and right - stop < 6 and words[right]["end"] - words[stop - 1]["end"] <= 5:
        right += 1
    while words[right - 1]["end"] - words[left]["start"] > limit:
        if left == first and right == stop:
            raise ValueError(f"Select a shorter phrase. This editor accepts at most {limit} seconds of audio.")
        if first - left >= right - stop:
            left += 1
        else:
            right -= 1
    a = round(words[left]["start"] * rate) if left else 0
    b = round(words[right - 1]["end"] * rate) if right < len(words) else len(mono)
    if b - a > limit * rate:
        a, b = round(words[left]["start"] * rate), round(words[right - 1]["end"] * rate)
    return left, right, a, mono[a:b]


def render_service_excerpt(excerpt, edits, mono, rate, alignment):
    from .inpaint_tts import BACKENDS, synthesize_replacement
    from .video_dub import _fit

    backend = excerpt.inpaint_backend
    words = excerpt.input_word_times
    source, target = excerpt.input_text.split(), excerpt.output_text.split()
    masks = _masks(edits, words, not excerpt.preserve_neighbor_words)
    generated, spans, replacements, details = mono.copy(), [], [], []
    for first, stop, x, y in masks:
        left = round(words[first]["start"] * rate)
        right = min(len(mono), round(words[stop - 1]["end"] * rate))
        if right - left < round(.04 * rate):
            raise ValueError("This word is shorter than 40 ms. Include a neighboring word or check the ASR timing.")
        new_words = target[x:y]
        if backend in BACKENDS:
            reference, prompt = _reference(mono, rate, words, source, first, stop, excerpt.reference_context)
            native_rate, pcm = synthesize_replacement(backend, " ".join(new_words), reference, rate, prompt)
        else:
            from .inpaint_native import native_replacement

            a, b, origin, clip = _native_clip(mono, rate, words, first, stop,
                                              16 if backend == "voicecraft" else 20)
            native_rate, pcm = native_replacement(
                backend, clip, rate, source[a:b], first - a, stop - a, new_words,
                (left - origin) / rate, (right - origin) / rate, alignment=alignment,
            )
        if native_rate != rate:
            divisor = gcd(rate, native_rate)
            pcm = resample_poly(pcm, rate // divisor, native_rate // divisor)
        count = right - left
        if not .5 <= len(pcm) / count <= 2:
            raise ValueError(f"Generated {len(pcm) / rate:.2f} s for a {count / rate:.2f} s slot. "
                             "Include another word in the replacement or turn off Preserve neighboring words.")
        # A few tens of milliseconds can contain an entire final consonant.
        generated[left:right] = _fit(pcm, rate, count, tolerance_seconds=.005)
        spans.append(EditSpan(left / rate, right / rate, left / rate, right / rate))
        replacements.append((left, right))
        details.append(dict(native_rate_hz=native_rate, generated_seconds=len(pcm) / rate,
                            target_seconds=count / rate, tempo_ratio=len(pcm) / count))
    return generated, spans, replacements, details
