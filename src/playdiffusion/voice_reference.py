"""Prepare only the target voice, leaving the source timeline intact."""

from os import fspath

import numpy as np
import soundfile as sf


def _speech_ranges(audio, first, last):
    """Keep 100 ms of room on each side of speech and leave short pauses alone."""
    rate = audio.samplerate
    block = max(1, round(.02 * rate))
    frames = last - first
    audio.seek(first)
    powers = []
    # Scan in bounded blocks. Long gaps may precede the usable reference.
    for data in audio.blocks(blocksize=500 * block, frames=frames, dtype="float32", always_2d=True):
        mono = data.mean(axis=1, dtype=np.float64)
        if not np.isfinite(mono).all():
            raise ValueError("The target voice contains invalid samples.")
        starts = np.arange(0, len(mono), block)
        powers.append(np.add.reduceat(mono ** 2, starts) / np.minimum(block, len(mono) - starts))
    levels = np.sqrt(np.concatenate(powers))
    if levels.max() <= 1e-5:
        raise ValueError("Choose a reference with audible speech.")
    quiet = levels < min(.003, .02 * levels.max())
    transitions = np.flatnonzero(np.diff(quiet, prepend=False, append=False))
    guard = round(.1 * rate)
    # Keep an already valid one-second input usable by both optional services.
    budget = max(0, frames - rate)
    ranges = []
    cursor = first
    for start, stop in transitions.reshape(-1, 2):
        a = first + int(start) * block
        b = min(last, first + int(stop) * block)
        if a > first and b < last and b - a < .5 * rate:
            continue
        if a > first:
            a += guard
        if b < last:
            b -= guard
        removed = min(budget, b - a)
        if removed <= 0:
            continue
        if a > cursor:
            ranges.append((cursor, a))
        cursor = a + removed
        budget -= removed
    if cursor < last:
        ranges.append((cursor, last))
    return ranges


def prepare_reference(path, destination, *, interval=None, limit=None, skip_silence=True, details=None):
    """Extract the chosen range, trim quiet gaps, then apply the backend's time limit."""
    with sf.SoundFile(path) as audio:
        rate = audio.samplerate
        first, last = 0, len(audio)
        if interval is not None:
            first, last = (round(t * rate) for t in interval)
        if not 0 <= first < last <= len(audio):
            raise ValueError("Choose a nonempty reference inside the recording.")
        ranges = _speech_ranges(audio, first, last) if skip_silence else [(first, last)]
        retained = sum(b - a for a, b in ranges)
        length = min(retained, round(limit * rate)) if limit else retained
        if details is not None:
            details.update(
                skip_reference_silence=skip_silence, reference_original_seconds=(last - first) / rate,
                reference_silence_removed_seconds=(last - first - retained) / rate,
                reference_truncated_seconds=(retained - length) / rate, reference_seconds=length / rate,
            )
        if interval is None and length == len(audio):
            return fspath(path)

        remaining = length
        with sf.SoundFile(destination, "w", rate, audio.channels, subtype="FLOAT", format="WAV") as output:
            for start, end in ranges:
                audio.seek(start)
                count = min(remaining, end - start)
                data = audio.read(count, dtype="float32", always_2d=True)
                # Only soften new cuts in quiet audio. Never fade a word at a
                # user-selected boundary or at the model's duration limit.
                fade = min(round(.005 * rate), len(data) // 2)
                if fade and (start > first or end < last):
                    ramp = np.linspace(0, 1, fade, dtype=np.float32)[:, None]
                    if start > first:
                        data[:fade] *= ramp
                    if end < last and count == end - start:
                        data[-fade:] *= ramp[::-1]
                output.write(data)
                remaining -= count
                if not remaining:
                    break
    return fspath(destination)
