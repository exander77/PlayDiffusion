"""Choose alternate excerpts from one prepared CosyVoice reference."""

from tempfile import NamedTemporaryFile

import numpy as np
import soundfile as sf


def reference_variants(reference, directory, count):
    """Return up to two (WAV path, label) pairs on the prepared reference's clock."""
    if count <= 0:
        return []
    samples, rate = sf.read(reference, dtype="float32", always_2d=True)
    duration = len(samples) / rate
    if duration < 2:
        return []
    mono = samples.mean(axis=1)
    if not np.isfinite(mono).all() or mono.std() < 1e-5:
        return []

    # Estimate activity in 20 ms frames. Keep the threshold relative to speech
    # so a quiet voice still qualifies and a steady noise floor contributes less.
    block = max(1, round(.02 * rate))
    bounds = np.arange(0, len(mono), block)
    sizes = np.minimum(block, len(mono) - bounds)
    rms = np.sqrt(np.add.reduceat(mono ** 2, bounds, dtype=np.float64) / sizes)
    floor, loud = np.percentile(rms, [10, 90])
    loud = max(loud, .2 * rms.max())
    threshold = np.clip(2.5 * floor, .08 * loud, .3 * loud)
    activity = np.r_[0, np.cumsum(sizes * (rms > threshold))]
    at_limit = np.any(abs(samples) >= .995, axis=1)
    clipped = np.r_[0, np.cumsum(np.add.reduceat(at_limit, bounds))]

    # Try the quietest boundary in each 100 ms interval and the two ends.
    # Cumulative counts make it cheap to compare all possible pairs of cuts.
    edge = np.r_[rms[0], np.maximum(rms[1:], rms[:-1]), rms[-1]] / threshold
    cuts = [i + np.argmin(edge[i:i + 5]) for i in range(1, len(rms), 5)]
    cuts = np.unique([0, *cuts, len(rms)])
    left, right = np.triu_indices(len(cuts), 1)
    a, b = cuts[left], cuts[right]
    frames = np.r_[bounds, len(mono)]
    length = frames[b] - frames[a]
    active = activity[b] - activity[a]
    peaks = (clipped[b] - clipped[a]) / length
    valid = ((length >= rate * np.clip(.32 * duration, 1, 2)) &
             (length <= rate * min(.55 * duration, 10)) &
             (active >= .8 * rate) & (active >= .55 * length) & (peaks < .005))
    if not valid.any():
        return []
    a, b, length, active, peaks = (x[valid] for x in (a, b, length, active, peaks))
    # Favor sustained speech over an isolated loud syllable. Reward quiet cuts
    # and penalize clipping even below the rejection threshold.
    target = min(4, .36 * duration) * rate
    score = (.6 * active / length + .4 * np.minimum(1, active / target)
             - .1 * np.minimum(3, edge[a] + edge[b]) - 200 * peaks)

    output = []
    previous = None
    while len(output) < min(count, 2):
        best = score.argmax()
        if not np.isfinite(score[best]):
            break
        start, end = frames[a[best]], frames[b[best]]
        excerpt = mono[start:end]
        if excerpt.std() < 1e-5 or np.array_equal(excerpt, previous):
            score[best] = -np.inf
            continue
        with NamedTemporaryFile(dir=directory, prefix="reference-", suffix=".wav", delete=False) as file:
            sf.write(file, samples[start:end], rate, format="WAV", subtype="FLOAT")
        output.append((file.name, f"Reference excerpt {start / rate:.2f}–{end / rate:.2f} s"))
        previous = excerpt
        # Measure overlap in speech, so adding silence cannot disguise the same words.
        shared = activity[np.minimum(b, b[best])] - activity[np.maximum(a, a[best])]
        overlap = np.maximum(shared, 0) / np.minimum(active, active[best])
        score -= .5 * overlap
        score[overlap > .55] = -np.inf
    return output
