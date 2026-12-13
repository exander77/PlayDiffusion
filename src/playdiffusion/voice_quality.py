"""Optional, source-relative delivery checks for aligned voice takes."""

import numpy as np
from scipy import fft, signal


def _pitch(frames, rate):
    """Estimate voiced pitch by normalized autocorrelation over 65–420 Hz."""
    low, high = round(rate / 420), round(rate / 65)
    lags = np.arange(low - 1, high + 2)
    n = fft.next_fast_len(frames.shape[1] + high + 1)
    corr = fft.irfft(abs(fft.rfft(frames, n)) ** 2, n)[:, lags]
    energy = np.cumsum(frames ** 2, axis=1)
    left = energy[:, -1 - lags]
    right = energy[:, -1:] - energy[:, lags - 1]
    corr /= np.sqrt(np.maximum(left * right, 1e-18))
    # Prefer the earliest strong peak. Integer multiples of a pitch period
    # can have almost identical correlation, especially on steady vowels.
    peaks = (corr[:, 1:-1] >= corr[:, :-2]) & (corr[:, 1:-1] > corr[:, 2:])
    strong = peaks & (corr[:, 1:-1] >= np.maximum(.60, .90 * corr.max(axis=1, keepdims=True)))
    return np.where(strong.any(axis=1), rate / (low + strong.argmax(axis=1)), 0.)


def _features(samples, rate):
    """Use aligned 60 ms windows every 20 ms, bounded to 16 kHz for analysis."""
    channels = samples.reshape(len(samples), -1)
    mono = channels[:, np.argmax(np.mean(channels ** 2, axis=0))].astype(np.float64)
    if rate > 16000:
        mono = signal.resample_poly(mono, 16000, rate)
        rate = 16000
    width = round(.06 * rate)
    step = round(.02 * rate)
    windows = np.lib.stride_tricks.sliding_window_view(mono, width)[::step]
    frames = windows - windows.mean(axis=1, keepdims=True)
    db = 10 * np.log10(np.maximum(np.mean(frames ** 2, axis=1), 1e-7))
    active = db > max(-60, db.max() - 35)
    pitch = _pitch(frames, rate)
    pitch[~active] = 0
    power = abs(fft.rfft(frames * np.hanning(width))) ** 2
    power /= np.maximum(power.sum(axis=1, keepdims=True), 1e-12)
    freq = fft.rfftfreq(width, 1 / rate)
    treble = power[:, freq >= 3500].sum(axis=1)
    whistle = power[:, freq >= 2300].max(axis=1)
    return active, pitch, np.maximum(db - db.max(), -35), treble, whistle


def _delivery(before, after):
    """Return no estimate when there is too little evidence for a metric."""
    result = dict(pitch_error_semitones=None, voicing_error_fraction=None,
                  rhythm_similarity=None, spectral_outlier_fraction=None)
    if before is None:
        return result
    active, pitch, envelope, treble, tone = before
    other, pitch2, envelope2, treble2, tone2 = after
    speech = active | other
    if speech.sum() < 4:
        return result
    result["voicing_error_fraction"] = float(np.mean(((pitch > 0) != (pitch2 > 0))[speech]))
    both = (pitch > 0) & (pitch2 > 0)
    if both.sum() >= 5:
        shift = 12 * np.log2(pitch2[both] / pitch[both])
        # A different speaker's register can shift the whole pitch curve.
        # Cap isolated octave-tracking errors at six semitones.
        result["pitch_error_semitones"] = float(np.minimum(abs(shift - np.median(shift)), 6).mean())
    if min(envelope.std(), envelope2.std()) >= 2:
        result["rhythm_similarity"] = float(np.corrcoef(envelope, envelope2)[0, 1])
    # Broad excess brightness or a newly prominent narrow tone. Relative
    # thresholds keep an original sibilant from counting as an artifact.
    harsh = (treble2 > .06) & (treble2 > 8 * treble)
    whistle = (tone2 > .12) & (tone2 > tone + .08)
    result["spectral_outlier_fraction"] = float(np.mean((harsh | whistle)[speech]))
    return result


def balanced_choice(source, mixes, rate, reports, words):
    """Add scalar delivery checks to each report and choose a take.

    These bounded penalties are heuristics for comparing the same utterance.
    The result has no absolute interpretation as a quality or confidence score.
    """
    check = rate >= 8000 and len(source) >= .12 * rate
    before = _features(source, rate) if check else None
    accuracy = [None] * len(mixes) if words is None else list(words)
    accuracy = [float(x) if x is not None and np.isfinite(x) and 0 <= x <= 1 else None for x in accuracy]
    known = [x for x in accuracy if x is not None]
    # Reward only corroborated word differences. A missing transcript
    # contributes neither a perfect match nor a complete miss.
    best = max(known, default=0.)
    fallback = float(np.median(known)) if known else 0.
    windows = len(source) // max(1, round(.02 * rate))
    ranks = []
    for mix, report, match in zip(mixes, reports, accuracy, strict=True):
        report.update(_delivery(before, _features(mix, rate) if check else None), word_accuracy=match)
        identity = report["target_similarity"]
        pitch = report["pitch_error_semitones"] or 0.
        voicing = report["voicing_error_fraction"] or 0.
        rhythm = report["rhythm_similarity"]
        spectral = report["spectral_outlier_fraction"] or 0.
        # Allow small differences in delivery and level. Bound the effect
        # of each noisy signal so no single acoustic proxy decides the take.
        loss = .75 * (best - (match if match is not None else fallback))
        loss += .22 * min(1., report["level_outlier_windows"] / max(2., windows * .05))
        loss += .08 * min(1., max(0., report["mean_level_error_db"] - 1.5) / 3)
        loss += .22 * min(1., max(0., pitch - 1) / 3)
        loss += .20 * min(1., max(0., voicing - .08) / .4)
        loss += .20 * min(1., spectral / .25)
        if rhythm is not None:
            loss += .16 * min(1., max(0., .90 - rhythm) / .5)
        report["balanced_score"] = float((identity or 0.) - loss)
        ranks.append((identity is not None, report["balanced_score"]))
    return max(range(len(ranks)), key=ranks.__getitem__), len(known) >= 2
