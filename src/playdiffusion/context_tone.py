"""Match broad tonal differences using the same words on either side of an edit."""

import numpy as np
from scipy.signal import firwin2, oaconvolve


def _speech_profile(samples, frame, window, band_masks):
    frames = np.lib.stride_tricks.sliding_window_view(samples, frame)[::frame // 2]
    rms = frames.std(axis=1)
    if rms.max() < 32:  # PCM16 counts
        return None
    active = frames[rms >= max(rms.max() * 0.18, np.median(rms))]
    power = np.mean(np.abs(np.fft.rfft(active * window)) ** 2, axis=0)
    bands = np.array([power[mask].sum() for mask in band_masks])
    return bands / max(bands.sum(), 1e-12)


def match_context_tone(source, rendered, words, left, right, rate):
    """Apply a bounded, delay-compensated EQ learned only from unedited speech."""
    frame = round(rate * 0.032)
    edges = [80, 250, 500, 1000, 2000, 4000, 7000]
    frequencies = np.fft.rfftfreq(frame, 1 / rate)
    band_masks = [(frequencies >= a) & (frequencies < b) for a, b in zip(edges, edges[1:])]
    window = np.hanning(frame)
    delta = len(rendered) - len(source)
    measurements = []
    for word in words:
        start = round(rate * word["start"])
        end = round(rate * word["end"])
        if end - start < 3 * frame or (start < right and end > left):
            continue
        offset = delta if start >= right else 0
        if start + offset < 0 or end + offset > len(rendered) or end > len(source):
            continue
        reference = _speech_profile(source[start:end].mean(axis=1), frame, window, band_masks)
        synth = _speech_profile(rendered[start + offset:end + offset], frame, window, band_masks)
        if reference is None or synth is None:
            continue
        # Ignore bands with negligible speech energy in either recording.
        valid = np.minimum(reference, synth) > 0.002
        difference = np.full(len(band_masks), np.nan)
        difference[valid] = 10 * np.log10(reference[valid] / synth[valid])
        measurements.append(difference)
    if len(measurements) < 2:
        return rendered

    corrections = []
    for band in np.array(measurements).T:
        observed = band[np.isfinite(band)]
        if len(observed) >= 2:
            median = np.median(observed)
            # Only correct differences that persist across neighboring words.
            if abs(median) > 1 and np.median(np.abs(observed - median)) < 3:
                corrections.append(np.clip(median, -5, 5))
                continue
        corrections.append(0.0)
    if not any(corrections):
        return rendered
    centers = np.sqrt(np.array(edges[:-1]) * np.array(edges[1:]))
    gains = 10 ** (np.array([0, *corrections, 0]) / 20)
    taps = firwin2(2 * round(rate * 0.008) + 1, [0, *centers, rate / 2], gains, fs=rate)
    return oaconvolve(rendered, taps, mode="same")
