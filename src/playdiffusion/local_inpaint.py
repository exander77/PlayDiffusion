"""Render timestamped edits with nearby speech as context and splice them into the source."""

from math import gcd, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import jiwer
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import correlate, resample_poly
import soundfile as sf
from unidecode import unidecode

from playdiffusion.audio_diagnostics import new_capture_directory, save_edit_capture
from playdiffusion.audio_format import encode_patch, normalized_samples, sample_dtype, wav_subtype
from playdiffusion.context_tone import match_context_tone
from playdiffusion.edit_spans import EditSpan, selected_word_ranges, word_edits
from playdiffusion.edit_windows import plan_windows
from playdiffusion.utils.get_resource import get_resource


class SpliceBounds(NamedTuple):
    """Half-open sample intervals relative to the source and raw rendered excerpts."""
    source: tuple[int, int]
    render: tuple[int, int]
    generated_source: tuple[int, int]
    generated_render: tuple[int, int]


def _word_key(word):
    return "".join(c for c in unidecode(word).lower() if c.isalnum() or c in "'-")


def _aligned_times(words, entries, duration):
    if len(words) != len(entries):
        return None
    times = []
    previous_end = 0.0
    for word, entry in zip(words, entries):
        key = _word_key(word)
        if not key or not isinstance(entry.get("word"), str) or key != _word_key(entry["word"]):
            return None
        start, end = entry.get("start"), entry.get("end")
        if any(isinstance(t, bool) or not isinstance(t, (int, float)) for t in (start, end)):
            return None
        if not (isfinite(start) and isfinite(end) and previous_end <= start < end <= duration + 0.02):
            return None
        end = min(duration, end)
        if start >= end:
            return None
        times.append({"word": key, "start": start, "end": end})
        previous_end = end
    return times


def _frame_levels(audio, frame):
    """AC RMS per channel in complete short frames, in PCM counts."""
    count = len(audio) // frame
    frames = audio[:count * frame].reshape(count, frame, audio.shape[1])
    return frames.std(axis=1, dtype=np.float64)


def _speech_level(levels):
    if not len(levels):
        return np.zeros(levels.shape[1])
    # Use the louder half of the frames so pauses do not affect the match.
    peak = levels.max(axis=1)
    return np.median(levels[peak >= np.median(peak)], axis=0)


def _active_power(levels, noise_power):
    """Mean active-frame power across channels, independent of word duration."""
    power = np.mean(levels ** 2, axis=1)
    # Keep speech within 12 dB of its upper range and 6 dB above measured room noise.
    gate = max(np.percentile(power, 90) * 10 ** (-12 / 10), 4 * noise_power)
    active = power[power >= gate]
    if len(active) < 4:
        return None
    # A click or a single plosive is a poor reference for the level of a word.
    cap = np.percentile(active, 85, method="lower")
    return np.minimum(active, cap).mean()


def _replacement_gains(original, generated, gains, frame, room_reference):
    """Estimate level, stress and channel balance from the target's active speech."""
    source_frames = _frame_levels(original, frame)
    render_frames = _frame_levels(generated[:, None], frame) * gains
    reference = _speech_level(source_frames)
    rendered = _speech_level(render_frames)
    if min(reference.max(), rendered.max()) < 32:
        return 1.0, 1.0, gains, "insufficient_level"
    channel_noise = np.zeros_like(reference)
    source_noise = render_noise = 0.0
    if room_reference is not None:
        room, rendered_gap = room_reference
        channel_noise = room.var(axis=0)
        source_noise = np.mean(channel_noise)
        render_noise = rendered_gap.var() * np.mean(gains ** 2)
        if np.mean(reference ** 2) <= 4 * source_noise or np.mean(rendered ** 2) <= 4 * render_noise:
            return 1.0, 1.0, gains, "noise_dominated"

    ratio = np.linalg.norm(reference) / np.linalg.norm(rendered)
    baseline = np.clip(ratio, 0.25, 2.0)
    source_power = _active_power(source_frames, source_noise)
    render_power = _active_power(render_frames, render_noise)
    if not source_power or not render_power:
        return baseline, 1.0, gains, "too_few_active_frames"
    # A dialogue turn can switch sides completely. Preserve the context's
    # overall gain while redistributing speech using the original word alone.
    # Quiet channels dominated by room tone are filled separately below.
    word_gains = gains
    if len(gains) > 1:
        speech = np.sqrt(np.where(reference ** 2 > 4 * channel_noise, reference ** 2 - channel_noise, 0))
        word_gains = speech * (np.linalg.norm(gains) / np.linalg.norm(speech))
    # Once typical frames match, compensate partially for differences in stress.
    # Apply one gain to the word so its own syllables retain their dynamics.
    residual_db = 10 * np.log10(source_power / render_power) - 20 * np.log10(ratio)
    adjustment_db = np.clip(0.75 * residual_db, -3.0, 3.0)
    target = np.clip(ratio * 10 ** (adjustment_db / 20), 0.25, 2.0)
    return baseline, target / baseline, word_gains, "matched"


def _seam_offset(reference, rendered, position, radius):
    """Find a matching fade interval near its predicted position in the render."""
    ref = reference.mean(axis=1)
    if len(ref) < 16 or ref.std() < 12:
        return 0
    ref -= ref.mean()
    start = max(0, position - radius)
    stop = min(len(rendered), position + len(ref) + radius)
    if position < start or position + len(ref) > stop:
        return 0
    search = rendered[start:stop]
    dots = correlate(search, ref, mode="valid", method="fft")
    # Normalize each candidate against its own mean and energy.
    sums = np.r_[0., np.cumsum(search)]
    powers = np.r_[0., np.cumsum(search * search)]
    n = len(ref)
    energy = powers[n:] - powers[:-n] - (sums[n:] - sums[:-n]) ** 2 / n
    scores = dots / np.sqrt(np.maximum(energy, 1) * np.dot(ref, ref))
    best = scores.max()
    expected = position - start
    if best < 0.65 or best - scores[expected] < 0.12:
        return 0
    # A voiced vowel can match at several pitches. Prefer the nearest good lag.
    candidates = np.flatnonzero(scores >= best - 0.01)
    return int(candidates[np.argmin(np.abs(candidates - expected))] - expected)


def _add_room_tone(patch, room, mix):
    """Extend stationary room tone without periodically replaying a short pause."""
    if not np.any(mix):
        return
    length = len(room) - len(room) % 2
    hop = length // 2
    spectrum = np.fft.rfft(room[:length] * mix, axis=0)
    rng = np.random.default_rng(0)
    window = np.sin(np.pi * (np.arange(length) + 0.5) / length)[:, None]
    for offset in range(-hop, len(patch), hop):
        # Share phases across channels to retain the measured stereo field.
        phase = np.exp(2j * np.pi * rng.random(len(spectrum)))
        grain = np.fft.irfft(spectrum * phase[:, None], n=length, axis=0) * window
        begin, end = max(0, offset), min(len(patch), offset + length)
        patch[begin:end] += grain[begin - offset:end - offset]


def _room_reference(source, rendered, gaps, left, right, frame, rate, voice):
    """Find a nearby stationary pause in both recordings, clear of speech and the edit."""
    guard = round(0.05 * rate)
    shift = len(rendered) - len(source)
    for start, end in sorted(gaps, key=lambda gap: min(abs(gap[1] - left), abs(gap[0] - right))):
        start += guard
        end -= guard
        if end - start < 5 * frame or (start < right and end > left):
            continue
        end = min(end, start + rate)
        room = source[start:end].astype(np.float64)
        room -= room.mean(axis=0)
        levels = _frame_levels(room, frame).max(axis=1)
        if np.max(levels) > min(voice * 0.25, 2.5 * np.median(levels)):
            continue
        delta = shift if start >= right else 0
        rendered_gap = rendered[start + delta:end + delta]
        if len(rendered_gap) < frame:
            continue
        residual = _frame_levels(rendered_gap[:, None], frame)[:, 0]
        if np.max(residual) <= max(1, np.median(residual) * 2.5):
            return room, rendered_gap
    return None


def _match_recording(source, rendered, words, left, right, rate, render_left, render_right, replacement,
                     mix_info=None, *, replacement_only=False):
    """Match the patch to corresponding words and pauses in the surrounding recording."""
    frame = max(1, round(0.02 * rate))
    # Times after the edit move by the actual difference in waveform lengths.
    shift = len(rendered) - len(source)
    rendered = match_context_tone(source, rendered, words, left, right, rate)
    pairs = []
    voice_levels = []
    gaps = []
    prev = 0
    for word in words:
        start = round(word["start"] * rate)
        end = min(len(source), round(word["end"] * rate))
        gaps.append((prev, start))
        prev = end
        reference = _speech_level(_frame_levels(source[start:end], frame))
        if reference.max() < 16:
            continue
        voice_levels.append(reference)
        if end <= left or start >= right:
            delta = shift if start >= right else 0
            level = _speech_level(_frame_levels(rendered[start + delta:end + delta, None], frame))[0]
            if level >= 16:
                pairs.append((reference, level))
    gaps.append((prev, len(source)))

    # Short utterances can have no unchanged word on either side. Match their
    # active speech levels as a fallback; a silent reference gives no gain cue.
    if not pairs and voice_levels:
        level = _speech_level(_frame_levels(rendered[render_left:render_right, None], frame))[0]
        if level >= 16:
            pairs.append((np.median(voice_levels, axis=0), level))
    voice = np.median(voice_levels, axis=0).max() if voice_levels else 0
    room_reference = _room_reference(source, rendered, gaps, left, right, frame, rate, voice) if voice else None
    if replacement_only and room_reference is not None:
        # A worker supplies dry speech. Its surrounding pauses are copies of
        # the source, so they cannot measure noise in the generated voice.
        room_reference = room_reference[0], np.zeros_like(room_reference[1])
    ratios = []
    # A quiet channel can contain only the room tone we will restore below.
    # Don't count that energy a second time as part of the speaker's voice.
    noise = room_reference[0].var(axis=0) if room_reference is not None and source.shape[1] > 1 else None
    for reference, level in pairs:
        if noise is not None:
            reference = np.sqrt(np.where(reference ** 2 > 4 * noise, reference ** 2 - noise, 0))
            if not np.any(reference):
                continue
        ratios.append(reference / level)
    gains = np.clip(np.median(ratios, axis=0), 0, 4) if ratios else np.ones(source.shape[1])
    # The generated word may differ in both level and channel balance from
    # its neighbors. Keep their calibration outside the replacement.
    mono = rendered[render_left:render_right]
    word_gains = gains
    channel_gains = gains
    baseline = adjustment = 1.0
    status = "no_single_replacement"
    if replacement is not None:
        word_start, word_end = replacement
        edited_end = max(word_start, word_end + shift)
        baseline, adjustment, word_gains, status = _replacement_gains(
            source[word_start:word_end], rendered[word_start:edited_end], gains, frame, room_reference)
        pos = render_left + np.arange(len(mono))
        distance = np.maximum(0, np.maximum(word_start - pos, pos - edited_end))
        weight = np.maximum(0, 1 - distance / (rate * 0.12))
        log_gain = weight * np.log(baseline)
        if adjustment != 1.0:
            # Ease the additional correction over 10 ms inside each word edge.
            interior = np.clip(np.minimum(pos - word_start, edited_end - 1 - pos) / (rate * 0.01), 0, 1)
            log_gain += 0.5 * (1 - np.cos(np.pi * interior)) * np.log(adjustment)
        mono = mono * np.exp(log_gain)
        if not np.array_equal(word_gains, gains):
            # Move between channel balances over 10 ms at either side of the
            # word. Interpolate power so a hard left-to-right change has no dip.
            blend = np.cos(np.minimum(1, distance / (rate * 0.01)) * (np.pi / 2))[:, None] ** 2
            channel_gains = np.sqrt((1 - blend) * gains ** 2 + blend * word_gains ** 2)
    patch = mono[:, None] * channel_gains
    if mix_info is not None:
        mix_info.update(word_match=status, context_gain_per_channel=gains.tolist(),
                        word_gain_per_channel=(word_gains * baseline * adjustment).tolist(),
                        baseline_gain=float(baseline), stress_gain=float(adjustment))
    if not len(patch) or room_reference is None:
        return patch

    room, rendered_gap = room_reference
    room_level = room.std(axis=0)
    # Add only the room power missing from the gain-matched render.
    existing = rendered_gap.std() * gains
    noise_power = np.sum(existing ** 2)
    desired_power = np.sum(room_level ** 2)
    if (len(mono) >= frame and existing.max() < voice * 0.3
            and noise_power > max(16 ** 2, 2 * desired_power)):
        # A slow broadband gain reduces excess hiss in pauses while avoiding
        # isolated, rapidly changing frequency bins in the rendered voice.
        power = uniform_filter1d(mono * mono, size=3 * frame, mode="nearest")
        excess = rendered_gap.var() * (1 - desired_power / noise_power)
        gain = np.sqrt(np.maximum(0.16, 1 - excess / np.maximum(power, 1)))
        patch *= uniform_filter1d(gain, size=frame, mode="nearest")[:, None]
        return patch
    mix = np.sqrt(np.maximum(0, 1 - (existing / np.maximum(room_level, 1)) ** 2))
    _add_room_tone(patch, room, mix)
    return patch


def _speech_in_join(words, start, end, rate):
    """Does a timed word cover at least half the candidate overlap?"""
    return any(min(w["end"] * rate, end) - max(w["start"] * rate, start) >= (end - start) / 2
               for w in words)


def _blend_join(recorded, generated, rate, protect_speech):
    """Blend from the outside of a splice toward its core. Return the trim and the mixed overlap."""
    trim = 0
    correlation = 1.0
    if protect_speech and len(recorded) >= round(rate * 0.01):
        length = min(len(recorded), round(rate * 0.02))
        # Use the actual, aligned and level-matched audio next to the word.
        a = recorded[-length:].mean(axis=1)
        b = generated[-length:].mean(axis=1)
        a -= a.mean()
        b -= b.mean()
        energy_a, energy_b = np.dot(a, a), np.dot(b, b)
        if min(energy_a, energy_b) >= length * 128 ** 2:  # about -48 dBFS in PCM16
            similarity = np.dot(a, b) / np.sqrt(energy_a * energy_b)
            if similarity < 0.35:
                # The two voices would beat or dip through a long overlap.
                trim = len(recorded) - length
                correlation = max(0.0, similarity)
    ramp = (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, len(recorded) - trim)))[:, None]
    mixed = recorded[trim:] * (1 - ramp) + generated[trim:] * ramp
    if correlation < 1:
        # Restore the expected power lost by blending uncorrelated samples.
        # Limit the maximum boost to sqrt(2) even for opposite polarities.
        compensated = mixed / np.sqrt(1 - 2 * (1 - correlation) * ramp * (1 - ramp))
        if compensated.min() >= -32768 and compensated.max() <= 32767:
            mixed = compensated
    return trim, mixed


def _span_replacement(bounds, index, replacements, tolerance):
    """Find a single original target even if other model intervals merged."""
    if len(replacements) == len(bounds):
        return replacements[index]
    left, right = bounds[index][:2]
    matches = [r for r in replacements if r is not None and r[0] < right and r[1] > left]
    if len(matches) != 1:
        return None
    a, b = matches[0]
    # A split word cannot calibrate either part. If insertions or deletions
    # also merged, only an exact word mask is unambiguous.
    if a < left - tolerance or b > right + tolerance:
        return None
    if None in replacements and (a > left + tolerance or b < right - tolerance):
        return None
    return matches[0]


def _mix_spans(source, rendered, words, spans, rate, token_rate, replacements, preceding_pcm, following_pcm,
               *, preserve_neighbor_words=False, fixed_timing=False, mix_details=None, worker_details=None):
    """Splice each regenerated token interval with up to 60 ms of unchanged audio at either seam."""
    bounds = [
        (min(len(source), round(s.input_start * rate)), min(len(source), round(s.input_end * rate)),
         min(len(rendered), round(s.output_start * rate)), min(len(rendered), round(s.output_end * rate)))
        for s in spans
    ]
    for i, (left, right, out_left, out_right) in enumerate(bounds):
        # A context word before this edit shifts by out_left-left. A word
        # after it shifts by out_right-right. Exclude other generated spans
        # and any partial token left over at the end of the source WAV.
        prev_src, prev_out = (bounds[i - 1][1], bounds[i - 1][3]) if i else (0, 0)
        next_src, next_out = len(source), len(rendered)
        if i + 1 < len(bounds):
            next_src, next_out = bounds[i + 1][0], bounds[i + 1][2]
        before = min(left - prev_src, out_left - prev_out)
        after = min(next_src - right, next_out - out_right)
        start, end = left - before, right + after
        raw_start = out_left - before
        raw = rendered[raw_start:out_right + after]
        context = source[start:end]
        context_words = []
        for word in words:
            a = max(start, round(word["start"] * rate))
            b = min(end, round(word["end"] * rate))
            # The inpainter floors ASR times to token boundaries. A static
            # word can therefore lose part of its last frame to the edit.
            if a < left < b and b - left <= rate / token_rate:
                b = left
            if b > a:
                context_words.append({**word, "start": (a - start) / rate, "end": (b - start) / rate})

        # Two edits sharing a render can have very little speech between
        # them. Divide that gap between the fades without overlapping them.
        fade_left = min(round(rate * 0.06), before // 2 if i else before)
        fade_right = min(round(rate * 0.06), after // 2 if i + 1 < len(bounds) else after)
        if worker_details is not None:
            fade_left = fade_right = 0
        splice_left, splice_right = left - fade_left, right + fade_right
        render_left, render_right = out_left - fade_left, out_right + fade_right
        # XLS-R can omit up to one 25 ms analysis window from the source
        # tail. When generation ends at the final token, that tail belongs
        # to a final replacement/deletion, or precedes a pure end insertion.
        if (not fixed_timing and i == len(bounds) - 1 and len(rendered) - out_right <= 1
                and len(source) - right <= round(1.25 * rate / token_rate) + 1):
            fade_right = 0
            render_right = out_right
            splice_right = len(source)
            if left == right:
                splice_left = splice_right
                render_left = out_left
                fade_left = 0
        if fade_left and not fixed_timing:
            render_left += _seam_offset(source[splice_left:left], rendered, render_left,
                                        min(round(rate * 0.04), fade_left // 2))
        if fade_right and not fixed_timing:
            render_right += _seam_offset(source[right:splice_right], rendered, out_right,
                                         min(round(rate * 0.04), fade_right // 2))
        render_left = max(raw_start, render_left)
        render_right = min(raw_start + len(raw), render_right)
        target = None
        isolated = False
        tolerance = rate / token_rate
        replacement = _span_replacement(bounds, i, replacements, tolerance)
        if replacement is not None:
            word_start, word_end = replacement
            a, b = max(left, word_start), min(right, word_end)
            if a < b:
                target = (a - start, b - start)
                isolated = (preserve_neighbor_words and abs(left - word_start) <= tolerance
                            and abs(right - word_end) <= tolerance)
        mix = {} if mix_details is not None else None
        patch = _match_recording(context, raw, context_words, before, right - start, rate,
                                 render_left - raw_start, render_right - raw_start, target, mix,
                                 replacement_only=worker_details is not None)
        peak = np.max(np.abs(patch), initial=0)
        if peak > 32767:
            patch *= 32767 / peak
        fade_left = min(fade_left, out_left - render_left)
        fade_right = min(fade_right, render_right - out_right)
        short_fade = round(rate * 0.02)
        if fade_left:
            boundary = splice_left + fade_left
            protect = isolated and _speech_in_join(words, max(splice_left, boundary - short_fade), boundary, rate)
            trim, mixed = _blend_join(source[splice_left:boundary], patch[:fade_left], rate, protect)
            splice_left += trim
            render_left += trim
            fade_left -= trim
            patch = patch[trim:]
            patch[:len(mixed)] = mixed
        if fade_right > 1:
            boundary = splice_right - fade_right
            protect = isolated and _speech_in_join(words, boundary, min(splice_right, boundary + short_fade), rate)
            trim, mixed = _blend_join(source[boundary:splice_right][::-1], patch[-fade_right:][::-1], rate, protect)
            splice_right -= trim
            render_right -= trim
            fade_right -= trim
            patch = patch[:len(patch) - trim]
            patch[-len(mixed):] = mixed[::-1]

        # At a crop edge there may be no unchanged render to crossfade.
        # Ease from/to the actual adjacent PCM sample over 5 ms, including
        # insertions with no source samples available inside the splice.
        edge = min(round(rate * 0.005), len(patch) // 2)
        if worker_details is not None:
            # Only the slot itself was synthesized. Fade inside it against
            # the real multichannel recording, leaving both neighbors intact.
            edge = min(round(rate * .008), len(patch) // 2)
            ramp = (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, edge)))[:, None]
            patch[:edge] = source[left:left + edge] * (1 - ramp) + patch[:edge] * ramp
            patch[-edge:] = patch[-edge:] * (1 - ramp) + source[right - edge:right] * ramp
            fade_left = fade_right = edge
            if mix is not None:
                mix.update(worker_details[i])
        elif edge:
            ramp = (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, edge)))[:, None]
            if not fade_left and i == 0:
                adjacent = source[splice_left - 1] if splice_left else preceding_pcm
                if adjacent is not None:
                    patch[:edge] = adjacent * (1 - ramp) + patch[:edge] * ramp
            if not fade_right and i == len(bounds) - 1:
                adjacent = source[splice_right] if splice_right < len(source) else following_pcm
                if adjacent is not None:
                    patch[-edge:] = patch[-edge:] * (1 - ramp) + adjacent * ramp
        if mix_details is not None:
            mix.update(peak_limit_gain=float(32767 / peak) if peak > 32767 else 1.0,
                       crossfade_in_frames=fade_left, crossfade_out_frames=fade_right)
            mix_details.append(mix)
        yield (SpliceBounds((splice_left, splice_right), (render_left, render_right),
                            (left, right), (out_left, out_right)), patch / 32768)


def _f5_masks(words, targets, frame_rate, widen, reserved=None):
    masks = []
    lexical_targets = []
    for start, end in targets:
        target = (start, end)
        if widen:
            previous = next((w for w in reversed(words) if w["end"] <= start), None)
            following = next((w for w in words if w["start"] >= end), None)
            if previous and previous is not reserved and start - previous["end"] <= 0.5:
                start = previous["start"]
            if following and following is not reserved and following["start"] - end <= 0.5:
                end = following["end"]
        # Two buffered masks can now include the same word or round outward
        # to a shared mel frame. Regenerate the union with its full transcript.
        if masks and int(start * frame_rate) <= np.ceil(masks[-1].input_end * frame_rate):
            start = masks[-1].input_start
            end = max(end, masks[-1].input_end)
            masks[-1] = EditSpan(start, end, start, end)
            lexical_targets[-1] = None
        else:
            masks.append(EditSpan(start, end, start, end))
            lexical_targets.append(target)
    return masks, lexical_targets


def _render_f5_excerpt(excerpt, targets, mono, source_rate, device, **render_options):
    from playdiffusion.f5_inpainter import F5_FRAME_RATE, render_f5

    words = excerpt.input_word_times
    widen = not excerpt.preserve_neighbor_words
    masks, lexical_targets = _f5_masks(words, targets, F5_FRAME_RATE, widen)
    # F5 needs recorded speech to condition the replacement. On a short
    # utterance a wider mask can remove every spoken word, leaving only pauses.
    # Prefer the longest audible context word if we have to reserve a neighbor.
    reference = []
    for word in words:
        a = word["start"] + 1 / F5_FRAME_RATE
        b = word["end"] - 1 / F5_FRAME_RATE
        if a >= b or any(x < b and y > a for x, y in targets):
            continue
        speech = mono[round(a * source_rate):round(b * source_rate)]
        if len(speech) and speech.std() >= 16 / 32768:
            reference.append(word)
            if all(span.input_start >= b or span.input_end <= a for span in masks):
                break
    else:
        if not reference:
            raise ValueError("F5 needs at least one audible, unselected reference word near the edit. "
                             "Select fewer words or include more of the recording and its transcript.")
        reserved = max(reference, key=lambda w: round((w["end"] - w["start"]) * source_rate))
        masks, lexical_targets = _f5_masks(words, targets, F5_FRAME_RATE, widen, reserved)
    rate, pcm, spans = render_f5(excerpt.audio, excerpt.output_text, masks, steps=excerpt.num_steps,
                                 device=device, **render_options)
    pcm = np.asarray(pcm)
    duration = len(mono) / source_rate
    if (rate <= 0 or pcm.dtype not in (np.int16, np.float32, np.float64) or pcm.ndim != 1
            or not np.isfinite(pcm).all()
            or abs(len(pcm) - round(duration * rate)) > 1 or len(spans) != len(masks)):
        raise ValueError("F5 returned inconsistent audio length, format or mask count for the excerpt.")
    previous_end = 0.0
    for actual, mask in zip(spans, masks):
        if not (previous_end <= actual.input_start < actual.input_end <= duration + 1 / rate
                and -1 / rate <= mask.input_start - actual.input_start <= 1 / F5_FRAME_RATE + 1 / rate
                and -1 / rate <= actual.input_end - mask.input_end <= 1 / F5_FRAME_RATE + 1 / rate
                and actual.input_start == actual.output_start and actual.input_end == actual.output_end):
            raise ValueError("F5 returned inconsistent word boundaries for a fixed-duration replacement.")
        previous_end = actual.input_end
    return rate, pcm, spans, lexical_targets, F5_FRAME_RATE


def inpaint_f5_with_spans(request, *, device=None):
    """Run F5 without initializing PlayDiffusion model weights."""
    if request.inpaint_backend != "f5-tts":
        raise ValueError("Select F5-TTS to use this editor.")
    spans = []
    return inpaint_local(None, request, edit_spans=spans, device=device), spans


def inpaint_local(engine, request, edit_spans=None, *, device=None):
    is_f5 = request.inpaint_backend == "f5-tts"
    external = request.inpaint_backend not in ("playdiffusion", "f5-tts")
    local_only = external or is_f5
    fixed_timing = local_only or request.keep_video_sync
    side = request.reference_context
    if local_only and not request.local_edit:
        raise ValueError("This model uses local edits. Enable 'Edit only near changed words'.")
    path = get_resource(request.audio)
    info = sf.info(path)
    rate = info.samplerate
    if rate < 16000:
        raise ValueError("Inpainting requires an input sample rate of at least 16000 Hz.")
    source_text = request.input_text if local_only else unidecode(request.input_text)
    target_text = request.output_text if local_only else unidecode(request.output_text)
    if local_only and not source_text.strip():
        raise ValueError("This model needs the source transcript and word times. Run ASR for this recording first.")
    has_selection = request.has_word_selection
    if has_selection:
        source_text, target_text = " ".join(source_text.split()), " ".join(target_text.split())
        if not source_text:
            raise ValueError("Select an ASR word from a nonempty transcript.")
    alignment = jiwer.process_words(source_text, target_text)
    ref, hyp = alignment.references[0], alignment.hypotheses[0]
    times = _aligned_times(ref, request.input_word_times, info.duration) if has_selection or ref != hyp else None
    selected = selected_word_ranges(request, times or [])
    edits = word_edits(request, alignment, times or [], fixed_duration=local_only)
    if edits:
        if times:
            context = 6 if local_only else engine.static_word_buffer + engine.dynamic_word_buffer
            windows = plan_windows(edits, times, context, side)
        else:
            windows = None
        if not windows:
            if selected or fixed_timing or side != "both" or not request.allow_full_fallback:
                raise ValueError("This edit needs ordered ASR words and timestamps matching the input "
                                 "transcript. Run transcription for this recording again.")
            print("Using full-recording inpainting because local edits lack reliable word boundaries.")
            if request.audio_diagnostics:
                print("Skipping audio diagnostics because the edit boundaries are unknown.", flush=True)
            if edit_spans is not None:
                return engine._inpaint_full(request, edit_spans=edit_spans)
            return engine._inpaint_full(request)

    subtype = wav_subtype(info.subtype)
    original, _ = sf.read(path, dtype=sample_dtype(subtype), always_2d=True)
    if not edits:
        return rate, original[:, 0] if original.shape[1] == 1 else original

    diagnostics = new_capture_directory() if request.audio_diagnostics else None
    output = []
    cursor = 0
    sample_shift = 0
    native_alignment = None
    if request.inpaint_backend == "firered-instruct":
        from .inpaint_native import NativeAlignment
        native_alignment = NativeAlignment()
    with TemporaryDirectory(prefix="playdiffusion-edit-") as directory:
        excerpt_path = Path(directory) / "context.wav"
        for edit_index, window in enumerate(windows, start=1):
            left, right = window.ref_start, window.ref_end
            start, end = window.samples(times, rate, len(original), side)
            # A preceding insertion can use the entire pause up to its anchor.
            # Keep its samples out of the following crop and crossfade.
            start = max(start, cursor)
            crop = normalized_samples(original[start:end])
            mono = crop.mean(axis=1).astype(np.float32)
            if side != "both":
                reference = (times[left:window.edits[0].ref_start_idx] if side == "before"
                             else times[window.edits[-1].ref_end_idx:right])
                for word in reference:
                    section = mono[round(word["start"] * rate) - start:round(word["end"] * rate) - start]
                    if len(section) and section.std() >= 16 / 32768:
                        break
                else:
                    anchor = window.edits[0].ref_start_idx
                    position = times[anchor]["start"] if anchor < len(times) else times[-1]["end"]
                    raise ValueError(f"No audible reference word {side} the edit at {position:.2f}s. "
                                     "Choose Both sides or the opposite side.")
            sf.write(excerpt_path, mono, rate, subtype="FLOAT")
            excerpt_times = [
                {**entry, "start": max(0.0, entry["start"] - start / rate), "end": entry["end"] - start / rate}
                for entry in times[left:right]
            ]
            # Windows split only between edits. Keep recording indices for
            # diagnostics, and give both models indices in the cropped text.
            selected_here = [(a, b) for a, b in selected if left <= a and b <= right]
            timed_targets = [(times[edit.ref_start_idx]["start"], times[edit.ref_end_idx - 1]["end"])
                             if edit.type == "substitute" else None for edit in window.edits]
            excerpt = request.model_copy(update={
                "audio": str(excerpt_path),
                "input_text": " ".join(ref[left:right]),
                "output_text": " ".join(hyp[window.hyp_start:window.hyp_end]),
                "input_word_times": excerpt_times,
                "regenerate_word_range": None,
                "regenerate_word_ranges": [(a - left, b - left) for a, b in selected_here],
            })
            print(f"Rendering local edit with {((end - start) / rate):.2f}s of audio context", flush=True)
            options = {}
            if original.dtype != np.int16:
                options["float_output"] = True
            worker_details = None
            if external or (not is_f5 and (selected or request.keep_video_sync or side != "both" or window.split)):
                # Preserve the global alignment. Aligning each crop afresh
                # can choose a different occurrence when words repeat.
                options["planned_edits"] = [
                    type(edit)(edit.type, edit.ref_start_idx - left, edit.ref_end_idx - left,
                               edit.hyp_start_idx - window.hyp_start, edit.hyp_end_idx - window.hyp_start)
                    for edit in window.edits
                ]
            if external:
                from .inpaint_services import render_service_excerpt

                generated, token_spans, replacements, worker_details = render_service_excerpt(
                    excerpt, options["planned_edits"], mono, rate, native_alignment)
                generated_rate = token_rate = rate
            elif is_f5:
                # Word timestamps may fall between samples at an excerpt edge.
                targets = [(max(0.0, a - start / rate), min(len(crop) / rate, b - start / rate))
                           for a, b in timed_targets]
                generated_rate, generated, token_spans, targets, token_rate = _render_f5_excerpt(
                    excerpt, targets, mono, rate, device, **options,
                )
                replacements = [tuple(round(t * rate) for t in target) if target else None for target in targets]
            else:
                token_spans = []
                generated_rate, generated = engine._inpaint_full(
                    excerpt, edit_spans=token_spans, preserve_neighbor_words=request.preserve_neighbor_words,
                    **options,
                )
                token_rate = engine.frame_rate
                replacements = [tuple(round(t * rate) - start for t in target) if target else None
                                for target in timed_targets]
            # The mixer's level thresholds are in PCM16 units. Keep fractional
            # values throughout the mix and copy all other samples verbatim.
            samples = normalized_samples(np.asarray(generated).reshape(-1)) * 32768
            if generated_rate != rate:
                divisor = gcd(rate, generated_rate)
                samples = resample_poly(samples, rate // divisor, generated_rate // divisor)

            if fixed_timing:
                # Remove the codec's partial final frame and account for sample
                # clock rounding. The edit itself must already fit its slot.
                if not token_spans or any(s.input_start != s.output_start or s.input_end != s.output_end
                                          for s in token_spans):
                    raise ValueError("The model returned different edit timings. Try a shorter replacement.")
                length = end - start
                if len(samples) < length:
                    if not len(samples) or length - len(samples) > round(rate / token_rate) + 1:
                        raise ValueError("The model returned too little audio for the original time interval.")
                    samples = np.pad(samples, (0, length - len(samples)), mode="edge")
                samples = samples[:length]
            capture_shift = sample_shift
            first_patch = len(output) + 1
            details = []
            mix_details = [] if diagnostics is not None else None
            preceding_pcm = normalized_samples(original[start - 1]) * 32768 if start else None
            following_pcm = normalized_samples(original[end]) * 32768 if end < len(original) else None
            for bounds, patch in _mix_spans(crop * 32768, samples, excerpt_times, token_spans,
                                            rate, token_rate, replacements, preceding_pcm, following_pcm,
                                            preserve_neighbor_words=request.preserve_neighbor_words,
                                            fixed_timing=fixed_timing, mix_details=mix_details,
                                            worker_details=worker_details):
                mixed_pcm = encode_patch(patch, subtype)
                left, right = bounds.source
                if diagnostics is not None:
                    details.append(bounds)
                splice_start, splice_end = start + left, start + right
                if fixed_timing and (splice_start < cursor or len(mixed_pcm) != right - left):
                    raise ValueError("The edit could not fit its original time interval without shifting later audio.")
                output.extend((original[cursor:splice_start], mixed_pcm))
                if edit_spans is not None:
                    edit_spans.append(EditSpan(splice_start / rate, splice_end / rate,
                                               (splice_start + sample_shift) / rate,
                                               (splice_start + sample_shift + len(mixed_pcm)) / rate))
                sample_shift += len(mixed_pcm) - (right - left)
                cursor = splice_end
            if details:
                save_edit_capture(
                    diagnostics, edit_index, excerpt=excerpt, rate=rate,
                    vocoder_rate=worker_details[0]["native_rate_hz"] if worker_details else generated_rate,
                    source_start=start, output_shift=capture_shift, original=original[start:end],
                    subtype=subtype, raw_render=samples,
                    mixed_patch=np.concatenate(output[first_patch:]),
                    source_bounds=(details[0].source[0], details[-1].source[1]),
                    render_bounds=(details[0].render[0], details[-1].render[1]),
                    splice_details=details, mix_details=mix_details, requested_word_ranges=selected_here,
                )
    output.append(original[cursor:])
    result = np.concatenate(output)
    return rate, result[:, 0] if result.shape[1] == 1 else result
