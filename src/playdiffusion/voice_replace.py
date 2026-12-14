"""Fit converted voice turns to the channel layout and clock of a recording."""

from math import ceil, isfinite
from numbers import Real
from os import PathLike

import numpy as np
import soundfile as sf
from scipy.ndimage import convolve1d, maximum_filter1d, uniform_filter1d
from scipy.signal import butter, sosfiltfilt

from playdiffusion.audio_format import encode_patch, normalized_samples, sample_dtype, wav_subtype
from playdiffusion.edit_spans import EditSpan


def _frame_ranges(intervals, rate, frames):
    """Validate all selections before starting the first model call."""
    ranges = []
    previous = 0
    for interval in intervals:
        try:
            start, end = interval
        except (ValueError, TypeError) as error:
            raise ValueError("Each voice selection needs a start and end in seconds.") from error
        if any(isinstance(t, bool) or not isinstance(t, Real) or not isfinite(t) for t in (start, end)):
            raise ValueError("Voice selection times must be finite numbers in seconds.")
        if not 0 <= start < end <= (frames + .5) / rate:
            raise ValueError("Select voice turns inside the recording.")
        a, b = round(start * rate), round(end * rate)
        if a < previous or b > frames:
            raise ValueError("Select ordered, non-overlapping voice turns inside the recording.")
        if a >= b:
            raise ValueError("A voice selection is shorter than one sample.")
        ranges.append((a, b))
        previous = b
    if not ranges:
        raise ValueError("Select at least one voice turn.")
    return ranges


def _ramp(frames):
    return 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, frames))


def _convert_turn(mono, rate, converter, on_chunk=None, offsets=None):
    # Keep manual long selections within the model's 15-second window. Balance
    # the chunks so even the last one has enough context to convert speech.
    limit = 15 * rate
    pad = round(.06 * rate)
    count = 1 if len(mono) <= limit else ceil(len(mono) / (limit - 2 * pad))
    edges = np.linspace(0, len(mono), count + 1, dtype=int)
    output = np.empty(len(mono), dtype=np.float64)
    ramp = _ramp(2 * pad)
    for chunk, (start, end) in enumerate(zip(edges, edges[1:]), 1):
        a, b = max(0, start - pad), min(len(mono), end + pad)
        if on_chunk is not None:
            on_chunk(chunk, count)
        converted = np.asarray(converter(mono[a:b].copy(), rate))
        if offsets is not None and isinstance(getattr(converter, "last_offset_ms", None), Real):
            offsets.append(float(converter.last_offset_ms))
        if converted.shape != (b - a,) or converted.dtype.kind != "f" or not np.isfinite(converted).all():
            raise ValueError("Voice conversion must return finite mono floating-point audio of the original length.")
        # Inside a long turn only converted audio participates in the join.
        overlap = len(ramp) if start else 0
        if overlap:
            output[a:a + overlap] *= 1 - ramp
            output[a:a + overlap] += converted[:overlap] * ramp
        output[a + overlap:b] = converted[overlap:]
    return output


def _speech_power(power):
    """Typical strong syllable, excluding pauses and isolated peaks."""
    active = power[power > .001 * power.max()]
    return float(np.percentile(active, 85)) if active.size else 0.


def _restore_stereo(source, patch, rate):
    """Keep quiet stereo detail around centered speech without adding the dry voice."""
    if source.shape[1] != 2 or np.array_equal(source[:, 0], source[:, 1]):
        return
    mid = (source[:, 0] + source[:, 1]) * .5
    side = (source[:, 0] - source[:, 1]) * .5

    def average(data):
        return uniform_filter1d(data, max(1, round(.14 * rate)), mode="nearest")

    # A panned voice also appears in L-R. Remove the component correlated
    # with the center, and leave wide or hard-panned passages alone.
    mid_power = np.maximum(average(mid * mid), 1e-10)
    ratio = np.sqrt(np.maximum(0, average(side * side)) / mid_power)
    residual = side - mid * (average(mid * side) / mid_power)
    residual *= np.clip((.15 - ratio) / .05, 0, 1)
    patch[:, 0] += residual
    patch[:, 1] -= residual


def _track_dynamics(gains, original_power, converted_power, sizes, calibration):
    """Rein in fast attacks missed by the 140 ms level match."""
    # Compare 20 ms blocks after applying the slower gain. Link channels and
    # ignore differences below the noise floor or within 1.5 dB of the source.
    target = original_power.max(axis=1)
    rendered = converted_power * gains.max(axis=1) ** 2
    floor = max(1e-12, .001 * target.mean())
    difference = 10 * np.log10((target + floor) / (rendered + floor))
    correction = np.sign(difference) * np.maximum(0, np.abs(difference) - 1.5)
    if not np.any(correction):
        return 0.

    # A burst can precede a vowel by a whole block. Allow more attenuation
    # than boost, smooth across adjacent blocks, then interpolate as usual.
    correction = convolve1d(np.clip(correction, -15, 3), [.15, .7, .15], mode="nearest")
    adjustment = 10 ** (correction / 20)
    original_energy = sizes @ original_power.sum(axis=1)
    adjusted_energy = sizes @ (converted_power * (gains ** 2).sum(axis=1) * adjustment ** 2)
    adjustment *= np.clip(np.sqrt(original_energy / max(1e-12, adjusted_energy)), .92, 1.08)
    # Preserve channel balance when the louder side reaches the 6 dB ceiling.
    ceiling = np.sqrt(calibration * 10 ** .6) / np.maximum(gains.max(axis=1), 1e-12)
    gains *= np.minimum(adjustment, ceiling)[:, None]
    return float(max(0, -correction.min()))


def _tame_excess_treble(source, patch, rate):
    """Reduce unusually strong top end after volume matching."""
    if rate < 16000 or len(patch) < .1 * rate:
        return 0.
    # Include the 2–3 kHz region where harsh vowel attacks can survive
    # a correction limited to sibilants.
    highpass = butter(4, 2300, btype="highpass", fs=rate, output="sos")
    high = sosfiltfilt(highpass, patch, axis=0)
    original_high = sosfiltfilt(highpass, source)
    power = np.mean(patch ** 2)
    source_share = np.mean(original_high ** 2) / max(1e-12, np.mean(source ** 2))
    voice_share = np.mean(high ** 2) / max(1e-12, power)
    # Allow a brighter target voice. A floor keeps near-silent bands from
    # triggering a cut. A zero-phase filter leaves consonants in time.
    excess = 10 * np.log10(max(1e-12, voice_share) / max(.001, source_share))
    cut = float(np.clip(excess - 1.5, 0, 8))
    if cut:
        patch -= (1 - 10 ** (-cut / 20)) * high
        patch *= min(1.15, np.sqrt(power / max(1e-12, np.mean(patch ** 2))))
    return cut


def _limit_peaks(patch, rate):
    """Duck only the neighbourhood of an overload, keeping all channels linked."""
    peaks = np.max(np.abs(patch), axis=1)
    if peaks.max() <= 1:
        return 0.
    # Every sample in the smoothing window sees the original peak. This
    # bounds the result without clipping or shifting the waveform.
    window = 2 * round(.005 * rate) + 1
    envelope = maximum_filter1d(peaks, window, mode="nearest")
    gain = uniform_filter1d(.999 / np.maximum(.999, envelope), window, mode="nearest")
    patch *= gain[:, None]
    return float(-20 * np.log10(gain.min()))


def _mono_source(source):
    mono = source.mean(axis=1)
    if not np.any(mono) and np.any(source):
        # A pair of opposite-polarity channels cancels in a simple downmix.
        mono = source[:, np.argmax(np.mean(source ** 2, axis=0))]
    return (mono / max(1, np.max(np.abs(mono)))).astype(np.float32)


def _mix_turn(source, rate, converter, on_chunk=None, diagnostics=None, prepared=None, mix_mode="auto",
              cleaner=None, on_cleanup=None):
    mono = _mono_source(source)
    if not np.any(mono):
        if diagnostics is not None:
            diagnostics["skipped_silence"] = True
        return source
    if prepared is None:
        offsets = [] if diagnostics is not None else None
        converted = _convert_turn(mono, rate, converter, on_chunk, offsets)
        group_size = 1
    else:
        converted, offset, group_size = prepared
        converted = np.asarray(converted, dtype=np.float64)
        offsets = [offset]
    if not np.any(converted):
        raise ValueError("The voice converter returned only silence.")
    if diagnostics is not None:
        diagnostics["raw_render"] = converted
    if cleaner is not None:
        converted = _convert_turn(converted, rate, cleaner, on_cleanup)
        if not np.any(converted):
            raise ValueError("Voice cleanup returned only silence. Try a different model or turn cleanup off.")
        if diagnostics is not None:
            diagnostics["cleaned_render"] = converted

    # Compare energy on the original timeline. Smooth across syllables so
    # individual pitches and transients do not modulate the gain.
    block = max(1, round(.02 * rate))
    starts = np.arange(0, len(source), block)
    sizes = np.minimum(block, len(source) - starts)
    centers = starts + (sizes - 1) / 2
    original_power = np.add.reduceat(source ** 2, starts, axis=0) / sizes[:, None]
    converted_power = np.add.reduceat(converted ** 2, starts) / sizes
    local_source = np.maximum(0, uniform_filter1d(original_power, 7, axis=0, mode="nearest"))
    local_voice = np.maximum(0, uniform_filter1d(converted_power, 7, mode="nearest"))
    # A consistently soft take can need substantial calibration. Limit extra
    # boost in a dropout to 6 dB above that calibration. Use a common floor
    # for every channel so the source's stereo image doesn't move.
    loudest = local_source.max(axis=1)
    calibration = _speech_power(loudest) / max(1e-12, _speech_power(local_voice))
    floor = loudest / max(1e-12, calibration * 10 ** .6)
    effective_voice = np.maximum(1e-12, np.maximum(local_voice, floor))
    gains = np.sqrt(local_source / effective_voice[:, None])
    close = mix_mode == "close" or (mix_mode == "auto" and
                                    getattr(converter, "backend", None) in ("seed-vc", "miocodec"))
    envelope_cut = 0.
    if close:
        envelope_cut = _track_dynamics(gains, original_power, converted_power, sizes, calibration)
    samples = np.arange(len(source))
    patch = np.empty_like(source)
    for channel, gain in enumerate(gains.T):
        patch[:, channel] = converted * np.interp(samples, centers, gain)
    treble_cut = 0.
    if close:
        treble_cut = _tame_excess_treble(mono, patch, rate)
    _restore_stereo(source, patch, rate)
    reduction = _limit_peaks(patch, rate)

    # Keep the source only at the two seams and in sustained quiet pauses.
    # The absolute gate protects quiet speech in a loud recording.
    fade = min(round(.015 * rate), len(source) // 2)
    ramp = _ramp(fade)[:, None]

    def transition(start, weight):
        segment = slice(start, start + fade)
        patch[segment] = source[segment] * (1 - weight) + patch[segment] * weight

    if fade:
        transition(0, ramp)
        transition(len(source) - fade, ramp[::-1])
    levels = np.sqrt(original_power.max(axis=1))
    quiet = levels < min(.003, .04 * levels.max())
    transitions = np.flatnonzero(np.diff(quiet, prepend=False, append=False))
    restored_frames = 0
    for first, last in transitions.reshape(-1, 2):
        a, b = first * block, min(last * block, len(source))
        if b - a < .12 * rate:
            continue
        if a:
            transition(a, ramp[::-1])
            a += fade
        if b < len(source):
            b -= fade
            transition(b, ramp)
        patch[a:b] = source[a:b]
        restored_frames += b - a
    if diagnostics is not None:
        diagnostics["mix"] = {
            "mode": "close" if close else "standard",
            "fade_frames": fade,
            "restored_pause_frames": int(restored_frames),
            "calibration_db": float(10 * np.log10(calibration)) if calibration else None,
            "max_extra_gain_db": 6,
            "gain_limited_frames": int(sizes[local_voice < floor].sum()),
            "max_peak_reduction_db": reduction,
            "max_envelope_cut_db": envelope_cut,
            "treble_cut_db": treble_cut,
            "chunk_crop_offsets_ms": offsets,
            "lines_in_model_request": group_size,
        }
    return patch


def _timestamp(frame, rate):
    minutes, rest = divmod(round(frame * 100 / rate), 6000)
    return f"{minutes}:{rest // 100:02d}.{rest % 100:02d}"


def _short_groups(converters, ranges, rate):
    """Share context only across short selections using the same prepared target."""
    groups = []
    pending = {}
    for i, (convert, (a, b)) in enumerate(zip(converters, ranges, strict=True), 1):
        backend = getattr(convert, "backend", None)
        if backend == "playdiffusion":
            # Round up to a 20 ms token and allow 160 ms on each side.
            duration = ceil((b - a) * 50 / rate) / 50 + .32
            limit = 1.5
        elif backend == "seed-vc":
            duration = (b - a) / rate + 2 * convert.service.lead / convert.service.rate
            limit = 2
        else:
            continue
        if b - a > limit * rate:
            continue
        # A four-second budget including guards leaves room even for a
        # 25-second reference in the model's 30-second window.
        group, used = pending.get(id(convert), (None, 0))
        if group is None or used + duration > 4:
            group, used = [], 0
            groups.append(group)
        group.append(i)
        pending[id(convert)] = group, used + duration
    return {group[0]: group for group in groups if len(group) > 1}


def _preview_samples(path, start, end, frames, rate, samples, subtype):
    with sf.SoundFile(path) as take:
        left = min(start, 3 * rate)
        right = min(frames - end, 3 * rate)
        if (take.samplerate != rate or take.channels != samples.shape[1] or take.subtype != subtype
                or len(take) != left + end - start + right):
            raise ValueError("The preview no longer matches the recording. Preview this line again.")
        take.seek(left)
        return take.read(end - start, dtype=samples.dtype.name, always_2d=True)


def replace_voice(source_path, intervals, converter, *, preview=False, preview_files=None,
                  progress=None, service=False, scope=None, capture=None, mix_mode="auto", group_short=True,
                  take_plans=None, take_reports=None, default_patches=None, default_previews=None, cleaner=None):
    """Return ((rate, samples), edit spans) for ordered turns in seconds.

    Pass one converter or an interval-to-converter dictionary. Each converter
    receives normalized mono float32 audio and its sample rate and returns
    mono floating-point audio on the same sample clock. A preview contains
    one turn and up to three seconds of context per side.
    A final mix can reuse those already blended frames from the same request.
    Progress is weighted by selected audio duration and uses source timestamps.
    """
    if mix_mode not in ("auto", "standard", "close"):
        raise ValueError("Choose a valid dialogue mix.")
    if not isinstance(source_path, (str, PathLike)):
        raise ValueError("Provide a source audio file.")
    if not isinstance(intervals, (list, tuple)) or (preview and len(intervals) != 1):
        raise ValueError("Provide an ordered list of turns, or one turn for a preview.")
    if progress is not None:
        progress(0.0, "Reading source recording")
    with sf.SoundFile(source_path) as audio:
        rate, subtype = audio.samplerate, wav_subtype(audio.subtype)
        frames = len(audio)
        ranges = _frame_ranges(intervals, rate, frames)
        first, last = 0, frames
        if preview:
            first = max(0, ranges[0][0] - 3 * rate)
            last = min(len(audio), ranges[0][1] + 3 * rate)
        audio.seek(first)
        samples = audio.read(last - first, dtype=sample_dtype(subtype), always_2d=True)
    if len(samples) != last - first or not np.isfinite(samples).all():
        raise ValueError("The source recording is incomplete or contains invalid samples.")

    spans = []
    total = sum(end - start for start, end in ranges)
    completed = 0
    first_request = True
    converters = [converter.get(tuple(t)) if isinstance(converter, dict) else converter for t in intervals]
    groups = _short_groups(converters, ranges, rate) if group_short and not preview and len(ranges) > 1 else {}
    prepared = {}
    for number, ((start, end), interval) in enumerate(zip(ranges, intervals, strict=True), 1):
        a, b = start - first, end - first
        item = scope or f"sentence {number}/{len(ranges)}"
        label = f"{item} · {_timestamp(start, rate)}–{_timestamp(end, rate)}"
        details = dict(raw_render=None, mix={}) if capture is not None else None
        path = preview_files.get(tuple(interval)) if preview_files and not preview else None
        if path:
            if progress is not None:
                progress(completed / total, f"Reusing preview for {label}")
            final = _preview_samples(path, start, end, frames, rate, samples, subtype)
            default = (default_previews or {}).get(tuple(interval))
            if default_patches is not None and default and default != path:
                default_patches[a] = _preview_samples(default, start, end, frames, rate, samples, subtype)
        else:
            convert = converters[number - 1]
            if not callable(convert):
                raise ValueError("Provide a voice converter for each new selection.")
            plan = take_plans.get(tuple(interval)) if take_plans else None
            variants = plan.variants if plan else [(convert, "", {})]
            grouped = number in prepared

            def on_chunk(chunk, count, cleaning=False):
                nonlocal first_request
                fraction = (chunk - 1) / count
                # Grouped synthesis generates all candidates before cleaning
                # the individual lines. Keep progress in that same order.
                if cleaner is not None and not grouped:
                    fraction = .8 + .2 * fraction if cleaning else .8 * fraction
                fraction = (attempt + fraction) / len(variants)
                if cleaner is not None and grouped:
                    fraction = .8 + .2 * fraction if cleaning else .8 * fraction
                position = completed + (b - a) * fraction
                desc = f"Cleaning {item} with {cleaner.name}" if cleaning else f"Converting {label}"
                if plan:
                    desc += f" · take {attempt + 1}/{len(variants)} · {variants[attempt][1]}"
                if count > 1:
                    desc += f" · chunk {chunk}/{count}"
                if service and not cleaning:
                    desc += " · Waiting for the service"
                    if first_request:
                        desc += " · First request may load the model"
                        first_request = False
                progress(position / total, desc)

            def on_cleanup(chunk, count):
                on_chunk(chunk, count, cleaning=True)

            source = normalized_samples(samples[a:b])
            if number in groups:
                # Read only requested turns. Never send the audio in between
                # or a take already approved in the preview player.
                lines = {}
                for i in groups[number]:
                    if preview_files and preview_files.get(tuple(intervals[i - 1])):
                        continue
                    left, right = ranges[i - 1]
                    audio = samples[left:right]
                    if np.any(audio):
                        lines[i] = _mono_source(normalized_samples(audio))
                if len(lines) > 1:
                    grouped = True
                    label = "sentences " + ", ".join(map(str, lines)) + f" of {len(ranges)}"
                    for attempt, (candidate, _, _) in enumerate(variants):
                        if progress is not None:
                            on_chunk(1, 1)
                        outputs = candidate.convert_lines(list(lines.values()), rate)
                        for i, (waveform, offset) in zip(lines, outputs, strict=True):
                            prepared.setdefault(i, []).append((waveform, offset, len(lines)))
            # A grouped request still gets a separate winner for each line.
            rendered = prepared.pop(number, None)
            mixes, records = [], []
            for attempt, (candidate, _, _) in enumerate(variants):
                record = dict(raw_render=None, mix={}) if capture is not None else None
                mixes.append(_mix_turn(source, rate, candidate, on_chunk if progress is not None else None,
                                       record, rendered[attempt] if rendered else None, mix_mode=mix_mode,
                                       cleaner=cleaner, on_cleanup=on_cleanup if progress is not None else None))
                records.append(record)
                if not np.any(source):
                    break
            winner = 0
            if len(mixes) > 1:
                if progress is not None:
                    detail = " · Checking words with local Whisper" if plan.word_check else ""
                    progress((completed + b - a) / total, f"Comparing {len(mixes)} takes for {item}{detail}")
                winner, report = plan.select(source, mixes, rate)
                if take_reports is not None:
                    take_reports[tuple(interval)] = report
                # Only keep the PCM that differs from the selected output.
                # A stochastic first take cannot be reconstructed by rerunning it.
                if winner and default_patches is not None:
                    default_patches[a] = encode_patch(mixes[0], subtype)
            details = records[winner]
            final = encode_patch(mixes[winner], subtype)
        if capture is not None:
            capture(number, rate=rate, subtype=subtype, start_frame=start, preview=preview,
                    original=samples[a:b], final=final, **details)
        samples[a:b] = final
        spans.append(EditSpan(a / rate, b / rate, a / rate, b / rate))
        completed += b - a
    if progress is not None:
        progress(1.0, "Voice conversion complete")
    return (rate, samples[:, 0] if samples.shape[1] == 1 else samples), spans
