"""Write optional audio comparisons in the host-mounted diagnostics folder."""

import json
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import soundfile as sf

from playdiffusion.audio_format import normalized_samples


def new_capture_directory():
    try:
        root = Path(os.environ.get(
            "PLAYDIFFUSION_DIAGNOSTICS_DIR", "~/.cache/playdiffusion/diagnostics"
        )).expanduser()
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        return root / f"{timestamp}-{uuid4().hex}"
    except (OSError, RuntimeError) as error:
        print(f"Could not initialize audio diagnostics: {error}", flush=True)
        return None


def _levels(samples):
    """Measure normalized samples without changing their level. Zero is -infinity dBFS."""
    data = normalized_samples(samples)
    if data.ndim == 1:
        data = data[:, None]
    peak = np.max(np.abs(data), axis=0, initial=0)
    rms = np.sqrt(np.mean(data ** 2, axis=0)) if len(data) else np.zeros_like(peak)
    return {
        key: [float(20 * np.log10(x)) if x > 0 else None for x in channel_levels]
        for key, channel_levels in (("peak_dbfs", peak), ("rms_dbfs", rms))
    }


def _interval(start, end, rate):
    return {"start_frame": start, "end_frame_exclusive": end,
            "start_seconds": start / rate, "end_seconds": end / rate}


def _voice_comparison(original, final, rate, start_frame):
    """Find short bursts that whole-sentence RMS can hide, on the source clock."""
    from scipy.signal import butter, sosfilt

    block = max(1, round(.02 * rate))
    starts = np.arange(0, len(original), block)
    sizes = np.minimum(block, len(original) - starts)

    def measure(samples):
        mono = normalized_samples(samples).reshape(len(samples), -1).mean(axis=1)
        power = np.add.reduceat(mono * mono, starts) / sizes
        # Bound the influence of digital silence in gaps between syllables.
        level = 10 * np.log10(np.maximum(power, 1e-7))
        treble = None
        if rate >= 16000 and np.mean(power) > 1e-7:
            high = sosfilt(butter(4, 3500, btype="highpass", fs=rate, output="sos"), mono)
            treble = 10 * np.log10(max(1e-12, np.mean(high * high) / np.mean(mono * mono)))
        return level, treble

    before, original_high = measure(original)
    after, final_high = measure(final)
    delta = after - before
    largest = int(np.argmax(np.abs(delta)))
    # A quiet model take may only need a global gain adjustment. Look for
    # short dips relative to its usual level difference on this sentence.
    relative = delta - np.median(delta)
    dips = (relative < -12) & (sizes == block)
    deepest = int(np.argmin(np.where(dips, relative, np.inf)))
    return {
        "window_frames": block,
        "relative_drop_windows_over_12_db": int(dips.sum()),
        "deepest_drop_at_seconds": (start_frame + int(starts[deepest])) / rate if dips.any() else None,
        "mean_absolute_rms_change_db": float(np.average(np.abs(delta), weights=sizes)),
        "largest_rms_change_db": float(delta[largest]),
        "largest_change_at_seconds": (start_frame + int(starts[largest])) / rate,
        "treble_share_change_above_3500_hz_db": (
            float(final_high - original_high) if original_high is not None and final_high is not None else None
        ),
    }


@contextmanager
def _capture_stage(destination, report):
    """Keep incomplete comparisons out of the published run directory."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".writing-", dir=destination.parent) as tmp:
        stage = Path(tmp) / destination.name
        stage.mkdir()
        report["files"] = {}
        yield stage
        (stage / "levels.json").write_text(json.dumps(report, indent=2, allow_nan=False),
                                            encoding="utf-8")
        stage.rename(destination)


def _publish_capture(destination, rate, report, files):
    with _capture_stage(destination, report) as stage:
        for name, audio, subtype, begin, end in files:
            sf.write(stage / name, audio, rate, subtype=subtype)
            report["files"][name] = {
                "subtype": subtype,
                "channels": audio.shape[1] if audio.ndim == 2 else 1,
                "frames": len(audio),
                "splice_in_file": _interval(begin, end, rate),
                "splice_levels_per_channel": _levels(audio[begin:end]),
            }


def _dub_levels(samples, rate, subtype):
    """Measure gaps and full-scale samples on each file's native clock."""
    block = max(1, round(.02 * rate))
    starts = np.arange(0, len(samples), block)
    sizes = np.minimum(block, len(samples) - starts)
    # Average channel energy so out-of-phase stereo still registers as sound.
    power = np.add.reduceat(np.mean(samples ** 2, axis=1), starts) / sizes
    active = power >= 10 ** (-55 / 10)
    boundaries = np.flatnonzero(np.diff(np.r_[False, ~active, False])).reshape(-1, 2)
    bits = {"PCM_U8": 8, "PCM_16": 16, "PCM_24": 24, "PCM_32": 32}.get(subtype)
    positive_limit = 1 - 2 ** (1 - bits) if bits else 1
    full_scale = (samples <= -1) | (samples >= positive_limit)
    return {
        "sample_rate_hz": rate, "subtype": subtype, "channels": samples.shape[1],
        "frames": len(samples), "duration_seconds": len(samples) / rate,
        "levels_per_channel": _levels(samples),
        "full_scale_samples_per_channel": full_scale.sum(axis=0).tolist(),
        "window_frames": block, "quiet_threshold_dbfs": -55,
        "quiet_seconds": int(sizes[~active].sum()) / rate,
        "quiet_intervals": [_interval(int(a * block), min(len(samples), int(b * block)), rate)
                            for a, b in boundaries],
        "active_seconds": int(sizes[active].sum()) / rate,
        "first_active_seconds": int(starts[active][0]) / rate if active.any() else None,
        "last_active_end_seconds": int((starts + sizes)[active][-1]) / rate if active.any() else None,
    }


def save_dub_capture(directory, index, *, metadata, original=None, raw=None, fitted=None, reference=None):
    """Publish the available stages of one take, even if rendering or fitting failed."""
    try:
        destination = Path(directory) / f"dub-{index:03d}"
        report = dict(metadata)
        start = report.get("start_seconds", 0)
        end = report.get("end_seconds")
        with _capture_stage(destination, report) as stage:
            aligned = {}
            source_clock = None
            for name, path in (("original.wav", original), ("raw.wav", raw), ("fitted.wav", fitted)):
                if path is None:
                    continue
                with sf.SoundFile(path) as sound:
                    rate, subtype = sound.samplerate, sound.subtype
                    samples = sound.read(dtype="float64", always_2d=True)
                if not len(samples) or not np.isfinite(samples).all():
                    raise ValueError(f"Invalid {name} samples.")
                # Write audio alone, omitting filenames and any input metadata tags.
                sf.write(stage / name, samples, rate, subtype=subtype)
                report["files"][name] = _dub_levels(samples, rate, subtype)
                if name == "raw.wav" and start is not None and end is not None and end > start:
                    report["raw_to_target_duration_ratio"] = (len(samples) / rate) / (end - start)
                if name == "original.wav":
                    source_clock = (rate, len(samples))
                if source_clock == (rate, len(samples)):
                    aligned[name] = samples

            if "fitted.wav" in aligned:
                before, after = aligned["original.wav"], aligned["fitted.wav"]
                rate = source_clock[0]
                report["final_vs_original"] = _voice_comparison(before, after, rate, round((start or 0) * rate))
                if reference is not None:
                    try:
                        from .speaker_embeddings import reference_comparison

                        compare = reference_comparison(reference, local_files_only=True)
                        scores = compare and compare(before, aligned.get("raw.wav"), after, rate)
                        if scores:
                            report["speaker_similarity"] = scores
                    except (ImportError, OSError, RuntimeError, ValueError):
                        # Keep the audio and level report if the optional encoder is unavailable.
                        pass
        print(f"Saved dubbing diagnostics: {destination}", flush=True)
        return True
    except (OSError, RuntimeError, TypeError, ValueError, OverflowError) as error:
        print(f"Could not save dubbing diagnostics ({type(error).__name__})", flush=True)
        return False


def save_voice_capture(directory, index, *, rate, subtype, start_frame, original, raw_render,
                       final, backend, preview, settings, mix, skipped_silence=False, speaker_similarity=None,
                       cleaned_render=None):
    """Save one selected turn on the source clock, omitting raw audio if no model ran."""
    try:
        destination = directory / f"voice-{index:03d}"
        report = {
            "sample_rate_hz": rate,
            "selection_in_recording": _interval(start_frame, start_frame + len(original), rate),
            "backend": backend,
            "preview": preview,
            "reused_preview": raw_render is None and not skipped_silence,
            "skipped_silence": skipped_silence,
            "generation_settings": settings,
            "mix": mix,
            "final_vs_original": _voice_comparison(original, final, rate, start_frame),
        }
        if speaker_similarity:
            report["speaker_similarity"] = speaker_similarity
        files = [("original.wav", original, subtype, 0, len(original))]
        if raw_render is not None:
            raw = np.asarray(raw_render, dtype=np.float32)
            report["raw_vs_original"] = _voice_comparison(original, raw, rate, start_frame)
            files.append(("raw-render.wav", raw, "FLOAT", 0, len(raw)))
        if cleaned_render is not None:
            cleaned = np.asarray(cleaned_render, dtype=np.float32)
            report["cleaned_vs_original"] = _voice_comparison(original, cleaned, rate, start_frame)
            files.append(("cleaned-render.wav", cleaned, "FLOAT", 0, len(cleaned)))
        files.append(("final.wav", final, subtype, 0, len(final)))
        _publish_capture(destination, rate, report, files)
        print(f"Saved voice diagnostics: {destination}", flush=True)
        return True
    except (OSError, RuntimeError, TypeError, ValueError, OverflowError) as error:
        print(f"Could not save voice diagnostics in {directory}: {error}", flush=True)
        return False


def save_edit_capture(directory, index, *, excerpt, rate, vocoder_rate, source_start,
                      output_shift, original, subtype, raw_render, mixed_patch,
                      source_bounds, render_bounds, splice_details, mix_details=None, requested_word_ranges=()):
    """Publish a complete comparison or log a capture failure and continue inference."""
    try:
        left, right = source_bounds
        raw_left = min(len(raw_render), max(0, render_bounds[0]))
        raw_right = min(len(raw_render), max(raw_left, render_bounds[1]))
        final_right = left + len(mixed_patch)
        final = np.concatenate((original[:left], mixed_patch, original[right:]))
        raw_normalized = np.asarray(raw_render, dtype=np.float32) / 32768
        output_start = source_start + output_shift
        generation_fields = {"inpaint_backend", "preserve_neighbor_words", "reference_context"}
        if excerpt.inpaint_backend in ("playdiffusion", "f5-tts"):
            generation_fields.add("num_steps")
        if excerpt.inpaint_backend == "playdiffusion":
            generation_fields.update(("guidance", "init_temp", "init_diversity", "topk", "rescale", "keep_video_sync",
                                      "audio_token_syllable_ratio"))
        report = {
            "sample_rate_hz": rate,
            "native_vocoder_sample_rate_hz": vocoder_rate,
            "input_text": excerpt.input_text,
            "output_text": excerpt.output_text,
            "generation_settings": excerpt.model_dump(include=generation_fields),
            "input_word_times_in_excerpt_seconds": excerpt.input_word_times,
            "input_excerpt_in_recording": _interval(source_start, source_start + len(original), rate),
            "output_excerpt_in_recording": _interval(output_start, output_start + len(final), rate),
            "input_splice_in_recording": _interval(source_start + left, source_start + right, rate),
            "output_splice_in_recording": _interval(output_start + left, output_start + final_right, rate),
            "splices": [],
        }
        if requested_word_ranges:
            ranges = [{"start_index": first, "end_index_exclusive": stop}
                      for first, stop in requested_word_ranges]
            report["requested_word_ranges_in_recording"] = ranges
            if len(ranges) == 1:
                report["requested_words_in_recording"] = ranges[0]
        # A render can contain several edits with original audio between them.
        # Sample positions below are relative to the three saved WAV files.
        shift = 0
        for i, bounds in enumerate(splice_details):
            (src_a, src_b), (raw_a, raw_b), generated_src, generated_raw = bounds
            final_a = src_a + shift
            final_b = final_a + raw_b - raw_a
            report["splices"].append({
                "splice_in_original": _interval(src_a, src_b, rate),
                "splice_in_raw_render": _interval(raw_a, raw_b, rate),
                "splice_in_final": _interval(final_a, final_b, rate),
                "regenerated_in_original": _interval(*generated_src, rate),
                "regenerated_in_raw_render": _interval(*generated_raw, rate),
                "mix": mix_details[i] if mix_details is not None else {},
                "levels_per_channel": {
                    "original": _levels(original[src_a:src_b]),
                    "raw_render": _levels(raw_normalized[raw_a:raw_b]),
                    "final": _levels(final[final_a:final_b]),
                },
            })
            shift = final_b - src_b
        destination = directory / f"edit-{index:03d}"
        _publish_capture(destination, rate, report, (
            ("original.wav", original, subtype, left, right),
            ("raw-render.wav", raw_normalized, "FLOAT", raw_left, raw_right),
            ("final.wav", final, subtype, left, final_right),
        ))
        print(f"Saved edit diagnostics: {destination}", flush=True)
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"Could not save edit diagnostics in {directory}: {error}", flush=True)
