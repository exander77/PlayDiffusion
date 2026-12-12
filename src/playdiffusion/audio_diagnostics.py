"""Write optional, edit-scoped audio comparisons in the host-mounted diagnostics folder."""

import json
import os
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
        print(f"Could not initialize edit diagnostics: {error}", flush=True)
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


def save_edit_capture(directory, index, *, excerpt, rate, vocoder_rate, source_start,
                      output_shift, original, subtype, raw_render, mixed_patch,
                      source_bounds, render_bounds, splice_details):
    """Publish a complete comparison or log a capture failure and continue inference."""
    try:
        left, right = source_bounds
        raw_left = min(len(raw_render), max(0, render_bounds[0]))
        raw_right = min(len(raw_render), max(raw_left, render_bounds[1]))
        final_right = left + len(mixed_patch)
        final = np.concatenate((original[:left], mixed_patch, original[right:]))
        raw_normalized = np.asarray(raw_render, dtype=np.float32) / 32768
        output_start = source_start + output_shift
        generation_fields = {"inpaint_backend", "num_steps", "preserve_neighbor_words"}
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
            "files": {},
        }
        if excerpt.regenerate_word_range is not None:
            first, stop = excerpt.regenerate_word_range
            report["requested_words_in_recording"] = {"start_index": first, "end_index_exclusive": stop}
        # A render can contain several edits with original audio between them.
        # Sample positions below are relative to the three saved WAV files.
        shift = 0
        for (src_a, src_b), (raw_a, raw_b), generated_src, generated_raw in splice_details:
            final_a = src_a + shift
            final_b = final_a + raw_b - raw_a
            report["splices"].append({
                "splice_in_original": _interval(src_a, src_b, rate),
                "splice_in_raw_render": _interval(raw_a, raw_b, rate),
                "splice_in_final": _interval(final_a, final_b, rate),
                "regenerated_in_original": _interval(*generated_src, rate),
                "regenerated_in_raw_render": _interval(*generated_raw, rate),
            })
            shift = final_b - src_b
        directory.mkdir(parents=True, exist_ok=True)
        destination = directory / f"edit-{index:03d}"
        with TemporaryDirectory(prefix=".writing-", dir=directory) as tmp:
            stage = Path(tmp) / destination.name
            stage.mkdir()
            for name, audio, file_subtype, begin, end in (
                ("original.wav", original, subtype, left, right),
                ("raw-render.wav", raw_normalized, "FLOAT", raw_left, raw_right),
                ("final.wav", final, subtype, left, final_right),
            ):
                sf.write(stage / name, audio, rate, subtype=file_subtype)
                region = audio[begin:end]
                report["files"][name] = {
                    "subtype": file_subtype,
                    "channels": audio.shape[1] if audio.ndim == 2 else 1,
                    "splice_in_file": _interval(begin, end, rate),
                    "splice_levels_per_channel": _levels(region),
                }
            (stage / "levels.json").write_text(json.dumps(report, indent=2, allow_nan=False),
                                                encoding="utf-8")
            stage.rename(destination)
        print(f"Saved edit diagnostics: {destination}", flush=True)
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"Could not save edit diagnostics in {directory}: {error}", flush=True)
