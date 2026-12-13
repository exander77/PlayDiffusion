import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from mock_token_render import GROWTH_TOKENS, TOKEN_RATE, report_token_span

from playdiffusion import InpaintInput, PlayDiffusion
from playdiffusion.edit_spans import EditSpan


class AudioDiagnosticsTest(unittest.TestCase):
    rate = 16000
    vocoder_rate = 24000

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "diagnostics"
        env = patch.dict(os.environ, PLAYDIFFUSION_DIAGNOSTICS_DIR=str(self.root))
        env.start()
        self.addCleanup(env.stop)

        words = [f"word{i}" for i in range(32)]
        changed = words.copy()
        changed[6], changed[25] = "seven", "pink"
        frames = self.rate * len(words)
        rng = np.random.default_rng(42)
        self.source = np.zeros((frames, 2), dtype=np.int16)
        self.source[:, 0] = rng.integers(-3000, 3000, frames)
        path = Path(temp.name) / "source.wav"
        sf.write(path, self.source, self.rate)
        self.request = InpaintInput(
            audio=str(path), input_text=" ".join(words), output_text=" ".join(changed),
            preserve_neighbor_words=False,
            input_word_times=[dict(word=w, start=i + 0.1, end=i + 0.7)
                              for i, w in enumerate(words)],
        )
        self.engine = PlayDiffusion.__new__(PlayDiffusion)
        self.engine.frame_rate = 50
        self.engine.static_word_buffer = 5
        self.engine.dynamic_word_buffer = 1
        self.engine.break_spacing_time = 0.5
        self.engine._inpaint_full = self.render

    def render(self, excerpt, edit_spans, *, preserve_neighbor_words=False):
        # A known nonzero DC signal yields an exact peak and RMS in the raw
        # capture. Growing the clip exercises the second edit's output offset.
        report_token_span(excerpt, edit_spans, GROWTH_TOKENS)
        n = (round(sf.info(excerpt.audio).duration * self.vocoder_rate)
             + GROWTH_TOKENS * self.vocoder_rate // TOKEN_RATE)
        return self.vocoder_rate, np.full(n, 8192, dtype=np.int16)

    def capture(self):
        return self.engine.inpaint_with_spans(self.request.model_copy(update={"audio_diagnostics": True}))

    def test_default_and_failed_capture_leave_render_usable(self):
        expected, _ = self.engine.inpaint_with_spans(self.request)
        self.assertFalse(self.root.exists())
        self.root.touch()  # A regular file prevents capture even when tests run as root.
        actual, _ = self.capture()
        self.assertEqual(expected[0], actual[0])
        np.testing.assert_array_equal(expected[1], actual[1])

    def test_simultaneous_requests_write_distinct_directories(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: self.capture(), range(2)))
        self.assertEqual(len(results), 2)
        runs = list(self.root.iterdir())
        self.assertEqual(len(runs), 2)
        for run in runs:
            self.assertEqual(len(list(run.glob("edit-*/levels.json"))), 2)

    def test_two_splices_share_one_capture_with_original_audio_in_between(self):
        words = self.request.input_text.split()
        words[6], words[10] = "seven", "pink"
        request = self.request.model_copy(update={"output_text": " ".join(words), "audio_diagnostics": True,
                                                  "preserve_neighbor_words": True})

        def render(excerpt, edit_spans, *, preserve_neighbor_words=False):
            entries = {item["word"]: item for item in excerpt.input_word_times}
            growth = 0.12
            for prior, key in enumerate(("word6", "word10")):
                # The second output interval includes the first edit's duration change.
                a, b = entries[key]["start"], entries[key]["end"]
                shift = prior * growth
                edit_spans.append(EditSpan(a, b, a + shift, b + shift + growth))
            samples = sf.info(excerpt.audio).frames + round(2 * growth * self.rate)
            return self.rate, np.full(samples, 8192, dtype=np.int16)

        self.engine._inpaint_full = render
        (_, output), marks = self.engine.inpaint_with_spans(request)
        capture, = self.root.glob("*/edit-*")
        report = json.loads((capture / "levels.json").read_text())
        self.assertEqual(len(report["splices"]), 2)
        self.assertEqual(len(marks), 2)
        begin = report["output_excerpt_in_recording"]["start_frame"]
        end = report["output_excerpt_in_recording"]["end_frame_exclusive"]
        final, _ = sf.read(capture / "final.wav", dtype="int16", always_2d=True)
        np.testing.assert_array_equal(final, output[begin:end])
        for mark, detail in zip(marks, report["splices"]):
            self.assertEqual(begin + detail["splice_in_final"]["start_frame"], round(mark.output_start * self.rate))
            self.assertEqual(begin + detail["splice_in_final"]["end_frame_exclusive"], round(mark.output_end * self.rate))
            for splice_key, model_key in (("splice_in_original", "regenerated_in_original"),
                                          ("splice_in_raw_render", "regenerated_in_raw_render")):
                self.assertLess(detail[splice_key]["start_frame"], detail[model_key]["start_frame"])
                self.assertGreater(detail[splice_key]["end_frame_exclusive"], detail[model_key]["end_frame_exclusive"])

    def test_merge_retains_gain_matching_and_short_fades_for_a_separate_word(self):
        words = [f"word{i}" for i in range(9)]
        changed = words.copy()
        changed[1], changed[3], changed[6] = "one", "three", "six"
        request = self.request.model_copy(update={
            "input_text": " ".join(words), "output_text": " ".join(changed),
            "input_word_times": [dict(word=w, start=i * .4, end=(i + 1) * .4) for i, w in enumerate(words)],
            "keep_video_sync": True, "preserve_neighbor_words": True, "audio_diagnostics": True,
        })
        t = np.arange(round(3.6 * self.rate)) / self.rate
        original = np.rint(3000 * np.sin(2 * np.pi * 200 * t)).astype(np.int16)
        sf.write(request.audio, original, self.rate)
        raw = original.copy()
        a, b = round(2.4 * self.rate), round(2.8 * self.rate)
        # Only the last target is too loud. The unrelated generated vowels
        # immediately around it must also trigger shorter fades.
        raw[a:b] *= 3
        margin = round(.06 * self.rate)
        for region in (slice(a - margin, a), slice(b, b + margin)):
            raw[region] = np.rint(3000 * np.sin(2 * np.pi * 500 * t[region]))

        def render(excerpt, edit_spans, **kwargs):
            edit_spans.extend([EditSpan(.4, 1.6, .4, 1.6), EditSpan(2.4, 2.8, 2.4, 2.8)])
            return self.rate, raw

        self.engine._inpaint_full = render
        (_, result), marks = self.engine.inpaint_with_spans(request)
        self.assertEqual(len(result), len(original))
        np.testing.assert_array_equal(result[a:b], original[a:b])
        report_path, = self.root.glob("*/edit-*/levels.json")
        report = json.loads(report_path.read_text())
        self.assertEqual(report["generation_settings"]["reference_context"], "both")
        merged, isolated = report["splices"]
        self.assertEqual(merged["mix"]["word_match"], "no_single_replacement")
        mix = isolated["mix"]
        self.assertEqual(mix["word_match"], "matched")
        np.testing.assert_allclose(mix["word_gain_per_channel"], [1 / 3], atol=1e-4)
        self.assertEqual(mix["crossfade_in_frames"], round(.02 * self.rate))
        self.assertEqual(mix["crossfade_out_frames"], round(.02 * self.rate))
        self.assertAlmostEqual(marks[1].output_start, 2.38)
        self.assertAlmostEqual(marks[1].output_end, 2.82)
        for key, samples in (("original", original), ("raw_render", raw), ("final", result)):
            region = samples[round(2.38 * self.rate):round(2.82 * self.rate)].astype(float) / 32768
            expected = 20 * np.log10(np.sqrt(np.mean(region ** 2)))
            self.assertAlmostEqual(isolated["levels_per_channel"][key]["rms_dbfs"][0], expected)

    def test_comparison_files_and_metadata_match_the_published_audio(self):
        (rate, output), spans = self.capture()
        runs = list(self.root.iterdir())
        self.assertEqual(len(runs), 1)
        captures = sorted(runs[0].glob("edit-*"))
        self.assertEqual(len(captures), 2)
        for i, (capture, span) in enumerate(zip(captures, spans)):
            report = json.loads((capture / "levels.json").read_text())
            self.assertEqual(report["sample_rate_hz"], rate)
            self.assertEqual(report["native_vocoder_sample_rate_hz"], self.vocoder_rate)
            self.assertEqual(report["generation_settings"]["num_steps"], self.request.num_steps)
            input_words = report["input_text"].split()
            self.assertEqual(input_words, [w["word"] for w in report["input_word_times_in_excerpt_seconds"]])
            self.assertLess(len(input_words), len(self.request.input_text.split()))
            self.assertIn(("word6", "word25")[i], input_words)
            self.assertIn(("seven", "pink")[i], report["output_text"].split())

            def bounds(interval):
                start = interval["start_frame"]
                end = interval["end_frame_exclusive"]
                self.assertAlmostEqual(interval["start_seconds"], start / rate)
                self.assertAlmostEqual(interval["end_seconds"], end / rate)
                return start, end

            a, b = bounds(report["input_excerpt_in_recording"])
            c, d = bounds(report["output_excerpt_in_recording"])
            growth = GROWTH_TOKENS * rate // TOKEN_RATE
            self.assertEqual(c - a, i * growth)
            self.assertEqual((d - c) - (b - a), growth)
            self.assertEqual(bounds(report["input_splice_in_recording"]),
                             (round(span.input_start * rate), round(span.input_end * rate)))
            self.assertEqual(bounds(report["output_splice_in_recording"]),
                             (round(span.output_start * rate), round(span.output_end * rate)))
            original, _ = sf.read(capture / "original.wav", always_2d=True)
            np.testing.assert_array_equal(original, self.source[a:b] / 32768)
            final, _ = sf.read(capture / "final.wav", dtype="int16", always_2d=True)
            np.testing.assert_array_equal(final, output[c:d])
            raw, _ = sf.read(capture / "raw-render.wav")
            self.assertEqual(raw.shape, (b - a + growth,))
            native_frames = round((b - a + growth) * self.vocoder_rate / rate)
            expected_raw = resample_poly(np.full(native_frames, 0.25), 2, 3)
            np.testing.assert_array_equal(raw, expected_raw.astype(np.float32))

            for name in ("original.wav", "raw-render.wav", "final.wav"):
                samples, file_rate = sf.read(capture / name, always_2d=True)
                self.assertEqual(rate, file_rate)
                file_info = report["files"][name]
                start, end = bounds(file_info["splice_in_file"])
                self.assertTrue(0 <= start < end <= len(samples))
                region = samples[start:end]
                for key, levels in (("rms_dbfs", np.sqrt(np.mean(region**2, axis=0))),
                                    ("peak_dbfs", np.max(np.abs(region), axis=0))):
                    recorded = file_info["splice_levels_per_channel"][key]
                    self.assertEqual(len(recorded), len(levels))
                    for actual, expected in zip(recorded, levels):
                        if expected == 0:
                            self.assertIsNone(actual)
                        else:
                            self.assertAlmostEqual(actual, 20 * np.log10(expected), places=5)
