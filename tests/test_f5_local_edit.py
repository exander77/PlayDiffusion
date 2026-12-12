import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from playdiffusion import InpaintInput, PlayDiffusion
from playdiffusion.edit_spans import EditSpan
from playdiffusion.local_inpaint import inpaint_f5_with_spans


class F5LocalEditTests(unittest.TestCase):
    rate = 22050

    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = self.directory / "source.wav"
        self.words = [f"word{i}" for i in range(40)]
        times = [dict(word=w, start=i + 0.1, end=i + 0.7) for i, w in enumerate(self.words)]
        self.words[18] = "I’m"
        times[18]["word"] = "i'm"
        self.words[19] = "dungeons"
        times[19]["word"] = "dungeons"
        clock = np.arange(40 * self.rate) / self.rate
        self.source = np.rint(4000 * np.column_stack((np.sin(clock * 1500), np.sin(clock * 1530)))).astype(np.int16)
        sf.write(path, self.source, self.rate)
        text = " ".join(self.words)
        self.request = InpaintInput(audio=str(path), input_text=text, output_text=text,
                                    input_word_times=times, inpaint_backend="f5-tts")
        self.masks = []
        self.prompts = []
        self.adapter = self.enterContext(patch("playdiffusion.f5_inpainter.render_f5", side_effect=self.render))

    def render(self, path, text, masks, *, device, steps):
        audio, rate = sf.read(path)
        self.assertEqual(audio.ndim, 1)
        self.assertLessEqual(len(audio) / rate, 16)
        self.prompts.append(text.split())
        self.masks.append(masks)
        # A cropped, mono 24 kHz vocoder with a different waveform and grid
        # exercises stereo mixing, timebase conversion, and both fades.
        n = round(len(audio) * 24000 / rate)
        generated = np.rint(5000 * np.sin(np.arange(n) * .17)).astype(np.int16)
        return 24000, generated, masks

    def check_pcm(self, output, marks):
        self.assertEqual(output.shape, self.source.shape)
        last = 0
        for mark in marks:
            self.assertEqual(mark.input_start, mark.output_start)
            self.assertEqual(mark.input_end, mark.output_end)
            a, b = [round(t * self.rate) for t in (mark.input_start, mark.input_end)]
            self.assertGreaterEqual(a, last)
            self.assertTrue(np.any(output[a:b] != self.source[a:b]))
            np.testing.assert_array_equal(output[last:a], self.source[last:a])
            last = b
        np.testing.assert_array_equal(output[last:], self.source[last:])

    def test_explicit_same_text_range_preserves_stereo_and_diagnostic_coordinates(self):
        dst = self.directory / "captures"
        self.enterContext(patch.dict(os.environ, PLAYDIFFUSION_DIAGNOSTICS_DIR=str(dst)))
        request = self.request.model_copy(update={"regenerate_word_range": (19, 20), "audio_diagnostics": True})
        (rate, output), marks = inpaint_f5_with_spans(request)
        self.assertEqual(rate, self.rate)
        self.assertEqual(len(marks), 1)
        self.check_pcm(output, marks)
        self.assertIn("I’m", self.prompts[0])
        report_path, = dst.glob("*/edit-*/levels.json")
        report = json.loads(report_path.read_text())
        detail, = report["splices"]
        origin = report["input_excerpt_in_recording"]["start_seconds"]
        self.assertAlmostEqual(origin + detail["regenerated_in_original"]["start_seconds"], 19.1, places=4)
        self.assertAlmostEqual(origin + detail["regenerated_in_original"]["end_seconds"], 19.7, places=4)
        self.assertEqual(report["input_text"], report["output_text"])
        self.assertEqual(report["generation_settings"]["inpaint_backend"], "f5-tts")
        self.assertEqual(report["requested_words_in_recording"], {"start_index": 19, "end_index_exclusive": 20})
        clip = report["output_excerpt_in_recording"]
        final, _ = sf.read(report_path.with_name("final.wav"), dtype="int16")
        np.testing.assert_array_equal(final, output[clip["start_frame"]:clip["end_frame_exclusive"]])

    def test_buffered_masks_include_time_adjacent_words_and_respect_long_gaps(self):
        times = [dict(w) for w in self.request.input_word_times]
        # Leave a longer pause after the selected word.
        times[20]["start"] = 20.5
        request = self.request.model_copy(update={"regenerate_word_range": (19, 20), "input_word_times": times,
                                                  "preserve_neighbor_words": False})
        (_, output), marks = inpaint_f5_with_spans(request)
        self.assertAlmostEqual(marks[0].input_start, 18.1, delta=.061)
        self.assertAlmostEqual(marks[0].input_end, 19.7, delta=.061)
        self.check_pcm(output, marks)

    def test_short_clip_reserves_spoken_reference_in_buffered_mode(self):
        words = self.words[18:21]
        times = self.request.input_word_times[18:21]
        text = " ".join(words)
        request = self.request.model_copy(update={
            "input_text": text, "output_text": text, "input_word_times": times,
            "regenerate_word_range": (1, 2), "preserve_neighbor_words": False,
        })
        (_, output), marks = inpaint_f5_with_spans(request)
        self.assertAlmostEqual(marks[0].input_start, 19.1, delta=.061)
        self.assertAlmostEqual(marks[0].input_end, 20.7, delta=.061)
        self.check_pcm(output, marks)
        with self.assertRaisesRegex(ValueError, "unselected reference word"):
            inpaint_f5_with_spans(request.model_copy(update={"regenerate_word_range": (0, 3)}))
        self.adapter.assert_called_once()

    def test_unequal_word_counts_and_multiple_local_crops(self):
        target = self.words.copy()
        target[19] = "jin"
        target[21] = "déjà vu"
        target[37] = "another"
        request = self.request.model_copy(update={"output_text": " ".join(target)})
        engine = PlayDiffusion.__new__(PlayDiffusion)
        engine.device = "cpu"
        (_, output), marks = engine.inpaint_with_spans(request)
        self.assertEqual(self.adapter.call_count, 2)
        self.assertEqual([len(m) for m in self.masks], [2, 1])
        self.assertIn("déjà", self.prompts[0])
        self.assertIn("vu", self.prompts[0])
        self.assertEqual(len(marks), 3)
        self.check_pcm(output, marks)

    def test_dense_chain_of_edits_stays_local(self):
        target = self.words.copy()
        changed = list(range(3, 38, 4))
        for i in changed:
            target[i] = f"new{i}"
        request = self.request.model_copy(update={"output_text": " ".join(target)})
        (_, output), marks = inpaint_f5_with_spans(request)
        self.assertGreater(len(self.prompts), 1)
        self.assertEqual(len(marks), len(changed))
        self.assertEqual([w for prompt in self.prompts for w in prompt if w.startswith("new")], [target[i] for i in changed])
        self.check_pcm(output, marks)

    def test_wider_masks_sharing_a_word_form_one_splice(self):
        target = self.words.copy()
        target[17], target[19] = "one", "two"
        request = self.request.model_copy(update={"output_text": " ".join(target), "preserve_neighbor_words": False})
        (_, output), marks = inpaint_f5_with_spans(request)
        self.assertEqual(len(self.masks), 1)
        self.assertEqual(len(self.masks[0]), 1)
        self.assertEqual(len(marks), 1)
        self.assertAlmostEqual(marks[0].input_start, 16.1, delta=.061)
        self.assertAlmostEqual(marks[0].input_end, 20.7, delta=.061)
        self.check_pcm(output, marks)

    def test_rejects_ambiguous_or_unaligned_edits_without_model_fallback(self):
        engine = PlayDiffusion.__new__(PlayDiffusion)
        engine.device = "cpu"
        for updates, message in (
            ({"regenerate_word_range": (25, 41)}, "word range"),
            ({"regenerate_word_range": (8, 8)}, "word range"),
            ({"regenerate_word_range": (19, 20), "output_text": self.request.output_text + " also"},
             "insertions and deletions"),
            ({"regenerate_word_range": (19, 20), "input_word_times": []}, "timestamps"),
            ({"local_edit": False}, "local edits"),
            ({"output_text": self.request.output_text + " also"}, "insertions and deletions"),
            ({"output_text": " ".join(self.words[:-1])}, "insertions and deletions"),
        ):
            with self.subTest(updates=updates), self.assertRaisesRegex(ValueError, message):
                engine.inpaint(self.request.model_copy(update=updates))
        self.adapter.assert_not_called()
        (_, output), marks = engine.inpaint_with_spans(self.request)
        self.assertEqual(marks, [])
        np.testing.assert_array_equal(output, self.source)

    def test_invalid_render_timeline_is_rejected(self):
        def incorrect_render(*args, **kwargs):
            rate, audio, masks = self.render(*args, **kwargs)
            span, = masks
            return rate, audio, [EditSpan(span.input_start, span.input_end, span.output_start, span.output_end - .1)]

        self.adapter.side_effect = incorrect_render
        request = self.request.model_copy(update={"regenerate_word_range": (19, 20)})
        with self.assertRaisesRegex(ValueError, "boundaries"):
            inpaint_f5_with_spans(request)
