import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import soundfile as sf
from mock_token_render import GROWTH_TOKENS, TOKEN_RATE, report_token_span

from playdiffusion import InpaintInput, PlayDiffusion
from playdiffusion.utils.audio_utils import Timer


class LocalInpaintTest(unittest.TestCase):
    source_rate = 16000
    model_rate = 24000
    source_growth = GROWTH_TOKENS * source_rate // TOKEN_RATE

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / "recording.wav"
        self.words = [f"word{i}" for i in range(50)]
        times = [
            {"word": word, "start": i + 0.1, "end": i + 0.8}
            for i, word in enumerate(self.words)
        ]
        rng = np.random.default_rng(42)
        self.source = rng.integers(-3000, 3000, (len(times) * self.source_rate, 2), dtype=np.int16)
        sf.write(path, self.source, self.source_rate)
        self.request = InpaintInput(audio=str(path), input_text=" ".join(self.words),
                                    output_text=" ".join(self.words), input_word_times=times,
                                    preserve_neighbor_words=False)
        self.engine = PlayDiffusion.__new__(PlayDiffusion)
        self.engine.frame_rate = 50
        self.engine.dynamic_word_buffer = 1
        self.engine.static_word_buffer = 5
        self.engine.break_spacing_time = 0.5
        self.engine.timer = Timer()
        self.engine._inpaint_full = Mock(side_effect=self.render_excerpt)

    def render_excerpt(self, request, edit_spans, *, preserve_neighbor_words=False):
        # Emulate a mono vocoder returning a different sample rate. The known
        # duration change lets us check the positions of unedited samples.
        info = sf.info(request.audio)
        self.assertEqual(info.channels, 1)
        self.assertEqual(info.samplerate, self.source_rate)
        self.assertLess(info.frames, len(self.source) // 2)
        self.assertNotEqual(request.input_text, request.output_text)
        self.assertEqual(request.num_steps, self.request.num_steps)
        self.assertGreaterEqual(request.input_word_times[0]["start"], 0)
        self.assertLessEqual(request.input_word_times[-1]["end"], info.duration + 1 / self.source_rate)
        growth = GROWTH_TOKENS
        if len(request.output_text.split()) < len(request.input_text.split()):
            growth = -growth
        report_token_span(request, edit_spans, growth)
        frames = round(info.duration * self.model_rate) + growth * self.model_rate // TOKEN_RATE
        return self.model_rate, np.full(frames, 12000, dtype=np.int16)

    def run_edit(self, edited_words):
        request = self.request.model_copy(update={"output_text": " ".join(edited_words)})
        rate, samples = self.engine.inpaint(request)
        self.assertEqual(rate, self.source_rate)
        self.assertEqual(samples.shape[1], self.source.shape[1])
        return samples

    def test_two_distant_edits_preserve_middle_and_shift_tail(self):
        words = self.words.copy()
        words[10] = "first"
        words[38] = "second"
        samples = self.run_edit(words)
        self.assertEqual(self.engine._inpaint_full.call_count, 2)
        rate = self.source_rate
        shift = self.source_growth
        self.assertEqual(len(samples), len(self.source) + 2 * shift)
        np.testing.assert_array_equal(samples[:rate], self.source[:rate])
        np.testing.assert_array_equal(samples[24 * rate + shift:25 * rate + shift],
                                      self.source[24 * rate:25 * rate])
        np.testing.assert_array_equal(samples[-rate:], self.source[-rate:])
        for i, prior_shift in ((10, 0), (38, shift)):
            self.assertGreater(samples[i * rate + rate // 2 + prior_shift, 0], 10000)

    def test_nearby_changes_render_one_context(self):
        words = self.words.copy()
        words[20:23] = ["first", self.words[21], "second"]
        samples = self.run_edit(words)
        self.engine._inpaint_full.assert_called_once()
        self.assertEqual(len(samples), len(self.source) + self.source_growth)

    def test_waveform_marks_follow_each_splice_on_both_timelines(self):
        edited = self.words.copy()
        edited[10], edited[38] = "first", "second"
        request = self.request.model_copy(update={"output_text": " ".join(edited)})
        (rate, samples), marks = self.engine.inpaint_with_spans(request)
        self.assertEqual(len(marks), 2)
        input_cursor = output_cursor = 0
        for mark in marks:
            a, b = round(rate * mark.input_start), round(rate * mark.input_end)
            c, d = round(rate * mark.output_start), round(rate * mark.output_end)
            np.testing.assert_array_equal(self.source[input_cursor:a], samples[output_cursor:c])
            self.assertEqual((d - c) - (b - a), self.source_growth)
            input_cursor, output_cursor = b, d
        np.testing.assert_array_equal(self.source[input_cursor:], samples[output_cursor:])

    def test_insertion_at_start_and_deletion_at_end(self):
        samples = self.run_edit(["inserted", *self.words[:-1]])
        self.assertEqual(self.engine._inpaint_full.call_count, 2)
        calls = self.engine._inpaint_full.call_args_list
        self.assertIn("inserted", calls[0].args[0].output_text.split())
        self.assertNotIn(self.words[-1], calls[1].args[0].output_text.split())
        self.assertEqual(len(samples), len(self.source))
        start = 25 * self.source_rate
        shift = self.source_growth
        np.testing.assert_array_equal(samples[start + shift:start + shift + 64],
                                      self.source[start:start + 64])

    def test_unchanged_transcript_skips_synthesis(self):
        samples = self.run_edit(self.words)
        self.engine._inpaint_full.assert_not_called()
        np.testing.assert_array_equal(samples, self.source)

    def test_shorter_replacement_in_mono_recording(self):
        mono = np.zeros(len(self.source), dtype=np.int16)
        sf.write(self.request.audio, mono, self.source_rate)
        words = self.words.copy()
        del words[24]
        request = self.request.model_copy(update={"output_text": " ".join(words)})
        rate, samples = self.engine.inpaint(request)
        self.assertEqual(rate, self.source_rate)
        self.assertEqual(samples.shape, (len(mono) - self.source_growth,))
        np.testing.assert_array_equal(samples[-rate:], mono[-rate:])
        # A hard splice from silence to the simulated vocoder output would
        # produce an abrupt jump of about 12000 PCM counts at either seam.
        self.assertGreater(samples.max(), 11000)
        self.assertLess(np.abs(np.diff(samples.astype(np.int32))).max(), 1000)

    def test_legacy_switch_uses_original_request(self):
        self.engine._inpaint_full = Mock(return_value=(24000, np.array([4], dtype=np.int16)))
        request = self.request.model_copy(update={"local_edit": False, "output_text": "changed"})
        self.engine.inpaint(request)
        self.engine._inpaint_full.assert_called_once_with(request)

    def test_missing_timestamps_use_original_request(self):
        self.engine._inpaint_full = Mock(return_value=(24000, np.array([4], dtype=np.int16)))
        request = self.request.model_copy(update={"input_word_times": [], "output_text": "changed"})
        self.engine.inpaint(request)
        self.engine._inpaint_full.assert_called_once_with(request)


if __name__ == "__main__":
    unittest.main()
