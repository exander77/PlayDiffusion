import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from playdiffusion import InpaintInput, PlayDiffusion
from playdiffusion.edit_spans import EditSpan


class SubstitutionCrossfadeTest(unittest.TestCase):
    rate = 16000
    word = EditSpan(.4, .8, .4, .74)

    def tone(self, seconds, frequency, amplitude):
        t = np.arange(round(seconds * self.rate)) / self.rate
        return np.rint(amplitude * np.sin(2 * np.pi * frequency * t)).astype(np.int16)

    def edit(self, left_frequency=500, right_frequency=500, amplitude=4000, preserve=True):
        neighbor = self.tone(.4, 200, amplitude)
        original = np.concatenate((neighbor, self.tone(.4, 300, 4000), neighbor))
        # Two recording channels with different levels exercise the linked gain.
        stereo = np.rint(original[:, None] * [0.8, 1.0]).astype(np.int16)
        raw = np.concatenate((self.tone(.4, left_frequency, amplitude), self.tone(.34, 400, 4000),
                              self.tone(.4, right_frequency, amplitude)))
        times = [dict(word=w, start=a, end=b) for w, a, b in (
            ("say", 0, .4), ("this", .4, .8), ("again", .8, 1.2))]

        def render(excerpt, edit_spans, *, preserve_neighbor_words):
            self.assertEqual(preserve_neighbor_words, preserve)
            edit_spans.append(self.word)
            return self.rate, raw

        engine = PlayDiffusion.__new__(PlayDiffusion)
        engine.frame_rate = 50
        engine.static_word_buffer = 5
        engine.dynamic_word_buffer = 1
        engine._inpaint_full = render
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "recording.wav"
            sf.write(path, stereo, self.rate)
            request = InpaintInput(audio=str(path), input_text="say this again", output_text="say that again",
                                   input_word_times=times, preserve_neighbor_words=preserve)
            (_, output), (mark,) = engine.inpaint_with_spans(request)
        a, b, c, d = [round(t * self.rate) for t in (mark.input_start, mark.input_end,
                                                      mark.output_start, mark.output_end)]
        np.testing.assert_array_equal(output[:c], stereo[:a])
        np.testing.assert_array_equal(output[d:], stereo[b:])
        return mark, output

    def assert_margins(self, mark, left, right):
        for actual, expected in ((mark.input_start, self.word.input_start - left),
                                 (mark.input_end, self.word.input_end + right),
                                 (mark.output_start, self.word.output_start - left),
                                 (mark.output_end, self.word.output_end + right)):
            self.assertAlmostEqual(actual, expected, delta=.5 / self.rate)

    def test_unrelated_neighbor_waveforms_keep_level_at_both_joins(self):
        mark, output = self.edit()
        self.assert_margins(mark, .02, .02)
        for start in (self.word.output_start - .015, self.word.output_end + .005):
            center = output[round(start * self.rate):round((start + .01) * self.rate)]
            reference = (4000 / np.sqrt(2)) * np.array([.8, 1.0])
            error_db = 10 * np.log10(np.mean(center.astype(float) ** 2, axis=0) / reference ** 2)
            np.testing.assert_allclose(error_db, [0, 0], atol=1)

    def test_coherent_neighbor_keeps_its_long_fade_and_level(self):
        mark, output = self.edit(left_frequency=200)
        self.assert_margins(mark, .06, .02)
        end = round(self.word.output_start * self.rate)
        source = self.tone(.4, 200, 4000)
        fade = round(.06 * self.rate)
        np.testing.assert_allclose(output[end - fade:end, 1], source[-fade:], atol=2)

    def test_strong_overlapping_waves_avoid_flat_topped_peaks(self):
        mark, output = self.edit(amplitude=32000)
        for start, end in ((mark.output_start, self.word.output_start),
                           (self.word.output_end, mark.output_end)):
            fade = output[round(start * self.rate):round(end * self.rate), 1].astype(float)
            # Hard clipping this pair at an equal-power join produces dozens
            # of full-scale samples in each fade, including adjacent samples.
            saturated = np.abs(fade) >= 32767
            self.assertFalse(np.any(saturated[:-1] & saturated[1:]))

    def test_quiet_or_buffered_neighbors_keep_existing_fades(self):
        for options in (dict(amplitude=5), dict(preserve=False)):
            with self.subTest(**options):
                mark, _ = self.edit(**options)
                self.assert_margins(mark, .06, .06)


if __name__ == "__main__":
    unittest.main()
