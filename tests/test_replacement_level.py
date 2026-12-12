import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from playdiffusion import InpaintInput, PlayDiffusion
from playdiffusion.edit_spans import EditSpan


class ReplacementLevelTest(unittest.TestCase):
    rate = 16000

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "recording.wav"
        self.engine = PlayDiffusion.__new__(PlayDiffusion)
        self.engine.frame_rate = 50
        self.engine.static_word_buffer = 5
        self.engine.dynamic_word_buffer = 1
        self.engine.break_spacing_time = .5
        self.frame = np.rint(2000 * np.sin(2 * np.pi * 200 * np.arange(self.rate // 50) / self.rate))

    def word(self, accent=1, frames=50):
        # A sustained accent covers one fifth of the word. The typical voiced
        # frame has the same level with and without the accent.
        envelope = np.ones(frames)
        envelope[frames // 5:2 * frames // 5] = accent
        return (envelope[:, None] * self.frame).ravel()

    def render(self, original, generated, words, output_text, spans):
        stereo = np.rint(original[:, None] * [0.8, 1.0]).astype(np.int16)
        sf.write(self.path, stereo, self.rate)
        request = InpaintInput(audio=str(self.path), input_text=" ".join(w["word"] for w in words),
                               output_text=output_text, input_word_times=words)

        def vocoder(excerpt, edit_spans, *, preserve_neighbor_words):
            self.assertEqual(excerpt.input_text, request.input_text)
            edit_spans.extend(spans)
            return self.rate, generated.astype(np.int16)

        self.engine._inpaint_full = vocoder
        (_, output), marks = self.engine.inpaint_with_spans(request)
        self.assertEqual(len(marks), len(spans))
        old_end = new_end = 0
        for mark in marks:
            a, b = [round(x * self.rate) for x in (mark.input_start, mark.input_end)]
            c, d = [round(x * self.rate) for x in (mark.output_start, mark.output_end)]
            np.testing.assert_array_equal(output[new_end:c], stereo[old_end:a])
            old_end, new_end = b, d
        np.testing.assert_array_equal(output[new_end:], stereo[old_end:])
        return stereo, output

    def mix(self, original_word, generated_word, room=()):
        context = self.word(frames=20)
        original = np.concatenate((context, room, original_word, context))
        generated = np.concatenate((context, room, generated_word, context))
        i = len(context) + len(room)
        start = i / self.rate
        end = start + len(original_word) / self.rate
        generated_end = start + len(generated_word) / self.rate
        times = [dict(word="say", start=0, end=len(context) / self.rate), dict(word="softly", start=start, end=end),
                 dict(word="again", start=end, end=len(original) / self.rate)]
        span = EditSpan(start, end, start, generated_end)
        stereo, output = self.render(original, generated, times, "say slowly again", [span])
        return stereo[i:i + len(original_word)], output[i:i + len(generated_word)]

    @staticmethod
    def rms(audio):
        return np.sqrt(np.mean(np.asarray(audio, dtype=np.float64) ** 2, axis=0))

    def test_corrects_quieter_and_louder_words_with_different_stress_patterns(self):
        # Different word lengths ensure the matcher uses energy per unit of
        # active speech. Total accumulated energy also depends on duration.
        for source_accent, generated_accent in ((3, 1), (1, 3)):
            with self.subTest(source_accent=source_accent):
                source, mixed = self.mix(self.word(source_accent), self.word(generated_accent, frames=40))
                error_db = 20 * np.log10(self.rms(mixed) / self.rms(source))
                self.assertLess(float(np.max(np.abs(error_db))), 1.35)

    def test_matched_word_needs_no_gain_change(self):
        source, mixed = self.mix(self.word(2), self.word(2, frames=40))
        np.testing.assert_allclose(self.rms(mixed), self.rms(source), rtol=.02)

    def test_isolated_plosive_does_not_reduce_the_rest_of_a_matched_word(self):
        generated = self.word()
        middle = len(generated) // 2
        generated[middle:middle + len(self.frame)] *= 8
        source, mixed = self.mix(self.word(), generated)
        np.testing.assert_allclose(self.rms(mixed[:middle]), self.rms(source[:middle]), rtol=.03)

    def test_two_words_in_one_render_need_opposite_gain_adjustments(self):
        context = self.word(frames=20)
        first = self.word(3)
        second = self.word()
        original = np.concatenate((context, first, context, second, context))
        generated = np.concatenate((context, self.word(frames=40), context, self.word(3), context))
        words = "say softly then softly again".split()
        boundaries = [0, .4, 1.4, 1.8, 2.8, 3.2]
        times = [dict(word=w, start=a, end=b) for w, a, b in zip(words, boundaries, boundaries[1:])]
        spans = [EditSpan(.4, 1.4, .4, 1.2), EditSpan(1.8, 2.8, 1.6, 2.6)]
        stereo, output = self.render(original, generated, times, "say slowly then quietly again", spans)
        for span in spans:
            source = stereo[round(span.input_start * self.rate):round(span.input_end * self.rate)]
            mixed = output[round(span.output_start * self.rate):round(span.output_end * self.rate)]
            error_db = 20 * np.log10(self.rms(mixed) / self.rms(source))
            self.assertLess(float(np.max(np.abs(error_db))), 1.35)
        np.testing.assert_array_equal(output[round(1.3*self.rate):round(1.5*self.rate)],
                                      stereo[round(1.5*self.rate):round(1.7*self.rate)])

    def test_near_silent_render_does_not_amplify_the_noise_floor(self):
        rng = np.random.default_rng(42)
        noise = rng.normal(0, 5, size=self.rate)
        _, mixed = self.mix(self.word(3), noise)
        self.assertLess(float(max(self.rms(mixed))), 7)

    def test_noise_at_the_level_of_a_recorded_pause_receives_no_residual_boost(self):
        rng = np.random.default_rng(42)
        grain = np.rint(rng.normal(0, 100, size=self.rate // 50))
        room = np.tile(grain, 20)
        raw = np.tile(grain, 50)
        source = raw.copy()
        source[len(raw) // 5:2 * len(raw) // 5] *= 3
        _, mixed = self.mix(source, raw, room=room)
        np.testing.assert_allclose(self.rms(mixed[:, 1]), self.rms(raw), rtol=.08)

    def test_three_voiced_frames_do_not_set_an_additional_gain(self):
        raw = np.tile(self.frame, 3)
        source = raw.copy()
        source[-len(self.frame):] *= 3
        _, mixed = self.mix(source, raw)
        np.testing.assert_allclose(self.rms(mixed[:, 1]), self.rms(raw), rtol=.05)

    def test_upward_correction_leaves_headroom_for_isolated_peaks(self):
        generated = self.word()
        # Two adjacent, distinct transient samples cannot both survive as
        # full-scale PCM if a positive gain is applied and then hard clipped.
        n = len(generated) // 2
        generated[n:n + 2] = [31000, 30000]
        _, mixed = self.mix(self.word(3), generated)
        first, second = mixed[n:n + 2, 1].astype(float)
        self.assertGreater(second, 20000)
        self.assertGreater(first, second + 100)


if __name__ == "__main__":
    unittest.main()
