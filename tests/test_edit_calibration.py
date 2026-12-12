import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from playdiffusion import InpaintInput, PlayDiffusion
from playdiffusion.edit_spans import EditSpan


class EditCalibrationTest(unittest.TestCase):
    rate = 16000

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "source.wav"
        self.engine = PlayDiffusion.__new__(PlayDiffusion)
        self.engine.frame_rate = 50
        self.engine.dynamic_word_buffer = 1
        self.engine.static_word_buffer = 5
        self.engine.break_spacing_time = 0.5

    def run_edit(self, words, boundaries, changes, spans, *, render_duration=None):
        """A mono vocoder gets the first word's level right and overdrives the rest."""
        frames = round(boundaries[-1] * self.rate)
        time = np.arange(frames) / self.rate
        voice = 2000 * np.sin(2 * np.pi * 200 * time)
        side = 60 * np.sin(2 * np.pi * 1100 * time)
        source = np.rint(np.stack((voice + side, voice - side), axis=1)).astype(np.int16)
        sf.write(self.path, source, self.rate)
        times = [
            {"word": word, "start": a, "end": b}
            for word, a, b in zip(words, boundaries, boundaries[1:])
        ]
        request = InpaintInput(
            audio=str(self.path), input_text=" ".join(words),
            output_text=" ".join(changes.get(w, w) for w in words), input_word_times=times,
            preserve_neighbor_words=False,
        )
        render_count = 0

        def render(excerpt, edit_spans=None, *, preserve_neighbor_words=False):
            nonlocal render_count
            render_count += 1
            # The entire short sentence fits in one context crop.
            self.assertEqual(sf.info(excerpt.audio).frames, frames)
            self.assertEqual(excerpt.input_text, request.input_text)
            if edit_spans is not None:
                edit_spans.extend(spans)
            shift = round((spans[-1].output_end - spans[-1].input_end) * self.rate)
            render_frames = frames + shift if render_duration is None else round(render_duration * self.rate)
            t = np.arange(render_frames) / self.rate
            synth = 4000 * np.sin(2 * np.pi * 200 * t)
            synth[:round(boundaries[1] * self.rate)] *= 0.5
            return self.rate, np.rint(synth).astype(np.int16)

        self.engine._inpaint_full = render
        (rate, output), marks = self.engine.inpaint_with_spans(request)
        self.assertEqual(render_count, 1)
        self.assertEqual(rate, self.rate)
        return source, output, marks

    def test_words_touching_fades_calibrate_regenerated_speech(self):
        # "that" is an atypical level match. The two other context words both
        # touch the regenerated region. Excluding them from calibration makes
        # the generated neighbours about 6 dB too loud.
        original, output, (mark,) = self.run_edit(
            "that we start singing all together".split(),
            [0, 0.22, 0.74, 1.10, 1.72, 1.86, 2.34], {"singing": "humming"},
            [EditSpan(0.74, 1.86, 0.74, 1.82)],
        )
        interior = slice(round(0.85 * self.rate), round(0.95 * self.rate))

        def rms(audio):
            return np.sqrt(np.mean(audio[interior].astype(float) ** 2))

        self.assertLess(abs(20 * np.log10(rms(output) / rms(original))), 0.7)
        # A shorter replacement shifts the post-edit source forward by 40 ms.
        shift = round((mark.output_end - mark.input_end) * self.rate)
        self.assertEqual(shift, -round(0.04 * self.rate))
        self.assertGreaterEqual(mark.input_start, 0.62)
        self.assertLessEqual(mark.input_end, 1.98)
        left = round(0.62 * self.rate)
        np.testing.assert_array_equal(output[:left], original[:left])
        right = round(1.98 * self.rate)
        np.testing.assert_array_equal(output[right + shift:], original[right:])

    def test_shared_context_keeps_original_audio_between_distinct_generation_spans(self):
        # Two changes share the same model input; the half-second stereo gap
        # between generated intervals has its own (already shifted) timeline.
        original, output, marks = self.run_edit(
            "zero one two three four five six seven eight".split(),
            [0, 0.2, 0.4, 0.6, 0.8, 1.3, 1.5, 1.7, 1.9, 2.1],
            {"two": "second", "six": "sixth"},
            [EditSpan(0.2, 0.8, 0.2, 0.92), EditSpan(1.3, 1.9, 1.42, 1.94)],
        )
        self.assertEqual(len(marks), 2)
        self.assertEqual(len(output) - len(original), round(0.04 * self.rate))
        a = round(0.94 * self.rate)
        b = round(1.16 * self.rate)
        shift = round(0.12 * self.rate)
        self.assertAlmostEqual(marks[0].output_end - marks[0].input_end, 0.12, delta=1 / self.rate)
        self.assertAlmostEqual(marks[1].output_start - marks[1].input_start, 0.12, delta=1 / self.rate)
        np.testing.assert_array_equal(output[a + shift:b + shift], original[a:b])

    def test_final_replacement_consumes_the_source_tail_past_the_last_token(self):
        # The codec emitted 49 input tokens at 50 Hz from a 1.00 s source.
        # The final 20 ms of the superseded word has no generated counterpart.
        source, output, (mark,) = self.run_edit(
            "we go now".split(), [0, 0.26, 0.54, 1.00], {"now": "soon"},
            [EditSpan(0.26, 0.98, 0.26, 0.82)], render_duration=0.82,
        )
        tail = round(0.02 * self.rate)
        self.assertFalse(np.array_equal(output[-tail:], source[-tail:]))
        self.assertEqual(len(output), round(0.82 * self.rate))
        self.assertEqual(mark.input_end, 1.00)
        self.assertEqual(mark.output_end, 0.82)

    def test_terminal_insertion_appends_after_the_partial_source_frame(self):
        source, output, (mark,) = self.run_edit(
            "we go now".split(), [0, 0.26, 0.54, 1.00], {"now": "now please"},
            [EditSpan(0.98, 0.98, 0.98, 1.18)], render_duration=1.18,
        )
        np.testing.assert_array_equal(output[:len(source)], source)
        addition = output[len(source):]
        self.assertEqual(len(addition), round(0.20 * self.rate))
        self.assertGreater(np.std(addition[-self.rate // 10:]), 500)
        self.assertEqual(mark.input_start, 1.00)
        self.assertEqual(mark.input_end, 1.00)
        self.assertEqual(mark.output_end, 1.20)


if __name__ == "__main__":
    unittest.main()
