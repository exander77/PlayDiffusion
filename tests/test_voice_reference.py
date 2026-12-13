import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from playdiffusion.voice_reference import prepare_reference


class VoiceReferenceTests(unittest.TestCase):
    rate = 24000

    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = root / "reference.wav"
        self.destination = root / "prepared.wav"

    def tone(self, seconds, hz=200):
        clock = np.arange(round(seconds * self.rate)) / self.rate
        return (.18 * np.cos(2 * np.pi * hz * clock)).astype("float32")

    def silence(self, seconds):
        return np.zeros(round(seconds * self.rate), dtype="float32")

    def prepare(self, samples, **kwargs):
        sf.write(self.source, samples, self.rate, subtype="FLOAT")
        before = self.source.read_bytes()
        path = prepare_reference(self.source, self.destination, **kwargs)
        self.assertEqual(self.source.read_bytes(), before)
        result, rate = sf.read(path, dtype="float32")
        self.assertEqual(rate, self.rate)
        self.assertEqual(result.shape[1:], samples.shape[1:])
        return result

    def test_quiet_edges_and_long_gaps_shrink_without_changing_stereo_speech(self):
        first, second = self.tone(.7), self.tone(.8, 320)
        quiet = np.random.default_rng(42).normal(0, .00003, self.rate).astype("float32")
        mono = np.concatenate((quiet, first, quiet, quiet, second, quiet))
        stereo = np.column_stack((mono, .4 * mono))
        result = self.prepare(stereo)

        # Both tones start and end above the noise threshold.
        active = np.flatnonzero(abs(result[:, 0]) > .01)
        start, end = active[0], active[-1] + 1
        self.assertLess(start, .25 * self.rate)
        self.assertLess(len(result) - end, .25 * self.rate)
        gap = end - len(second) - start - len(first)
        self.assertAlmostEqual(gap / self.rate, .2, delta=.05)
        np.testing.assert_array_equal(result[start:start + len(first)],
                                      stereo[self.rate:self.rate + len(first)])
        np.testing.assert_array_equal(result[end - len(second):end],
                                      stereo[-self.rate - len(second):-self.rate])

    def test_short_pause_and_soft_speech_are_untouched(self):
        samples = np.concatenate((self.tone(.8), self.silence(.15), .08 * self.tone(.7, 300)))
        np.testing.assert_array_equal(self.prepare(samples), samples)

    def test_source_reference_stays_inside_selected_range(self):
        outside = self.tone(.5, 800)
        speech = self.tone(1.5)
        samples = np.concatenate((outside, self.silence(1), speech, self.silence(1), outside))
        result = self.prepare(samples, interval=(.5, 4))
        active = np.flatnonzero(abs(result) > .01)
        np.testing.assert_array_equal(result[active[0]:active[-1] + 1], speech)
        self.assertLess(len(result), 2 * self.rate)

    def test_remove_silence_before_applying_the_model_duration_limit(self):
        speech = self.tone(3)
        result = self.prepare(np.concatenate((self.silence(4), speech)), limit=2)
        self.assertEqual(len(result), 2 * self.rate)
        start = np.flatnonzero(abs(result) > .01)[0]
        self.assertLess(start, .25 * self.rate)
        np.testing.assert_array_equal(result[start:], speech[:len(result) - start])

    def test_disabled_retains_original_gaps_and_applies_limit_from_selection_start(self):
        samples = np.concatenate((self.tone(.5, 400), self.silence(1), self.tone(2)))
        result = self.prepare(samples, interval=(.5, 3.5), limit=2, skip_silence=False)
        np.testing.assert_array_equal(result, samples[self.rate // 2:5 * self.rate // 2])
        np.testing.assert_array_equal(self.prepare(samples, skip_silence=False), samples)

    def test_brief_speech_keeps_a_full_second_if_available(self):
        speech = self.tone(.25)
        result = self.prepare(np.concatenate((self.silence(2), speech, self.silence(2))))
        self.assertGreaterEqual(len(result), self.rate)
        active = np.flatnonzero(abs(result) > .01)
        np.testing.assert_array_equal(result[active[0]:active[-1] + 1], speech)

    def test_silence_cannot_borrow_audio_outside_the_selected_reference(self):
        samples = np.concatenate((self.tone(1), self.silence(2), self.tone(1)))
        sf.write(self.source, samples, self.rate, subtype="FLOAT")
        with self.assertRaises(ValueError):
            prepare_reference(self.source, self.destination, interval=(1, 3))
