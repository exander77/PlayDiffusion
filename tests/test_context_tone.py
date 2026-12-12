import unittest

import numpy as np

from playdiffusion.context_tone import match_context_tone


class ContextToneTest(unittest.TestCase):
    def test_matched_context_reduces_color_difference_at_new_word(self):
        rate = 16000
        t = np.arange(rate * 3) / rate
        low = 1200 * np.sin(2 * np.pi * 370 * t)
        high = 1200 * np.sin(2 * np.pi * 2650 * t)
        source = (low + high)[:, None]
        render = 0.6 * low + 1.6 * high
        words = [{"start": s + 0.1, "end": s + 0.9} for s in range(3)]
        matched = match_context_tone(source, render, words, rate, 2 * rate, rate)
        def tilt(signal):
            spectrum = np.abs(np.fft.rfft(signal[rate:2 * rate]))
            return 20 * np.log10(spectrum[2650] / spectrum[370])
        self.assertEqual(len(matched), len(render))
        self.assertLess(abs(tilt(matched)), abs(tilt(render)) / 2)

        # A single comparison word cannot establish a recurring difference.
        np.testing.assert_array_equal(match_context_tone(source, render, words[:1], rate, 2 * rate, rate), render)
