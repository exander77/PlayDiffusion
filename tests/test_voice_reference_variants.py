import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from playdiffusion.voice_reference_variants import reference_variants


class ReferenceVariantTests(unittest.TestCase):
    rate = 16000

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = self.root / "source.wav"

    def tone(self, seconds, hz=220):
        t = np.arange(round(seconds * self.rate)) / self.rate
        return (.18 * np.cos(2 * np.pi * hz * t)).astype("float32")

    def silence(self, seconds):
        return np.zeros(round(seconds * self.rate), "float32")

    def excerpts(self, audio, count=2):
        sf.write(self.source, audio, self.rate, subtype="FLOAT")
        before = self.source.read_bytes()
        choices = reference_variants(self.source, self.root, count)
        self.assertEqual(self.source.read_bytes(), before)
        self.assertLessEqual(len(choices), count)
        self.assertEqual(len(set(label for _, label in choices)), len(choices))
        clips = []
        for path, label in choices:
            self.assertEqual(Path(path).parent, self.root)
            self.assertNotIn(str(self.root), label)
            clip, rate = sf.read(path, dtype="float32")
            self.assertEqual(rate, self.rate)
            self.assertEqual(clip.shape[1:], audio.shape[1:])
            self.assertGreaterEqual(len(clip), rate)
            self.assertLessEqual(len(clip), 10 * rate)
            self.assertLess(len(clip), len(audio))
            clips.append(clip)
        return clips

    def test_quiet_boundaries_keep_stereo_speech_and_avoid_clipped_section(self):
        first, second = self.tone(2.1), self.tone(2, 340)
        mono = np.concatenate((self.silence(.24), first, self.silence(.3), np.sign(self.tone(1)),
                               self.silence(.32), second, self.silence(.28)))
        stereo = np.column_stack((mono, .6 * mono))
        clips = self.excerpts(stereo)
        self.assertEqual(len(clips), 2)
        for clip, speech in zip(sorted(clips, key=len, reverse=True), (first, second)):
            self.assertTrue(np.all(clip[[0, -1]] == 0))
            active = np.flatnonzero(abs(clip[:, 0]) > .01)
            expected = np.column_stack((speech, .6 * speech))
            np.testing.assert_array_equal(clip[active[0]:active[-1] + 1], expected)

    def test_best_excerpt_is_stable_across_requested_counts(self):
        for duration in (5.48, 9.265, 30):
            with self.subTest(duration=duration):
                samples = self.tone(duration)
                first, second = self.excerpts(samples)
                self.assertFalse(np.array_equal(first, second))
                only, = self.excerpts(samples, 1)
                np.testing.assert_array_equal(first, only)

    def test_overlapping_silence_cannot_turn_one_phrase_into_two_choices(self):
        samples = np.concatenate((self.silence(1), self.tone(1.2), self.silence(3)))
        self.assertEqual(len(self.excerpts(samples)), 1)

    def test_skip_short_silent_or_fully_clipped_references(self):
        for audio in (self.tone(1.2), self.silence(4), np.sign(self.tone(6))):
            self.assertEqual(self.excerpts(audio), [])
        self.assertEqual(self.excerpts(self.tone(5), 0), [])
