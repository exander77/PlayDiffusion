import json
import unittest
from unittest.mock import Mock

import numpy as np

from playdiffusion.voice_ranking import TakePlan, pick_take


class VoiceRankingTests(unittest.TestCase):
    rate = 16000
    block = 320

    def setUp(self):
        self.source = np.full((10 * self.block, 2), .04, dtype=np.float32)
        self.source[:, 1] *= -1

    def test_selected_take_keeps_only_the_needed_measurements_without_scoring_again(self):
        compare = Mock(side_effect=[
            {},
            dict(original_vs_target=np.float32(.5), final_vs_target=.67, short_clip=np.bool_(True)),
        ])
        plan = TakePlan([(None, "First", {}), (None, "Second", {})], compare)
        winner, report = plan.select(self.source, [self.source, self.source], self.rate)
        self.assertEqual(compare.call_count, 2)
        self.assertEqual(winner, 1)
        self.assertEqual(report["original_vs_target"], .5)
        self.assertTrue(report["short_clip"])
        self.assertIsNone(report["candidates"][0]["target_similarity"])
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)

    def test_unscored_short_takes_have_no_original_similarity(self):
        plan = TakePlan([(None, "First", {}), (None, "Second", {})], Mock(return_value={}))
        _, report = plan.select(self.source, [self.source, self.source], self.rate)
        self.assertTrue(report["short_clip"])
        self.assertNotIn("original_vs_target", report)

    def test_stronger_match_wins_uniform_gain_and_exact_ties_keep_first(self):
        quieter = self.source / 8
        chosen, reports = pick_take(self.source, [self.source, quieter, quieter], self.rate,
                                    [.4, np.float32(.7), np.float32(.7)])
        self.assertEqual(chosen, 1)
        self.assertEqual(reports[1]["level_outlier_windows"], 0)
        self.assertAlmostEqual(reports[1]["mean_level_error_db"], 20 * np.log10(8))
        self.assertEqual(json.loads(json.dumps(reports, allow_nan=False)), reports)

    def test_dropouts_and_bursts_can_outweigh_speaker_similarity(self):
        for gain, windows in ((0, 1), (20, 1), (.2, 2), (5, 2)):
            with self.subTest(gain=gain, windows=windows):
                distorted = self.source.copy()
                distorted[:windows*self.block] *= gain
                chosen, reports = pick_take(self.source, [distorted, self.source], self.rate, [.72, .68])
                self.assertEqual(chosen, 1)
                self.assertEqual(reports[0]["level_outlier_windows"], windows)
                self.assertEqual(reports[1]["level_outlier_windows"], 0)

    def test_one_moderate_outlier_and_partial_tail_do_not_override_better_match(self):
        original = self.source[:-1]
        take = original.copy()
        take[:self.block] *= .2
        take[9*self.block:] = 0
        chosen, reports = pick_take(original, [original, take], self.rate, [.4, .75])
        self.assertEqual(chosen, 1)
        self.assertEqual(reports[1]["level_outlier_windows"], 1)

    def test_unmeasured_candidates_are_fallbacks_and_nonfinite_scores_are_omitted(self):
        distorted = self.source.copy()
        distorted[:3*self.block] *= 8
        chosen, reports = pick_take(self.source, [self.source, distorted, self.source],
                                    self.rate, [None, -.1, np.nan])
        self.assertEqual(chosen, 1)
        self.assertIsNone(reports[2]["target_similarity"])
        json.dumps(reports, allow_nan=False)
        chosen, _ = pick_take(self.source, [distorted, self.source], self.rate, [None, None])
        self.assertEqual(chosen, 1)

    def test_subwindow_mono_uses_level_error_and_no_full_windows(self):
        x = self.source[:50, 0]
        chosen, reports = pick_take(x, [x / 2, x], self.rate, [None, None])
        self.assertEqual(chosen, 1)
        self.assertEqual(reports[0]["level_outlier_windows"], 0)

    def test_malformed_takes_are_rejected(self):
        for candidates, scores in (([], []), ([self.source], []), ([self.source[:-1]], [.8]),
                                   ([self.source * np.nan], [None])):
            with self.assertRaises(ValueError):
                pick_take(self.source, candidates, self.rate, scores)


class BalancedRankingTests(unittest.TestCase):
    rate = 16000

    def setUp(self):
        clock = np.arange(self.rate) / self.rate
        self.frequency = 160 + 48 * np.sin(2 * np.pi * 1.5 * clock)
        self.amplitude = .1 + .08 * np.sin(2 * np.pi * 4 * clock)
        self.source = self.tone(self.frequency)

    def tone(self, frequency):
        phase = np.cumsum(np.broadcast_to(frequency, self.amplitude.shape)) * (2 * np.pi / self.rate)
        return self.amplitude * np.sin(phase)

    def plan(self, scores, **kwargs):
        variants = [(None, str(i), {}) for i in range(len(scores))]
        compare = Mock(side_effect=[{"final_vs_target": value} for value in scores])
        return TakePlan(variants, compare, **kwargs)

    def test_pitch_contour_ignores_a_stable_change_of_register(self):
        takes = [self.tone(160.), self.tone(self.frequency * 1.35)]
        winner, report = self.plan([.69, .60], balanced=True).select(self.source, takes, self.rate)
        self.assertEqual(winner, 1)
        flat, expressive = report["candidates"]
        self.assertGreater(flat["pitch_error_semitones"], 2)
        self.assertLess(expressive["pitch_error_semitones"], .25)
        self.assertEqual(report["balanced_score"], expressive["balanced_score"])
        self.assertFalse(report["word_check_used"])
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)

    def test_bursts_noisy_voicing_flattened_rhythm_and_whistling(self):
        burst = self.source.copy()
        burst[3200:3840] *= .03
        noise = self.amplitude * np.random.default_rng(42).standard_normal(len(self.source)) / np.sqrt(2)
        reversed_envelope = self.source * self.amplitude[::-1] / self.amplitude
        whistle = (self.source + self.tone(5580)) / np.sqrt(2)
        for take, key in [(burst, "level_outlier_windows"), (noise, "voicing_error_fraction"),
                          (reversed_envelope, "rhythm_similarity"), (whistle, "spectral_outlier_fraction")]:
            with self.subTest(key=key):
                plan = self.plan([.68, .60], balanced=True)
                winner, report = plan.select(self.source, [take, self.source], self.rate)
                self.assertEqual(winner, 1)
                value = report["candidates"][0][key]
                if key == "rhythm_similarity":
                    self.assertLess(value, 0)
                else:
                    self.assertGreater(value, .5)

    def test_word_accuracy_scored_once_and_only_in_balanced_mode(self):
        check = Mock(return_value=[np.float32(.5), 1., None])
        mixes = [self.source] * 3
        scores = [.81, .60, .45]
        old, legacy = self.plan(scores, word_check=check).select(self.source, mixes, self.rate)
        self.assertEqual(old, 0)
        self.assertNotIn("balanced", legacy)
        check.assert_not_called()
        winner, report = self.plan(scores, balanced=True, word_check=check).select(self.source, mixes, self.rate)
        check.assert_called_once_with(self.source, mixes, self.rate)
        self.assertTrue(report["word_check_used"])
        self.assertEqual(winner, 1)
        self.assertEqual([x["word_accuracy"] for x in report["candidates"]], [.5, 1., None])
        json.dumps(report, allow_nan=False)

    def test_unavailable_words_and_tiny_audio_keep_first_on_ties(self):
        for words in [None, [None, None], [None, .1]]:
            plan = self.plan([None, None], balanced=True, word_check=Mock(return_value=words))
            tiny = self.source[:1]
            winner, report = plan.select(tiny, [tiny, tiny], self.rate)
            self.assertEqual(winner, 0)
            self.assertFalse(report["word_check_used"])
            self.assertIsNone(report["candidates"][0]["pitch_error_semitones"])
            json.dumps(report, allow_nan=False)

    def test_stereo_resampling_and_silent_signals_are_finite(self):
        stereo = np.column_stack((self.source, -self.source)).repeat(3, axis=0)
        for x in (stereo, np.zeros_like(stereo)):
            winner, report = self.plan([.5, .5], balanced=True).select(x, [x, x], 48000)
            self.assertEqual(winner, 0)
            self.assertEqual(report["balanced_score"], .5)
            json.dumps(report, allow_nan=False)
