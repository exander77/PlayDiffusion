import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import soundfile as sf

from playdiffusion.audio_format import sample_dtype
from playdiffusion.edit_spans import EditSpan
from playdiffusion.voice_replace import replace_voice


class VoiceReplaceTests(unittest.TestCase):
    rate = 16000

    def setUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(root) / "dialogue.wav"

    def tone(self, seconds, hz=200, level=.2):
        return level * np.sin(np.arange(round(seconds * self.rate)) * (2 * np.pi * hz / self.rate))

    def test_multiple_turns_keep_original_precision_clock_and_untouched_samples(self):
        source = np.random.default_rng(42).uniform(-.3, .3, (3 * self.rate, 2))
        turns = [(.25112, .85234), (2, 2.98)]
        for subtype in ("PCM_U8", "PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE"):
            with self.subTest(subtype=subtype):
                sf.write(self.path, source, self.rate, subtype=subtype)
                expected, _ = sf.read(self.path, dtype=sample_dtype(subtype))
                calls = []

                def convert(mono, rate):
                    self.assertEqual(rate, self.rate)
                    self.assertEqual(mono.dtype, np.float32)
                    self.assertEqual(mono.ndim, 1)
                    self.assertLessEqual(np.abs(mono).max(), 1)
                    calls.append(len(mono))
                    return -mono

                (rate, result), spans = replace_voice(self.path, turns, convert)
                self.assertEqual(rate, self.rate)
                self.assertEqual(result.shape, expected.shape)
                self.assertEqual(result.dtype, expected.dtype)
                self.assertEqual(len(spans), len(turns))
                previous = 0
                for i, (start, end) in enumerate(turns):
                    a, b = round(start * rate), round(end * rate)
                    self.assertEqual(spans[i], EditSpan(a / rate, b / rate, a / rate, b / rate))
                    self.assertEqual(calls[i], b - a)
                    np.testing.assert_array_equal(result[previous:a + 1], expected[previous:a + 1])
                    self.assertFalse(np.array_equal(result[a:b], expected[a:b]))
                    previous = b - 1
                np.testing.assert_array_equal(result[previous:], expected[previous:])
                if subtype == "PCM_24":
                    np.testing.assert_array_equal(result & 255, 0)

    def test_preview_matches_full_render_with_relative_times_and_clipped_context(self):
        sf.write(self.path, self.tone(12), self.rate, subtype="PCM_24")
        for start, end in ((0, 1), (4.25, 4.75), (11, 12)):
            with self.subTest(start=start):
                turn = [(start, end)]
                convert = Mock(side_effect=lambda audio, rate: -audio)
                (_, full), _ = replace_voice(self.path, turn, convert)
                (rate, clip), spans = replace_voice(self.path, turn, convert, preview=True)
                first, last = max(0, start - 3), min(12, end + 3)
                self.assertEqual(clip.ndim, 1)
                np.testing.assert_array_equal(clip, full[round(first * rate):round(last * rate)])
                self.assertEqual(spans, [EditSpan(start - first, end - first, start - first, end - first)])
                self.assertEqual(convert.call_count, 2)
                np.testing.assert_array_equal(convert.call_args_list[0].args[0], convert.call_args_list[1].args[0])

    def test_native_grouping_respects_targets_and_the_opt_out(self):
        sf.write(self.path, self.tone(9), self.rate, subtype="DOUBLE")
        a = Mock(backend="playdiffusion", side_effect=lambda x, sr: -x)
        b = Mock(backend="playdiffusion", side_effect=lambda x, sr: -x)
        a.convert_lines.side_effect = lambda xs, rate: [(-x, 0.) for x in xs]
        turns = [(1, 1.8), (2, 2.8), (3, 4.6), (6, 6.64)]
        targets = dict(zip(turns, [a, b, a, a]))
        (_, grouped), _ = replace_voice(self.path, turns, targets)
        a.convert_lines.assert_called_once()
        b.convert_lines.assert_not_called()
        parts, rate = a.convert_lines.call_args.args
        self.assertEqual(list(map(len, parts)), [round(.8 * rate), round(.64 * rate)])
        self.assertEqual(a.call_count, 1)
        self.assertEqual(b.call_count, 1)
        (_, separate), _ = replace_voice(self.path, turns, targets, group_short=False)
        np.testing.assert_array_equal(grouped, separate)
        self.assertEqual(a.call_count, 4)
        a.convert_lines.assert_called_once()

    def test_stereo_levels_speech_dynamics_and_source_pause_survive_a_mono_converter(self):
        source = np.zeros((3 * self.rate, 2))
        source[:self.rate] = self.tone(1, level=.3)[:, None] * [1, .1]
        source[2 * self.rate:] = self.tone(1, level=.08)[:, None] * [0, 1]
        source[self.rate:2 * self.rate] = np.random.default_rng(7).normal(0, .001, (self.rate, 2))
        sf.write(self.path, source, self.rate, subtype="DOUBLE")
        # A constant-level synthesized voice even fills the natural pause.
        (_, result), _ = replace_voice(self.path, [(0, 3)], lambda mono, rate: self.tone(3, 500))
        center = slice(round(1.05 * self.rate), round(1.95 * self.rate))
        np.testing.assert_array_equal(result[center], source[center])
        for second in (0, 2):
            part = slice(round((second + .2) * self.rate), round((second + .8) * self.rate))
            np.testing.assert_allclose(result[part].std(axis=0), source[part].std(axis=0), atol=1e-7)
            # There is no copy of the original 200 Hz voice in either passage.
            correlation = (result[part] * source[part]).mean(axis=0)
            np.testing.assert_allclose(correlation, 0, atol=1e-8)

    def test_centered_voice_replacement_keeps_quiet_stereo_ambience(self):
        speech = self.tone(2)
        converted = self.tone(2, hz=500)
        ambience = np.random.default_rng(23).normal(0, speech.std() * 10 ** (-30 / 20), len(speech))
        source = np.column_stack((speech + ambience, speech - ambience))
        sf.write(self.path, source, self.rate, subtype="DOUBLE")
        (_, result), _ = replace_voice(self.path, [(0, 2)], lambda mono, rate: converted)

        # Exclude seams, where the original voice intentionally participates.
        interior = slice(self.rate // 2, 3 * self.rate // 2)
        left, right = result[interior].T
        side = (left - right) / 2
        mid = (left + right) / 2
        room = ambience[interior]
        self.assertGreater(side.std(), .5 * room.std())
        self.assertLess(side.std(), 1.15 * room.std())
        self.assertGreater(np.corrcoef(side, room)[0, 1], .9)
        self.assertGreater(np.corrcoef(mid, converted[interior])[0, 1], .99)
        self.assertLess(abs(np.corrcoef(mid, speech[interior])[0, 1]), .001)

    def test_off_center_speech_is_not_mistaken_for_stereo_ambience(self):
        speech = self.tone(2)
        converted = self.tone(2, hz=500)
        # A small pan has about as much side energy as the room in the test
        # above, but all of it belongs to the original speaker.
        for balance in ([1, .94], [1, 0], [0, 1]):
            with self.subTest(balance=balance):
                sf.write(self.path, speech[:, None] * balance, self.rate, subtype="DOUBLE")
                (_, result), _ = replace_voice(self.path, [(0, 2)], lambda mono, rate: converted)
                interior = slice(self.rate // 2, 3 * self.rate // 2)
                np.testing.assert_allclose(result[interior], converted[interior, None] * balance, atol=1e-7)

    def test_generated_dropout_does_not_get_boosted_to_speech_level(self):
        source = self.tone(4)
        converted = self.tone(4, hz=500, level=.08)
        converted[3 * self.rate // 2:5 * self.rate // 2] *= 10 ** (-34 / 20)
        sf.write(self.path, source, self.rate, subtype="DOUBLE")
        (_, result), _ = replace_voice(self.path, [(0, 4)], lambda mono, rate: converted)

        speech = slice(self.rate // 2, self.rate)
        dropout = slice(7 * self.rate // 4, 9 * self.rate // 4)
        normal_gain = result[speech].std() / converted[speech].std()
        dropout_gain = result[dropout].std() / converted[dropout].std()
        self.assertAlmostEqual(result[speech].std(), source[speech].std(), delta=.002)
        self.assertLessEqual(dropout_gain, normal_gain * 10 ** (6.1 / 20))

    def test_seed_brightness_correction_is_bounded_and_leaves_matching_audio_alone(self):
        from playdiffusion.voice_replace import _mix_turn

        base = self.tone(1, hz=220)
        high = self.tone(1, hz=5400, level=.01)
        source = (base + high)[:, None]
        result = {}

        def convert(samples, rate):
            return base + boost * high

        convert.backend = "seed-vc"
        boost = 1
        np.testing.assert_allclose(_mix_turn(source, self.rate, convert, diagnostics=result), source, atol=1e-7)
        self.assertEqual(result["mix"]["treble_cut_db"], 0)
        self.assertEqual(result["mix"]["max_envelope_cut_db"], 0)
        boost = 6
        fixed = _mix_turn(source, self.rate, convert, diagnostics=result)[:, 0]
        self.assertEqual(result["mix"]["treble_cut_db"], 8)
        self.assertAlmostEqual(fixed.std(), source.std(), delta=.002)
        convert.backend = "chatterbox"
        untreated = _mix_turn(source, self.rate, convert)[:, 0]
        self.assertLess(fixed @ high, .5 * (untreated @ high))

    def test_seed_attenuates_an_early_vowel_without_changing_the_stereo_image(self):
        from playdiffusion.voice_replace import _mix_turn

        # A loud vowel arrives 20 ms before the one in the source.
        a, b = round(.06 * self.rate), round(.08 * self.rate)
        source = self.tone(1)[:, None] * [1, .5]
        source[:b] *= .1
        early = self.tone(1, hz=400)
        early[:a] *= .1

        def convert(samples, rate):
            return early

        baseline = _mix_turn(source, self.rate, convert)
        convert.backend = "seed-vc"
        result = {}
        fixed = _mix_turn(source, self.rate, convert, diagnostics=result)
        self.assertLess(fixed[a:b, 0].std(), .5 * baseline[a:b, 0].std())
        self.assertAlmostEqual(fixed[:, 0].std(), source[:, 0].std(), delta=.002)
        np.testing.assert_allclose(fixed[:, 1], .5 * fixed[:, 0], atol=1e-8)
        np.testing.assert_array_equal(fixed[[0, -1]], source[[0, -1]])
        np.testing.assert_array_equal(result["raw_render"], early)
        self.assertTrue(6 < result["mix"]["max_envelope_cut_db"] <= 15)

    def test_mix_mode_has_explicit_overrides_and_automatic_defaults(self):
        source = self.tone(1)
        sf.write(self.path, source, self.rate, subtype="DOUBLE")

        def convert(samples, rate):
            return self.tone(1, 200) + self.tone(1, 4300, .1)

        for backend in ("playdiffusion", "chatterbox", "vevo2", "cosyvoice", "miocodec", "seed-vc"):
            convert.backend = backend
            mixes = {}
            for mode in ("standard", "close", "auto"):
                captures = []
                (_, mixes[mode]), _ = replace_voice(self.path, [(0, 1)], convert, mix_mode=mode,
                    capture=lambda i, **data: captures.append(data))
                expected = "close" if backend in ("miocodec", "seed-vc") else "standard"
                self.assertEqual(captures[0]["mix"]["mode"], expected if mode == "auto" else mode)
            self.assertFalse(np.array_equal(mixes["standard"], mixes["close"]))
            np.testing.assert_array_equal(mixes["auto"], mixes[expected])
        with self.assertRaisesRegex(ValueError, "dialogue mix"):
            replace_voice(self.path, [(0, 1)], convert, mix_mode="unknown")

    def test_seed_softens_excess_upper_midrange_and_keeps_the_new_voice(self):
        from playdiffusion.voice_replace import _mix_turn

        resonance = self.tone(1, hz=2600, level=.008)
        source = (self.tone(1, hz=200) + resonance)[:, None]
        new_voice = self.tone(1, hz=400)

        def convert(samples, rate):
            return new_voice + 6 * resonance

        baseline = _mix_turn(source, self.rate, convert)[:, 0]
        convert.backend = "seed-vc"
        fixed = _mix_turn(source, self.rate, convert)[:, 0]
        self.assertLess(fixed @ resonance, .65 * (baseline @ resonance))
        self.assertGreater(fixed @ new_voice, .95 * (new_voice @ new_voice))

    def test_seed_dynamics_respect_the_linked_gain_ceiling_in_a_dropout(self):
        from playdiffusion.voice_replace import _mix_turn

        source = self.tone(2)[:, None] * [1, .5]
        rendered = self.tone(2, hz=400)
        rendered[self.rate * 3 // 4:self.rate * 5 // 4] *= .02

        def convert(samples, rate):
            return rendered

        convert.backend = "seed-vc"
        fixed = _mix_turn(source, self.rate, convert)
        middle = slice(self.rate - 1000, self.rate + 1000)
        self.assertLessEqual(fixed[middle, 0].std(), rendered[middle].std() * 10 ** (6.01 / 20))
        np.testing.assert_allclose(fixed[:, 1], .5 * fixed[:, 0], atol=1e-8)

    def test_peak_limiter_is_local_and_preserves_stereo_balance(self):
        source = self.tone(4)[:, None] * [1, .25]
        converted = self.tone(4, hz=500, level=.04)
        peak = 2 * self.rate
        converted[peak] = .95  # Calibrating the voice to the left channel would put this over full scale.
        sf.write(self.path, source, self.rate, subtype="DOUBLE")
        (_, result), _ = replace_voice(self.path, [(0, 4)], lambda mono, rate: converted)

        self.assertLessEqual(np.abs(result).max(), 1)
        self.assertGreater(result[peak, 0], .2)
        np.testing.assert_allclose(result[:, 1], .25 * result[:, 0], atol=1e-8)
        for second in (1, 3):
            part = slice(second * self.rate, second * self.rate + self.rate // 2)
            np.testing.assert_allclose(result[part].std(axis=0), source[part].std(axis=0), rtol=.02)

    def test_consistently_quiet_conversion_still_matches_original_speech_level(self):
        source = self.tone(2)
        converted = self.tone(2, hz=500, level=.004)
        sf.write(self.path, source, self.rate, subtype="DOUBLE")
        (_, result), _ = replace_voice(self.path, [(0, 2)], lambda mono, rate: converted)

        # A soft take needs global calibration before applying the local gain limit.
        interior = slice(self.rate // 2, 3 * self.rate // 2)
        np.testing.assert_allclose(result[interior], 50 * converted[interior], atol=1e-6)

    def test_manual_long_preview_has_bounded_model_calls_and_one_continuous_splice(self):
        source = self.tone(39)
        sf.write(self.path, source, self.rate, subtype="FLOAT")
        convert = Mock(side_effect=lambda audio, rate: -audio)
        (rate, result), spans = replace_voice(self.path, [(4, 35)], convert, preview=True)
        self.assertEqual(spans, [EditSpan(3, 34, 3, 34)])
        self.assertEqual(len(result), 37 * rate)
        lengths = [len(c.args[0]) for c in convert.call_args_list]
        self.assertGreaterEqual(len(lengths), 3)
        self.assertLessEqual(max(lengths), 15 * rate)
        self.assertGreater(sum(lengths), 31 * rate)
        # Even where chunks overlap, only the converted signal is present.
        np.testing.assert_allclose(result[4 * rate:33 * rate], -source[5 * rate:34 * rate], atol=1e-6)

    def test_bad_selections_are_rejected_before_rendering_any_turn(self):
        sf.write(self.path, self.tone(2), self.rate)
        converter = Mock()
        for intervals in ([], None, [(0,)], [(0, .8), (.5, 1)], [(1, 2), (0, .5)], [(-.1, 1)],
                          [(0, 3)], [(1, 1)], [(0, 1e-8)], [(0, np.nan)], [(False, 1)], [("0", 1)]):
            with self.subTest(intervals=intervals), self.assertRaises(ValueError):
                replace_voice(self.path, intervals, converter)
        with self.assertRaises(ValueError):
            replace_voice(self.path, [(0, .5), (1, 2)], converter, preview=True)
        converter.assert_not_called()

    def test_converter_must_return_usable_audio_on_the_same_clock(self):
        sf.write(self.path, self.tone(1), self.rate)
        for invalid in (None, np.zeros(self.rate), np.ones(self.rate + 1), np.ones((self.rate, 2)),
                        np.ones(self.rate, dtype=np.int16), np.full(self.rate, np.nan)):
            with self.assertRaises(ValueError):
                replace_voice(self.path, [(0, 1)], lambda audio, rate: invalid)
