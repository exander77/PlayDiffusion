import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call

import numpy as np
import soundfile as sf

from playdiffusion.voice_variants import variants


class VoiceVariantTests(unittest.TestCase):
    rate = 16000

    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.directory = root / "variants"
        self.directory.mkdir()
        self.reference = root / "target.wav"
        self.primary = object()

    def takes(self, backend, options, count=3):
        self.factory = Mock(side_effect=lambda path, **kwargs: path)
        takes = variants(backend, self.primary, self.factory, self.reference, options, count, self.directory)
        self.assertEqual(takes[0], (self.primary, "Current settings", {}))
        self.assertLessEqual(len(takes), count)
        self.assertNotIn(str(self.directory), json.dumps([t[2] for t in takes], allow_nan=False))
        return takes

    def test_seed_uses_distinct_guidance_preserves_fixed_seed_and_current_settings(self):
        for strength, expected in ((0., [.35, .7]), (.35, [0., .7]), (.7, [0., .35])):
            options = dict(steps=30, similarity=strength, intelligibility=0., seed=0)
            before = options.copy()
            takes = self.takes("seed-vc", options)
            self.assertEqual(options, before)
            self.assertEqual([take[2]["similarity"] for take in takes[1:]], expected)
            self.assertEqual(self.factory.call_args_list, [
                call(self.reference, steps=30, similarity=s, intelligibility=0., seed=0) for s in expected
            ])
        self.takes("seed-vc", dict(steps=100, similarity=0., intelligibility=.7), 2)
        self.factory.assert_called_once_with(self.reference, steps=30, similarity=0., intelligibility=0.)

    def test_mio_only_toggles_context_and_other_services_use_whole_token_guards(self):
        for context in (True, False):
            takes = self.takes("miocodec", {"reference_context": context})
            self.assertEqual(len(takes), 2)
            self.factory.assert_called_once_with(self.reference, reference_context=not context)
        for backend in ("cosyvoice", "vevo2", "chatterbox"):
            for count in (1, 2, 3):
                takes = self.takes(backend, {}, count)
                self.assertEqual(len(takes), count)
                self.assertEqual(self.factory.call_args_list,
                                 [call(self.reference, extra_guard_ms=40 * i) for i in range(1, count)])

    def test_humaneness_seeds_include_zero_and_wrap(self):
        takes = self.takes("humaneness", {"humaneness_seed": 2147483647})
        self.assertEqual([x[2]["humaneness_seed"] for x in takes[1:]], [0, 1])

    def test_cosy_reference_choices_and_acoustic_options_keep_the_original_first(self):
        sf.write(self.reference, np.sin(np.arange(6*self.rate) * .1) * .2, self.rate)
        for mode, expected in (("advanced", 1), ("references", 2), ("acoustic", 0)):
            with self.subTest(mode=mode):
                settings = dict(cosy_guidance=1., cosy_steps=15)
                factory = Mock(side_effect=lambda path, **kwargs: path)
                takes = variants("cosyvoice", self.primary, factory, self.reference, settings, 3,
                                 self.directory, cosy_mode=mode)
                self.assertEqual(len(takes), 3)
                self.assertIs(takes[0][0], self.primary)
                self.assertEqual(sum("reference_variant" in t[2] for t in takes), expected)
                self.assertEqual(len({t[1] for t in takes}), 3)
                for path, _, overrides in takes[1:]:
                    if "reference_variant" in overrides:
                        self.assertLess(sf.info(path).frames, 6*self.rate)
                        self.assertNotIn(str(self.directory), json.dumps(overrides))
                    else:
                        self.assertEqual(path, self.reference)
                        self.assertNotEqual(overrides["cosy_guidance"], 1.)
                        self.assertEqual(overrides["cosy_steps"], 10)

    def test_cosy_short_reference_uses_safe_fallback_without_repeating_a_take(self):
        sf.write(self.reference, np.sin(np.arange(self.rate)), self.rate)
        options = dict(cosy_guidance=.7, cosy_steps=10)
        takes = variants("cosyvoice", self.primary, Mock(), self.reference, options, 3,
                         self.directory, cosy_mode="references")
        self.assertEqual([t[2] for t in takes], [{}, {"extra_guard_ms": 40}, {"extra_guard_ms": 80}])

    def test_native_short_reference_repeats_with_gaps_at_native_rate(self):
        speech = np.random.default_rng(42).uniform(-.3, .3, (5 * self.rate, 2)).astype("float32")
        sf.write(self.reference, speech, self.rate, subtype="FLOAT")
        original = self.reference.read_bytes()
        takes = self.takes("playdiffusion", {})
        self.assertEqual(len(takes), 3)
        clip = np.pad(speech, ((0, round(.12 * self.rate)), (0, 0)))
        for (path, label, metadata), count in zip(takes[1:], (2 * len(clip), 30 * self.rate)):
            self.assertEqual(Path(path).parent, self.directory)
            self.assertEqual(metadata, {"reference_variant": label})
            self.assertEqual(sf.info(path).subtype, "FLOAT")
            data, rate = sf.read(path, dtype="float32")
            self.assertEqual(rate, self.rate)
            np.testing.assert_array_equal(data, np.tile(clip, (6, 1))[:count])
        self.assertEqual(self.reference.read_bytes(), original)

    def test_native_skips_duplicate_or_silent_references(self):
        for frames, expected in ((15 * self.rate - 1, 30), (15 * self.rate, 10)):
            sf.write(self.reference, np.sin(np.arange(frames)), self.rate, subtype="FLOAT")
            takes = self.takes("playdiffusion", {})
            self.assertEqual(len(takes), 2)
            self.assertEqual(sf.info(takes[1][0]).frames, expected * self.rate)
        sf.write(self.reference, np.zeros(32 * self.rate), self.rate)
        self.assertEqual(len(self.takes("playdiffusion", {})), 1)

    def test_native_long_reference_uses_the_middle_of_the_prepared_recording(self):
        speech = np.linspace(-.9, .9, 41 * self.rate, dtype="float32")
        sf.write(self.reference, speech, self.rate, subtype="FLOAT")
        takes = self.takes("playdiffusion", {})
        self.assertEqual(len(takes), 3)
        for (path, _, _), seconds in zip(takes[1:], (15, 10)):
            length = self.rate * seconds
            first = (len(speech) - length) // 2
            np.testing.assert_array_equal(sf.read(path, dtype="float32")[0], speech[first:first + length])
