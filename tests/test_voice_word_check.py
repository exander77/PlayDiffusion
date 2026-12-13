import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from playdiffusion import voice_word_check as check


def decoded(text, language="en", **changes):
    fields = dict(text=text, language=language, avg_logprob=-.3, no_speech_prob=.02,
                  compression_ratio=1.2, language_probs={language: .94})
    return SimpleNamespace(**{**fields, **changes})


class WordCheckTests(unittest.TestCase):
    def setUp(self):
        self.rate = 48000
        self.line = .2 * np.sin(2 * np.pi * 220 * np.arange(self.rate) / self.rate)
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, XDG_CACHE_HOME=str(self.root)))
        self.cache = self.root / "whisper"
        self.cache.mkdir()
        check._load.cache_clear()
        self.addCleanup(check._load.cache_clear)

    def test_only_local_multilingual_checkpoints_are_loaded_on_cpu(self):
        whisper = Mock()
        with patch.dict(sys.modules, whisper=whisper):
            for name in ("tiny.en", "medium", "turbo"):
                (self.cache / f"{name}.pt").touch()
            self.assertIsNone(check._cached_model())
            whisper.load_model.assert_not_called()
            for name in ("tiny", "base", "small"):
                (self.cache / f"{name}.pt").touch()
            whisper.load_model.side_effect = [OSError("incomplete"), object()]
            self.assertIsNotNone(check._cached_model())
            self.assertEqual([c.args[0] for c in whisper.load_model.call_args_list],
                             [str(self.cache / name) for name in ("small.pt", "base.pt")])
            whisper.load_model.assert_called_with(str(self.cache / "base.pt"), device="cpu")

    def test_lazy_model_missing_or_failed_asr_never_interrupts_conversion(self):
        with patch.object(check, "_cached_model", return_value=None) as load:
            score = check.make_word_check()
            for bad in (self.line * 0, self.line[:2000], self.line * np.nan):
                self.assertIsNone(score(bad, [bad], self.rate))
            load.assert_not_called()
            for _ in range(2):
                self.assertIsNone(score(self.line, [self.line], self.rate))
            load.assert_called_once()
        with patch.object(check, "_cached_model", return_value=object()), \
                patch.object(check, "_decode", side_effect=RuntimeError("unavailable")):
            self.assertIsNone(check.make_word_check()(self.line, [self.line], self.rate))

    def test_same_detected_language_for_every_take_and_no_transcripts_in_scores(self):
        stereo = np.column_stack((self.line, .5 * self.line))
        outputs = [[decoded("Mám rád čaj!", "cs")],
                   [decoded("MÁM rád čaj.", "cs"), decoded("Mám rád", "cs"), decoded("Kdo je to vůbec?", "cs")]]
        with patch.object(check, "_cached_model", return_value=object()), \
                patch.object(check, "_decode", side_effect=outputs) as decode:
            scores = check.make_word_check()(stereo, [stereo, self.line * 0, -stereo, self.line], self.rate)
        self.assertEqual(scores[0], 1.)
        self.assertIsNone(scores[1])
        self.assertAlmostEqual(scores[2], 2 / 3)
        self.assertEqual(scores[3], 0.)
        first, batch = decode.call_args_list
        self.assertEqual(len(first.args[1]), 1)
        self.assertEqual(first.args[1][0].shape, (17920,))
        self.assertEqual(first.args[1][0].dtype, np.float32)
        self.assertEqual(len(batch.args[1]), 3)
        self.assertEqual(batch.args[2], "cs")

    def test_uncertain_transcriptions_are_unscored(self):
        weak = [decoded("Okay", no_speech_prob=.9), decoded("Yes", avg_logprob=-1.2),
                decoded("What? " * 30), decoded("..."), decoded("Okay", language_probs={"en": .1})]
        with patch.object(check, "_cached_model", return_value=object()), \
                patch.object(check, "_decode", side_effect=[[x] for x in weak]) as decode:
            score = check.make_word_check()
            for _ in weak:
                self.assertIsNone(score(self.line, [self.line], self.rate))
            self.assertEqual(decode.call_count, len(weak))
        with patch.object(check, "_cached_model", return_value=object()), \
                patch.object(check, "_decode", side_effect=[[decoded("You're here")],
                                                           [decoded("You’re here."), weak[1]]]):
            self.assertEqual(check.make_word_check()(self.line, [self.line, self.line], self.rate), [1., None])

    def test_unspaced_scripts_are_compared_per_character(self):
        self.assertEqual(check._words(decoded("你好，世界。", "zh")), "你 好 世 界")

    def test_candidate_decode_is_batched_and_greedy(self):
        whisper = Mock()
        whisper.pad_or_trim.side_effect = lambda x: x
        whisper.log_mel_spectrogram.side_effect = lambda x, n_mels: x.reshape(n_mels, -1)
        model = Mock()
        model.dims.n_mels = 80
        x = self.line[:160].astype("float32")
        with patch.dict(sys.modules, whisper=whisper, torch=SimpleNamespace(stack=np.stack)):
            self.assertIs(check._decode(model, [x, -x], "cs"), model.decode.return_value)
        whisper.DecodingOptions.assert_called_once_with(language="cs", fp16=False, temperature=0,
                                                        without_timestamps=True)
        model.decode.assert_called_once()
        inputs, options = model.decode.call_args.args
        self.assertIs(options, whisper.DecodingOptions.return_value)
        np.testing.assert_array_equal(inputs, np.stack((x, -x)).reshape(2, 80, 2))
