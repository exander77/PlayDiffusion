import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
import torch

from playdiffusion import f5_inpainter
from playdiffusion.f5_tts_backend import synthesize_f5


class F5SpeechTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = root / "reference.wav"
        tone = .04 * np.sin(np.arange(32_000) * .1)
        sf.write(self.path, np.column_stack((tone, tone / 2)), 16_000, subtype="FLOAT")
        self.transcript = "A short voice sample"
        self.engine = Mock()
        self.engine.ema_model.sample.side_effect = self.sample
        self.engine.vocoder.decode.side_effect = lambda mel: torch.full((1, (mel.shape[2] - 1) * 256), .5)
        self.load = self.enterContext(patch.object(f5_inpainter, "_load_f5", return_value=self.engine))
        self.enterContext(patch("torch.cuda.is_available", return_value=False))
        self.enterContext(patch.dict(sys.modules, {
            "f5_tts.model.utils": SimpleNamespace(convert_char_to_pinyin=lambda texts: [list(t) for t in texts])
        }))

    def sample(self, **kw):
        self.assertTrue(f5_inpainter._render_lock.locked())
        self.assertTrue(torch.is_inference_mode_enabled())
        self.assertLessEqual(kw["duration"], 4096)
        self.assertEqual(kw["duration"], kw["max_duration"])
        mel = torch.zeros(1, kw["duration"], 100)
        mel[:, :kw["cond"].shape[1] // 256 + 1] = -1
        return mel, None

    def test_exact_time_is_generated_speech_only_and_preserves_partial_hop(self):
        rate, samples = synthesize_f5("Hello!", self.path, self.transcript, steps=12, speed=1.5, duration=1.234)
        self.assertEqual((rate, samples.shape, samples.dtype), (24000, (29616,), np.float32))
        self.assertGreater(samples.mean(), 0)
        self.load.assert_called_once_with("cpu")
        kw = self.engine.ema_model.sample.call_args.kwargs
        self.assertEqual(kw["cond"].shape, (1, 48000))
        self.assertAlmostEqual(kw["cond"].square().mean().sqrt().item(), .1, places=5)
        self.assertEqual(kw["steps"], 12)
        self.assertEqual(kw["text"], [list("A short voice sample. Hello!")])
        output = self.engine.vocoder.decode.call_args.args[0]
        self.assertEqual(output.shape, (1, 100, 117))
        self.assertEqual(output.count_nonzero().item(), 0)

    def test_short_word_stays_audible_and_speed_scales_duration(self):
        for speed in (.5, 1, 2):
            rate, samples = synthesize_f5("Hi", self.path, self.transcript, speed=speed)
            self.assertEqual(len(samples), round(rate * .6 / speed))

    def test_long_text_respects_utf8_boundaries_and_all_words_survive_joins(self):
        for text in ("One more word " * 55, "你好，这是一个测试。" * 30):
            with self.subTest(text=text[:5]):
                self.engine.reset_mock()
                _, samples = synthesize_f5(text, self.path, self.transcript)
                calls = self.engine.ema_model.sample.call_args_list
                self.assertGreater(len(calls), 1)
                parts = ["".join(c.kwargs["text"][0]).removeprefix(self.transcript + ". ") for c in calls]
                self.assertEqual("".join(parts).replace(" ", ""), text.replace(" ", ""))
                self.assertTrue(all(c.kwargs["duration"] < 2100 for c in calls))
                np.testing.assert_allclose(samples, samples[0], atol=1e-6)

    def test_invalid_requests_fail_before_loading_model(self):
        for kwargs in ({"steps": 0}, {"steps": 1.5}, {"duration": 31}, {"duration": float("nan")},
                       {"speed": .1}, {"duration": .1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                synthesize_f5("This is a very long text.", self.path, self.transcript, **kwargs)
        for text, transcript in (("  ", self.transcript), ("Hello", None)):
            with self.assertRaises(ValueError):
                synthesize_f5(text, self.path, transcript)
        for seconds in (.3, 2, 13):
            sf.write(self.path, np.zeros(round(seconds * 16000)), 16000)
            with self.assertRaises(ValueError):
                synthesize_f5("Hello", self.path, self.transcript)
        self.load.assert_not_called()

    def test_failure_does_not_leave_cached_text_for_the_inpainter(self):
        self.engine.ema_model.sample.side_effect = RuntimeError("sampling failed")
        with self.assertRaisesRegex(RuntimeError, "sampling failed"):
            synthesize_f5("Hello", self.path, self.transcript)
        self.engine.ema_model.transformer.clear_cache.assert_called_once_with()
        self.assertFalse(f5_inpainter._render_lock.locked())

    def test_decoder_must_return_complete_finite_mono_audio(self):
        for bad in (torch.zeros(1, 10), torch.full((1, 24000), float("nan"))):
            self.engine.vocoder.decode.side_effect = None
            self.engine.vocoder.decode.return_value = bad
            with self.assertRaisesRegex(RuntimeError, "vocoder"):
                synthesize_f5("Hello", self.path, self.transcript)

    def test_hot_peaks_are_attenuated_without_clipping(self):
        wave = torch.zeros(1, 24000)
        wave[0, :3] = torch.tensor([6., -12., 3.])
        self.engine.vocoder.decode.side_effect = None
        self.engine.vocoder.decode.return_value = wave
        _, samples = synthesize_f5("Hello", self.path, self.transcript)
        np.testing.assert_allclose(samples[:3], [.495, -.99, .2475], atol=1e-6)
