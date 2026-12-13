import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from torchaudio.functional import resample

from playdiffusion.voice_native import NativeVoiceConverter


class NativeVoiceConverterTests(unittest.TestCase):
    def setUp(self):
        self.encoder = Mock()
        self.encoder.waveform_to_units.side_effect = self.encode
        self.vocoder = Mock(output_frequency=48000, side_effect=self.decode)
        # Only the speech tokenizer and vocoder should be used for conversion.
        self.mm = SimpleNamespace(speech_tokenizer_sample_rate=16000,
                                  speech_tokenizer=self.encoder, vocoder=self.vocoder)
        engine = SimpleNamespace(mm=self.mm, frame_rate=50, device=torch.device("cpu"))
        self.embedding = torch.tensor([[.125]])
        self.embed = self.enterContext(patch("playdiffusion.voice_native.get_vocoder_embedding",
                                             return_value=self.embedding))
        self.convert = NativeVoiceConverter(engine, Path("reference.wav"))

    def encode(self, audio):
        self.assertTrue(torch.is_inference_mode_enabled())
        self.assertEqual(audio.ndim, 1)
        frames = 1 + (audio.numel() - 400) // 320
        self.tokens = torch.arange(1, frames + 1)[None]
        return self.tokens

    def decode(self, tokens, embedding):
        self.assertIs(tokens, self.tokens)
        self.assertIs(embedding, self.embedding)
        return tokens[:, None].float().repeat_interleave(960, dim=-1) / 1000

    def test_subsecond_regions_keep_original_tokens_and_reuse_one_embedding(self):
        for rate in (16000, 22050, 44100, 48000):
            for samples in (1, rate // 50, rate // 5 - 1, rate // 5 + 1):
                with self.subTest(rate=rate, samples=samples):
                    source = np.linspace(-.1, .1, samples, dtype=np.float32)
                    original = source.copy()
                    result = self.convert(source, rate)
                    np.testing.assert_array_equal(source, original)
                    self.assertEqual(result.shape, source.shape)
                    self.assertEqual(result.dtype, np.float32)
                    self.assertTrue(np.isfinite(result).all())
                    frames = (samples * 50 + rate - 1) // rate
                    audio = self.encoder.waveform_to_units.call_args.args[0]
                    self.assertEqual(len(audio), frames * 320 + 80)
                    expected = resample(torch.from_numpy(source), rate, 16000)
                    torch.testing.assert_close(audio[:len(expected)], expected)
                    self.assertEqual(audio[len(expected):].count_nonzero().item(), 0)
                    if rate == 48000:
                        # The last partial hop is clipped after decoding, without
                        # shifting the leading samples or quantizing to PCM16.
                        np.testing.assert_array_equal(result, self.decode(self.tokens, self.embedding)
                                                      .numpy().reshape(-1)[:samples])
        self.embed.assert_called_once_with("reference.wav", self.mm)

    def test_invalid_inputs_are_rejected_before_tokenization(self):
        for source, rate in (([], 16000), ([np.nan], 16000), ([np.inf], 16000),
                             ([[.1, .2]], 16000), ([1, 2], 16000), ([.2], 8000)):
            with self.subTest(source=source, rate=rate), self.assertRaises(ValueError):
                self.convert(source, rate)
        self.encoder.waveform_to_units.assert_not_called()

    def test_missing_tokens_or_bad_vocoder_audio_are_rejected(self):
        source = np.ones(321, dtype=np.float32)
        self.encoder.waveform_to_units.side_effect = lambda _: torch.zeros((1, 1))
        with self.assertRaisesRegex(RuntimeError, "frames"):
            self.convert(source, 16000)
        self.vocoder.assert_not_called()
        self.encoder.waveform_to_units.side_effect = self.encode
        self.vocoder.side_effect = None
        for bad in (torch.zeros(1, 960), torch.zeros(1, 2, 960), torch.full((1, 1920), torch.nan)):
            self.vocoder.return_value = bad
            with self.subTest(shape=bad.shape), self.assertRaises((ValueError, RuntimeError)):
                self.convert(source, 16000)

    def test_grouped_lines_keep_partial_final_tokens_and_a_quiet_gap(self):
        rate = 48000
        x = np.full(12001, .1, dtype="float32")
        y = np.full(4807, .4, dtype="float32")
        with patch.object(NativeVoiceConverter, "__call__", side_effect=lambda a, sr: a) as call:
            (one, offset1), (two, offset2) = self.convert.convert_lines([x, y], rate)
        np.testing.assert_array_equal(one, x)
        np.testing.assert_array_equal(two, y)
        self.assertEqual((offset1, offset2), (0, 0))
        combined, sr = call.call_args.args
        self.assertEqual(sr, rate)
        self.assertEqual(len(combined) % 960, 0)
        self.assertEqual(np.flatnonzero(combined)[0], 7680)
        self.assertEqual(np.flatnonzero(combined == .4)[0] % 960, 0)
        self.assertEqual(np.count_nonzero(combined), len(x) + len(y))
