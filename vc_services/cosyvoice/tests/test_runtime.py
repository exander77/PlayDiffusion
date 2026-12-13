"""Run with python -m unittest discover -s tests inside the CosyVoice image."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
import torch

import runtime


class CosyVoiceTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "source.wav"
        self.reference = Path(tmp.name) / "reference.wav"
        sf.write(self.source, np.full(12001, .125), runtime.RATE, subtype="FLOAT")
        sf.write(self.reference, np.full(24480, .375), runtime.RATE, subtype="FLOAT")
        self.frontend = Mock()
        self.model = Mock()
        self.tokens = torch.ones(1, 13, dtype=torch.int32)
        self.frontend.frontend_vc.return_value = {"source_speech_token": self.tokens}
        loader = patch.object(runtime, "_load_model", return_value=(self.frontend, self.model))
        loader.start()
        self.addCleanup(loader.stop)

    def test_partial_frames_only_pad_on_right_and_crop_back_to_source(self):
        wave = torch.linspace(-.9, .9, 13 * 960).unsqueeze(0)
        self.model.tts.return_value = iter([{"tts_speech": wave}])
        rate, samples = runtime.convert(self.source, self.reference)
        self.assertEqual(rate, 24000)
        src, ref, frontend_rate = self.frontend.frontend_vc.call_args.args
        self.assertEqual(frontend_rate, rate)
        self.assertEqual(src.shape, (1, 13 * 960))
        self.assertEqual(ref.shape, (1, 26 * 960))
        self.assertTrue((src[:, :12001] == .125).all() and (src[:, 12001:] == 0).all())
        self.assertTrue((ref[:, :24480] == .375).all() and (ref[:, 24480:] == 0).all())
        self.model.tts.assert_called_once_with(source_speech_token=self.tokens, stream=False, speed=1.0)
        np.testing.assert_array_equal(samples, wave[0, :12001].numpy())

    def test_missing_source_tokens_never_fall_back_to_tts(self):
        self.frontend.frontend_vc.return_value = {"source_speech_token": self.tokens[:, :0]}
        with self.assertRaisesRegex(RuntimeError, "speech tokens"):
            runtime.convert(self.source, self.reference)
        self.model.tts.assert_not_called()

    def test_request_overrides_reach_the_decoder_and_restore_after_failure(self):
        observed = []

        class Decoder(torch.nn.Module):
            inference_cfg_rate = .7

            def forward(self, *, n_timesteps):
                observed.append((self.inference_cfg_rate, n_timesteps))

        decoder = Decoder()
        self.model.flow.decoder = decoder

        def generate(**kwargs):
            decoder(n_timesteps=10)
            if len(observed) == 3:
                raise RuntimeError("decoder failure")
            yield {"tts_speech": torch.zeros(1, 13 * 960)}

        self.model.tts.side_effect = generate
        runtime.convert(self.source, self.reference, cosy_guidance=0., cosy_steps=30)
        runtime.convert(self.source, self.reference)
        with self.assertRaisesRegex(RuntimeError, "decoder failure"):
            runtime.convert(self.source, self.reference, cosy_guidance=2., cosy_steps=5)
        runtime.convert(self.source, self.reference, cosy_steps=20)
        runtime.convert(self.source, self.reference, cosy_guidance=.4)
        runtime.convert(self.source, self.reference)
        self.assertEqual(observed, [(0., 30), (.7, 10), (2., 5), (.7, 20), (.4, 10), (.7, 10)])

    def test_invalid_flow_options_fail_before_inference(self):
        for options in ({"cosy_guidance": -.1}, {"cosy_guidance": np.nan}, {"cosy_guidance": 2.1},
                        {"cosy_steps": 4}, {"cosy_steps": 31}, {"cosy_steps": 6.5}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                runtime.convert(self.source, self.reference, **options)
        self.frontend.frontend_vc.assert_not_called()

    def test_reject_short_or_nonfinite_output(self):
        for wave in (torch.zeros(1, 12000), torch.full((1, 13 * 960), torch.nan)):
            self.model.tts.return_value = iter([{"tts_speech": wave}])
            with self.assertRaisesRegex(RuntimeError, "waveform"):
                runtime.convert(self.source, self.reference)

    def test_wrong_input_rate_rejected(self):
        sf.write(self.reference, np.ones(16000), 16000)
        with self.assertRaisesRegex(ValueError, "24 kHz"):
            runtime.convert(self.source, self.reference)
