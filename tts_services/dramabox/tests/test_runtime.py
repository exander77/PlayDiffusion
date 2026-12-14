"""Offline checks for the DramaBox image, with no model downloads."""

import io
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
import torch
from fastapi.testclient import TestClient

import runtime
import service
from src import inference_server


class RuntimeTests(unittest.TestCase):
    def test_upstream_model_files_and_explicit_audio_only_server(self):
        runtime._load.cache_clear()
        self.addCleanup(runtime._load.cache_clear)
        with patch("torch.cuda.is_available", return_value=True), \
                patch.object(runtime, "hf_hub_download", side_effect=["dit", "audio"]) as download, \
                patch.object(runtime, "snapshot_download", return_value="gemma") as snapshot, \
                patch.object(inference_server, "TTSServer") as server, \
                patch("perth.PerthImplicitWatermarker"):
            self.assertIs(runtime._load(), runtime._load())
        self.assertEqual([x.args[1] for x in download.call_args_list],
                         ["dramabox-dit-v1.safetensors", "dramabox-audio-components.safetensors"])
        for call in [*download.call_args_list, snapshot.call_args]:
            self.assertRegex(call.kwargs["revision"], r"^[0-9a-f]{40}$")
        self.assertNotIn("*.py", snapshot.call_args.kwargs["allow_patterns"])
        server.assert_called_once_with(checkpoint="dit", full_checkpoint="audio", gemma_root="gemma",
                                       device="cuda", dtype="bf16", bnb_4bit=True, compile_model=False)

    def test_short_render_preserves_directions_seed_and_duration_and_marks_mono(self):
        server, marker = Mock(), Mock()
        marker.apply_watermark.side_effect = lambda samples, sample_rate: samples + .01
        server.generate.return_value = (torch.tensor([[.4, .5], [.2, .3]]), 48000)
        prompt = 'She whispers, "Goodnight."'
        with patch.object(runtime, "_load", return_value=(server, marker)):
            rate, audio = runtime.synthesize(prompt, "voice.wav", 2.8, 0)
        self.assertEqual(rate, 48000)
        np.testing.assert_allclose(audio, [.31, .41], atol=1e-6)
        server.generate.assert_called_once_with(prompt, voice_ref="voice.wav", seed=0,
                                                gen_duration=2.8, denoise_ref=False)
        server.generate_long.assert_not_called()
        self.assertEqual(marker.apply_watermark.call_args.kwargs["sample_rate"], 48000)
        self.assertEqual(len(marker.apply_watermark.call_args.args[0]), 480)

    def test_long_automatic_prompt_uses_chunking(self):
        server, marker = Mock(), Mock()
        server.generate_long.return_value = (torch.ones(2, 64), 48000)
        marker.apply_watermark.side_effect = lambda samples, sample_rate: samples
        with patch.object(runtime, "_load", return_value=(server, marker)), \
                patch.object(inference_server, "estimate_duration", return_value=49):
            runtime.synthesize("long", None, 0, 42)
        server.generate.assert_not_called()
        server.generate_long.assert_called_once_with("long", voice_ref=None, seed=42, denoise_ref=False)

    def test_real_perth_watermarker_keeps_48khz_partial_frames(self):
        from perth import PerthImplicitWatermarker

        server = Mock()
        waveform = .2 * torch.sin(torch.arange(48076) * .1)
        server.generate.return_value = (waveform[None], 48000)
        with patch.object(runtime, "_load", return_value=(server, PerthImplicitWatermarker())):
            rate, result = runtime.synthesize('"Hello."', None, 1, 0)
        self.assertEqual((rate, len(result)), (48000, len(waveform)))
        self.assertFalse(np.array_equal(waveform.numpy(), result))

    def test_bad_output_stops_before_watermark(self):
        server, marker = Mock(), Mock()
        server.generate.return_value = (torch.tensor([[float("nan")]]), 48000)
        with patch.object(runtime, "_load", return_value=(server, marker)), self.assertRaises(RuntimeError):
            runtime.synthesize("x", None, 1, 0)
        marker.apply_watermark.assert_not_called()


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(service.app)
        self.addCleanup(self.client.close)
        self.tone = .2 * np.sin(.1 * np.arange(24000, dtype="float32"))

    def reference(self, seconds=3, stereo=False, silent=False):
        data = np.tile(self.tone, seconds)
        if silent:
            data[:] = 0
        if stereo:
            data = np.column_stack((data, data))
        buffer = io.BytesIO()
        sf.write(buffer, data, 24000, format="WAV", subtype="FLOAT")
        return {"reference": ("prompt.wav", buffer.getvalue(), "audio/wav")}

    def test_prompt_without_a_reference(self):
        with patch.object(runtime, "synthesize", return_value=(24000, self.tone)) as render:
            self.assertEqual(self.client.get("/health").status_code, 200)
            result = self.client.post("/synthesize", data={"text": '  "Hi!" '})
        self.assertEqual(result.status_code, 200)
        render.assert_called_once_with('"Hi!"', None, 0, 42)
        audio, rate = sf.read(io.BytesIO(result.content))
        self.assertEqual(rate, 24000)
        np.testing.assert_array_equal(audio, self.tone)

    def test_reference_is_provided_only_during_synthesis(self):
        def generate(text, path, duration, seed):
            self.assertEqual((text, duration, seed), ('"Hi!"', 3.5, 0))
            self.assertEqual(sf.info(path).duration, 10)
            return 24000, self.tone

        with patch.object(runtime, "synthesize", side_effect=generate) as render:
            response = self.client.post("/synthesize", data={"text": '"Hi!"', "duration": 3.5, "seed": 0},
                                        files=self.reference(12))
        self.assertEqual(response.status_code, 200)
        self.assertFalse(Path(render.call_args.args[1]).exists())

    def test_invalid_requests_do_not_load_the_model(self):
        with patch.object(runtime, "synthesize") as render:
            for data in ({"text": " "}, {"duration": -1}, {"duration": .5}, {"duration": 46}, {"seed": -2}):
                response = self.client.post("/synthesize", data={"text": '"Hi!"', **data})
                self.assertEqual(response.status_code, 422)
            for files in (self.reference(1), self.reference(stereo=True), self.reference(silent=True),
                          {"reference": ("prompt.wav", b"bad", "audio/wav")}):
                self.assertEqual(self.client.post("/synthesize", data={"text": '"Hi!"'}, files=files).status_code, 422)
        render.assert_not_called()
