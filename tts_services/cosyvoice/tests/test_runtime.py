"""Run with python -m unittest discover -s tests in the CosyVoice TTS image."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
import torch

import runtime


class CheckpointTests(unittest.TestCase):
    def test_selects_only_the_requested_language_model_at_the_pinned_revision(self):
        for variant, name in (("base", "llm.pt"), ("rl", "llm.rl.pt")):
            with self.subTest(variant=variant), patch.dict(
                os.environ, COSYVOICE_TTS_VARIANT=variant, COSYVOICE_TTS_MODEL_DIR=""
            ), patch("huggingface_hub.hf_hub_download") as download:
                download.side_effect = lambda repo, filename, revision: "/cache/" + filename
                self.assertEqual(runtime._checkpoint(), (Path("/cache"), name))
                files = []
                for args, kwargs in download.call_args_list:
                    self.assertEqual(args, ("FunAudioLLM/Fun-CosyVoice3-0.5B-2512",))
                    self.assertEqual(kwargs["revision"], "29e01c4e8d000f4bcd70751be16fa94bf3d85a18")
                    files.append(kwargs["filename"])
                self.assertEqual(set(files) & {"llm.pt", "llm.rl.pt"}, {name})
                self.assertIn("CosyVoice-BlankEN/config.json", files)
                self.assertNotIn("CosyVoice-BlankEN/model.safetensors", files)

    def test_local_directory_and_bad_variant_never_fall_back_to_downloads(self):
        with TemporaryDirectory() as root, patch("huggingface_hub.hf_hub_download") as download:
            with patch.dict(os.environ, COSYVOICE_TTS_VARIANT="other"):
                with self.assertRaisesRegex(RuntimeError, "base or rl"):
                    runtime._checkpoint()
            with patch.dict(os.environ, COSYVOICE_TTS_MODEL_DIR=root, COSYVOICE_TTS_VARIANT="rl"):
                with self.assertRaisesRegex(RuntimeError, "missing cosyvoice3.yaml"):
                    runtime._checkpoint()
            download.assert_not_called()

    def test_untrusted_configuration_cannot_instantiate_objects(self):
        with TemporaryDirectory() as root, patch.object(runtime, "_checkpoint", return_value=(Path(root), "llm.pt")):
            Path(root, "cosyvoice3.yaml").write_text("untrusted: !new:example.Unknown {}")
            with patch("hyperpyyaml.load_hyperpyyaml") as load:
                with self.assertRaisesRegex(RuntimeError, "pinned"):
                    runtime._load_model()
                load.assert_not_called()


class SynthesisTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.reference = Path(directory.name) / "reference.wav"
        sf.write(self.reference, np.sin(np.arange(16000)) * .2, 16000, subtype="FLOAT")
        self.frontend = Mock()
        self.model = Mock()
        self.frontend.text_normalize.return_value = ["Bonjour.", "Salut."]
        self.frontend.frontend_zero_shot.return_value = {"prompt_text": "tokens"}
        self.frontend.frontend_cross_lingual.return_value = {"flow_embedding": "embedding"}
        self.model.tts.side_effect = [
            [{"tts_speech": torch.tensor([[.1, .2]])}],
            [{"tts_speech": torch.tensor([[.3]])}],
        ]
        loader = patch.object(runtime, "_load_model", return_value=(self.frontend, self.model))
        self.load = loader.start()
        self.addCleanup(loader.stop)

    def test_zero_shot_conditions_on_transcript_and_resampled_voice(self):
        rate, samples = runtime.synthesize("Bonjour. Salut.", self.reference, " Ma voix. ", "Auto")
        self.assertEqual(rate, 24000)
        self.assertEqual(samples.dtype, np.float32)
        np.testing.assert_allclose(samples, [.1, .2, .3])
        self.frontend.frontend_cross_lingual.assert_not_called()
        calls = self.frontend.frontend_zero_shot.call_args_list
        self.assertEqual([call.args[0] for call in calls], ["Bonjour.", "Salut."])
        for call in calls:
            _, transcript, prompt, sr, speaker = call.args
            self.assertEqual(transcript, "You are a helpful assistant.<|endofprompt|>Ma voix.")
            self.assertEqual((sr, tuple(prompt.shape), speaker), (rate, (1, 24000), ""))
        self.model.tts.assert_called_with(prompt_text="tokens", stream=False, speed=1.0)

    def test_cross_lingual_uses_prefix_on_each_segment_without_prompt_text(self):
        runtime.synthesize("Bonjour. Salut.", self.reference, "", "Cross-lingual")
        self.frontend.frontend_zero_shot.assert_not_called()
        segments = [call.args[0] for call in self.frontend.frontend_cross_lingual.call_args_list]
        self.assertEqual(segments, ["You are a helpful assistant.<|endofprompt|>" + x for x in ("Bonjour.", "Salut.")])
        self.model.tts.assert_called_with(flow_embedding="embedding", stream=False, speed=1.0)

    def test_invalid_requests_fail_before_loading_model(self):
        for mode, transcript in (("Auto", " "), ("English", "Hello"), ("Auto", "<|endofprompt|>Hello")):
            with self.subTest(mode=mode, transcript=transcript), self.assertRaises(ValueError):
                runtime.synthesize("Hi.", self.reference, transcript, mode)
        self.load.assert_not_called()

    def test_empty_normalized_text_does_not_invoke_inference(self):
        self.frontend.text_normalize.return_value = []
        with self.assertRaisesRegex(ValueError, "Enter words"):
            runtime.synthesize("...", self.reference, "Hi.", "Auto")
        self.model.tts.assert_not_called()
