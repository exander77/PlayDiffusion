import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import patch

import torch

from playdiffusion import InpaintInput, PlayDiffusion, RVCInput, TTSInput


class LazyModelsTests(unittest.TestCase):
    def setUp(self):
        self.download = self.enterContext(patch("huggingface_hub.hf_hub_download",
                                                side_effect=lambda repo_id, filename: f"/{repo_id}/{filename}"))
        self.engine = PlayDiffusion("cpu")
        self.download.assert_not_called()
        names = ("tokenizer", "speech_tokenizer", "voice_encoder", "vocoder", "inpainter")
        self.loaders = {name: self.enterContext(patch.object(self.engine.mm, f"load_{name}")) for name in names}
        self.loaders["voice_encoder"].return_value.return_value = torch.zeros(1)
        self.loaders["inpainter"].return_value.generate.return_value = torch.zeros((1, 10))
        self.loaders["vocoder"].return_value.output_frequency = 16000
        self.loaders["vocoder"].return_value.return_value = torch.zeros((1, 3200))
        self.enterContext(patch("playdiffusion.inference.get_vocoder_embedding",
                                side_effect=lambda _, manager: manager.voice_encoder()))
        self.enterContext(patch("playdiffusion.inference.load_audio", return_value=(torch.zeros(16000), 16000)))

    def test_f5_skips_every_playdiffusion_file(self):
        request = InpaintInput(audio="input.wav", input_text="old", output_text="new", inpaint_backend="f5-tts")
        with patch("playdiffusion.local_inpaint.inpaint_local") as f5:
            self.engine.inpaint(request)
            f5.assert_called_once_with(None, request, device=self.engine.device)
        self.download.assert_not_called()

    def test_tts_and_voice_conversion_only_load_required_components_once(self):
        tts = TTSInput(voice="voice.wav", output_text="Good morning.")
        for _ in range(2):
            self.engine.tts(tts)
        self.assertEqual(self.download.call_count, 5)
        self.assertNotIn("xlsr2_1b_v2_custom.pt", [c.kwargs["filename"] for c in self.download.call_args_list])
        self.loaders["speech_tokenizer"].assert_not_called()
        self.engine.rvc(RVCInput(source_speech="input.wav", target_voice="voice.wav"))
        # Both the vocoder and speech tokenizer use the same k-means file.
        self.assertEqual(self.download.call_count, 6)
        for loader in self.loaders.values():
            loader.assert_called_once()

    def test_voice_conversion_skips_text_tokenizer_and_inpainter(self):
        self.engine.rvc(RVCInput(source_speech="input.wav", target_voice="voice.wav"))
        self.assertEqual(self.download.call_count, 4)
        self.loaders["tokenizer"].assert_not_called()
        self.loaders["inpainter"].assert_not_called()

    def test_explicit_preset_still_resolves_custom_paths(self):
        preset = self.engine.load_preset(hf_repo_id="test/preset", tokenizer_path="custom.json")
        self.assertEqual(self.download.call_count, 6)
        self.assertEqual(preset["tokenizer"]["vocab_file"], "/test/preset/custom.json")
        self.assertEqual(preset["speech_tokenizer"]["sample_rate"], 16000)

    def test_concurrent_first_use_after_a_failure_retries_once(self):
        loader = self.loaders["inpainter"]
        loader.side_effect = [OSError("interrupted"), object()]
        with self.assertRaises(OSError):
            _ = self.engine.mm.inpainter
        gate = Barrier(4)

        def load():
            gate.wait(timeout=5)
            return self.engine.mm.inpainter

        with ThreadPoolExecutor(4) as pool:
            requests = [pool.submit(load) for _ in range(4)]
            self.assertTrue(all(f.result() is self.engine.mm.inpainter for f in requests))
        self.assertEqual(loader.call_count, 2)
