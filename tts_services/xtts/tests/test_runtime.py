import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

import runtime


class XttsRuntimeTests(unittest.TestCase):
    def test_license_required_before_download(self):
        runtime._load_model.cache_clear()
        with patch.dict(os.environ, COQUI_TOS_AGREED="0"), patch("huggingface_hub.snapshot_download") as download:
            with self.assertRaisesRegex(ValueError, "COQUI_TOS_AGREED"):
                runtime.synthesize("Hello!", "voice.wav", "", "English")
            download.assert_not_called()

    def test_unrecognized_language_does_not_load_model(self):
        with patch.object(runtime, "_load_model") as load:
            with self.assertRaisesRegex(ValueError, "language"):
                runtime.synthesize("Hello!", "voice.wav", "", "Auto")
            load.assert_not_called()

    def test_language_and_reference_selection(self):
        from TTS.tts.configs.xtts_config import XttsConfig

        with patch.object(runtime, "_load_model") as load, patch("runtime.sf.read") as read:
            read.return_value = (np.ones((24000, 1), dtype=np.float32), 24000)
            model = load.return_value
            model.device = "cpu"
            model.config = XttsConfig()
            model.inference.return_value = {"wav": np.array([-.125, .5])}
            rate, audio = runtime.synthesize("Dobré ráno!", "a.wav", "unused", "Czech")
            self.assertEqual(read.call_args.args[0], "a.wav")
            self.assertEqual(model.get_speaker_embedding.call_args.args[0].shape, (1, 22050))
            self.assertEqual(model.inference.call_args.args[:2], ("Dobré ráno!", "cs"))
            self.assertTrue(model.inference.call_args.kwargs["enable_text_splitting"])
            model.gpt.gpt_inference.store_prefix_emb.assert_called_once_with(None)
            self.assertEqual(rate, 24000)
            self.assertEqual(audio.dtype, np.float32)
            np.testing.assert_array_equal(audio, [-.125, .5])
            runtime.synthesize("你好！", "b.wav", "", "Chinese")
            self.assertEqual(read.call_args.args[0], "b.wav")
            self.assertEqual(model.inference.call_args.args[:2], ("你好！", "zh-cn"))

    def test_offline_coqui_language_frontends(self):
        from TTS.tts.layers.xtts.tokenizer import VoiceBpeTokenizer, split_sentence

        tokenizer = VoiceBpeTokenizer()
        self.assertEqual(set(runtime.LANGUAGES.values()), {"zh-cn" if code == "zh" else code
                                                           for code in tokenizer.char_limits})
        for code, text in [("cs", "Dobré ráno!"), ("zh", "早上好。"), ("ja", "おはよう。"), ("ko", "안녕하세요.")]:
            with self.subTest(code=code):
                self.assertTrue(tokenizer.preprocess_text(text, code))
                self.assertGreater(len(split_sentence((text + " ") * 20, code, 40)), 1)

    def test_synthetic_checkpoint_and_reference_through_untrained_coqui_network(self):
        """Exercise checkpoint loading, speaker encoder, language model and vocoder without licensed weights."""
        import torch
        from tokenizers import Tokenizer, models
        from TTS.tts.configs.xtts_config import XttsArgs, XttsConfig
        from TTS.tts.models.xtts import Xtts

        args = XttsArgs(gpt_n_model_channels=64, gpt_n_heads=2, gpt_layers=1,
                        gpt_use_perceiver_resampler=True, gpt_max_audio_tokens=14,
                        decoder_input_dim=64, gpt_number_text_tokens=32,
                        gpt_start_text_token=30, gpt_stop_text_token=31)
        with torch.random.fork_rng(devices=[]), tempfile.TemporaryDirectory() as work:
            torch.manual_seed(7)
            directory = Path(work)
            vocab = {token: i for i, token in enumerate(["[UNK]", "[cs]ahoj."] + list("abcdefghijklmnopqrstuvwxyz.!") +
                                                      ["[START]", "[STOP]"])}
            Tokenizer(models.WordLevel(vocab, unk_token="[UNK]")).save(str(directory / "vocab.json"))
            config = XttsConfig(model_args=args)
            config.save_json(str(directory / "config.json"))
            torch.save({"model": Xtts(config).state_dict()}, directory / "model.pth")
            model = runtime._restore_model(directory)
            path = directory / "reference.wav"
            sf.write(path, .1 * np.sin(np.arange(24000, dtype=np.float32)), 24000, subtype="FLOAT")
            with patch.object(runtime, "_load_model", return_value=model):
                rate, audio = runtime.synthesize("Ahoj.", str(path), "", "Czech")
            self.assertEqual(rate, 24000)
            self.assertEqual(audio.ndim, 1)
            self.assertTrue(np.isfinite(audio).all() and audio.any())
            self.assertIsNone(model.gpt.gpt_inference.cached_prefix_emb)
