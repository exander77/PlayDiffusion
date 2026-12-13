import io
import unittest
from unittest.mock import Mock, call, patch

import numpy as np
import soundfile as sf
import torch
from chatterbox.mtl_tts import SUPPORTED_LANGUAGES
from fastapi import UploadFile

import runtime
import service


class MultilingualTests(unittest.TestCase):
    def test_splits_long_cjk_passages_without_losing_characters(self):
        source = "おはようございます。" + "こんにちは" * 50
        parts = list(runtime._phrases(source, "ja"))
        self.assertEqual(parts[0], "おはようございます。")
        self.assertEqual("".join(parts), source)
        self.assertTrue(all(0 < len(part) <= 80 for part in parts))

    def test_reference_encoded_once_for_long_request(self):
        first, second = "Bonjour! " * 22, "Nous sommes très heureux de vous accueillir en France."
        buffer = io.BytesIO()
        sf.write(buffer, np.sin(np.arange(48000)) / 8, 24000, format="WAV")
        buffer.seek(0)
        model = Mock(sr=24000)
        model.generate.side_effect = [torch.tensor([[.1, .2]]), torch.tensor([[.3, .4]])]
        with patch.object(runtime, "_load_model", return_value=model):
            output = service.synthesize(UploadFile(buffer, filename="sample.wav"), first + second, "", "French")
        model.prepare_conditionals.assert_called_once()
        self.assertEqual(model.generate.call_args_list, [call(first.strip(), language_id="fr"),
                                                         call(second, language_id="fr")])
        self.assertIsNone(model.conds)
        with sf.SoundFile(io.BytesIO(output.body)) as wav:
            self.assertEqual((wav.samplerate, wav.channels, wav.subtype), (24000, 1, "FLOAT"))
            np.testing.assert_array_equal(wav.read(), np.float32([.1, .2, .3, .4]))

    def test_each_language_is_sent_to_the_model_by_code(self):
        model = Mock(sr=24000)
        model.generate.return_value = torch.ones(1, 23)
        with patch.object(runtime, "_load_model", return_value=model):
            for code, language in SUPPORTED_LANGUAGES.items():
                with self.subTest(language=language):
                    runtime.synthesize("Hello!", "voice.wav", "unused words", language)
                    model.generate.assert_called_with("Hello!", language_id=code)

    def test_unsupported_language_and_blank_text_rejected_before_weights(self):
        with patch.object(runtime, "_load_model") as load:
            for language, text in [("Czech", "Ahoj!"), ("English", " "), ("English", "a" * 241)]:
                with self.subTest(language=language), self.assertRaises(ValueError):
                    runtime.synthesize(text, "voice.wav", "", language)
            load.assert_not_called()

    def test_speaker_cleared_on_failure(self):
        model = Mock()
        model.generate.side_effect = RuntimeError("model error")
        with patch.object(runtime, "_load_model", return_value=model):
            with self.assertRaises(RuntimeError):
                runtime.synthesize("Guten Morgen!", "voice.wav", "", "German")
            self.assertIsNone(model.conds)
