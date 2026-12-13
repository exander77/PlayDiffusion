import io
import unittest
from unittest.mock import Mock, call, patch

import numpy as np
import soundfile as sf
import torch
from fastapi import HTTPException, UploadFile

import runtime
import service


def voice(seconds=6):
    buffer = io.BytesIO()
    sf.write(buffer, np.sin(np.arange(seconds * 16000) * 0.1) / 8, 16000, format="WAV")
    buffer.seek(0)
    return UploadFile(buffer, filename="reference.wav")


class TurboTests(unittest.TestCase):
    def test_long_text_keeps_words_and_tags_intact(self):
        text = "Really? " + "One last [chuckle] line " * 30 + "for tonight."
        phrases = list(runtime._phrases(text))
        self.assertEqual(phrases[0], "Really?")
        self.assertTrue(all(0 < len(phrase) <= 240 for phrase in phrases))
        self.assertEqual(" ".join(phrases), text)

    def test_request_encodes_once_and_preserves_every_output_sample(self):
        model = Mock(sr=24000)
        first = "What a day! [laugh] " + "What a day! " * 14
        last = "Then we walk to the river and wait to see if the fish are biting."
        model.generate.side_effect = [torch.tensor([[0.101, 0.202]]), torch.tensor([[0.303, 0.404]])]
        with patch.object(runtime, "_load_model", return_value=model):
            output = service.synthesize(voice(), first + last, "", "English")
        model.prepare_conditionals.assert_called_once()
        self.assertEqual(model.generate.call_args_list, [call(first.strip()), call(last)])
        self.assertIsNone(model.conds)
        with sf.SoundFile(io.BytesIO(output.body)) as wav:
            self.assertEqual((wav.samplerate, wav.channels, wav.subtype), (24000, 1, "FLOAT"))
            np.testing.assert_array_equal(wav.read(), np.float32([.101, .202, .303, .404]))

    def test_invalid_requests_rejected_before_loading_weights(self):
        with patch.object(runtime, "_load_model") as load:
            for seconds, language, text in [(5, "English", "Hello"), (6, "Czech", "Ahoj"),
                                            (7, "English", "z" * 250)]:
                with self.subTest(seconds=seconds):
                    with self.assertRaises(HTTPException) as error:
                        service.synthesize(voice(seconds), text, "", language)
                    self.assertEqual(error.exception.status_code, 422)
            load.assert_not_called()

    def test_speaker_is_forgotten_after_failure(self):
        model = Mock(sr=24000)
        model.generate.side_effect = RuntimeError("model error")
        with patch.object(runtime, "_load_model", return_value=model):
            with self.assertRaises(RuntimeError):
                runtime.synthesize("Hello!", voice().file, "", "Auto")
        self.assertIsNone(model.conds)
