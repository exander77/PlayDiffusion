import io
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
from fastapi import HTTPException, UploadFile

import service


def upload(data, rate=24000):
    buffer = io.BytesIO()
    sf.write(buffer, np.asarray(data, dtype=np.float32), rate, format="WAV", subtype="FLOAT")
    buffer.seek(0)
    return UploadFile(buffer, filename="unused.wav")


class ServiceTests(unittest.TestCase):
    def test_synthesis_passes_exact_reference_and_keeps_model_rate(self):
        source = .2 * np.sin(np.arange(24000, dtype=np.float32))
        with patch.object(service.runtime, "synthesize") as synthesize:
            self.assertEqual(service.health(), {"status": "ok"})
            synthesize.assert_not_called()
            paths = []

            def render(text, path, transcript, language):
                paths.append(Path(path))
                voice, sr = sf.read(path, dtype="float32")
                self.assertEqual(sr, 24000)
                np.testing.assert_array_equal(voice, source)
                self.assertEqual((text, transcript, language), ("Škola", "Dobrý den", "Czech"))
                return 44100, voice

            synthesize.side_effect = render
            response = service.synthesize(upload(source), " Škola ", "Dobrý den", "Czech")
            self.assertFalse(paths[0].exists())
            self.assertEqual(response.media_type, "audio/wav")
            with sf.SoundFile(io.BytesIO(response.body)) as audio:
                self.assertEqual((audio.samplerate, audio.channels, audio.subtype), (44100, 1, "FLOAT"))
                np.testing.assert_array_equal(audio.read(dtype="float32"), source)

    def test_empty_text_and_bad_references_do_not_load_a_model(self):
        with patch.object(service.runtime, "synthesize") as render:
            for ref in (upload(np.ones(24000)), upload(np.arange(10)), upload(np.ones((24000, 2))),
                        upload(np.ones(31 * 24000)), upload(np.full(24000, np.nan)),
                        UploadFile(io.BytesIO(b"bad wav"))):
                with self.assertRaises(HTTPException) as result:
                    service.synthesize(ref, "Hello")
                self.assertEqual(result.exception.status_code, 422)
            with self.assertRaises(HTTPException):
                service.synthesize(upload(np.arange(24000)), "   ")
            render.assert_not_called()

    def test_service_preserves_actionable_input_errors(self):
        with patch.object(service.runtime, "synthesize", side_effect=ValueError("Choose a longer clip")):
            with self.assertRaises(HTTPException) as result:
                service.synthesize(upload(np.arange(24000)), "Hello")
            self.assertEqual(result.exception.status_code, 422)
            self.assertEqual(result.exception.detail, "Choose a longer clip")
