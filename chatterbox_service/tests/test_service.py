import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch
from fastapi import HTTPException, UploadFile

import runtime
import service


def upload(data, rate=24000):
    buffer = io.BytesIO()
    sf.write(buffer, data, rate, format="WAV", subtype="FLOAT")
    buffer.seek(0)
    return UploadFile(buffer, filename="unused.wav")


class ServiceTests(unittest.TestCase):
    def test_native_mono_float_round_trip_and_reference_alignment(self):
        source = np.sin(np.arange(3200, dtype=np.float32)) * 0.125
        reference = np.column_stack((source, source * 0.5))
        rendered = torch.tensor([[0.12345678, -0.9812345]])

        class Model:
            sr = 24000
            ref_dict = None

            def generate(model, path, target_voice_path):
                self.assertTrue(torch.is_inference_mode_enabled())
                original, sr = sf.read(path, dtype="float32")
                self.assertEqual(sr, 16000)
                np.testing.assert_array_equal(original, source)
                aligned, sr = sf.read(target_voice_path, dtype="float32")
                self.assertEqual(sr, 24000)
                self.assertEqual(len(aligned), 3840)
                np.testing.assert_array_equal(aligned[:3200], reference.mean(axis=1))
                np.testing.assert_array_equal(aligned[3200:], 0)
                model.ref_dict = {"voice": "request-specific embedding"}
                return rendered

        model = Model()
        with patch.object(runtime, "_load_model", return_value=model) as load:
            self.assertEqual(service.health(), {"status": "ok"})
            load.assert_not_called()
            response = service.convert_wav(upload(source, 16000), upload(reference))
            load.assert_called_once_with()
        self.assertIsNone(model.ref_dict)
        self.assertEqual(response.media_type, "audio/wav")
        with sf.SoundFile(io.BytesIO(response.body)) as output:
            self.assertEqual((output.samplerate, output.channels, output.subtype), (24000, 1, "FLOAT"))
            np.testing.assert_array_equal(output.read(dtype="float32"), rendered.numpy()[0])

    def test_reference_duration_cap_and_resampling(self):
        with tempfile.TemporaryDirectory() as directory:
            long_reference = upload(np.zeros(15 * 16000, dtype=np.float32), rate=16000)
            path = service._save_wav(long_reference, directory, "reference")
            with sf.SoundFile(path) as reference:
                self.assertEqual((reference.frames, reference.samplerate), (240000, 24000))

    def test_rejects_bad_wav_before_loading_weights(self):
        valid = upload(np.ones(2400, dtype=np.float32))
        bad = UploadFile(io.BytesIO(b"missing WAV header"))
        with patch.object(runtime, "_load_model") as load:
            with self.assertRaises(HTTPException) as error:
                service.convert_wav(bad, valid)
            self.assertEqual(error.exception.status_code, 422)
            with tempfile.TemporaryDirectory() as directory, self.assertRaises(HTTPException):
                service._save_wav(upload(np.full(2400, np.nan, dtype=np.float32)), Path(directory), "reference")
            load.assert_not_called()
