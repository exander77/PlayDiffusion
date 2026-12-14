"""Run with python -m unittest discover -s /tests in the service image. No weights needed."""

import io
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch
from fastapi import HTTPException, UploadFile

import service


def upload(data, rate=service.RATE):
    buffer = io.BytesIO()
    sf.write(buffer, data, rate, format="WAV", subtype="FLOAT")
    buffer.seek(0)
    return UploadFile(buffer, filename="speech.wav")


class ResembleEnhanceTests(unittest.TestCase):
    def test_round_trip_preserves_first_and_last_sample_for_short_and_long_clips(self):
        def inference(model, samples, rate, device):
            self.assertGreaterEqual(len(samples), rate // 2)
            return samples / 2, rate

        with patch.object(service, "_load", return_value=(None, "cpu")), patch.object(service, "inference", inference):
            for frames in (123, service.RATE - 1, 15 * service.RATE):
                samples = np.linspace(-0.2, 0.2, frames, dtype=np.float32)
                response = service.enhance(upload(samples))
                self.assertEqual(response.media_type, "audio/wav")
                output, rate = sf.read(io.BytesIO(response.body), dtype="float32")
                self.assertEqual(rate, service.RATE)
                np.testing.assert_array_equal(output, samples / 2)

    def test_comparisons_start_with_the_same_model_noise(self):
        def inference(model, samples, rate, device):
            return torch.randn_like(samples), rate

        with patch.object(service, "_load", return_value=(None, "cpu")), patch.object(service, "inference", inference):
            samples = np.ones(4096, dtype=np.float32)
            np.testing.assert_array_equal(service._restore(samples), service._restore(samples))

    def test_invalid_uploads_are_rejected_before_loading_weights(self):
        with patch.object(service, "_load") as load:
            for invalid in (
                UploadFile(io.BytesIO(b"invalid")),
                upload(np.zeros(0)),
                upload(np.zeros((1200, 2))),
                upload(np.zeros(1200), 16000),
                upload(np.zeros(15 * service.RATE + 1)),
                upload(np.array([np.nan])),
            ):
                with self.assertRaises(HTTPException) as error:
                    service.enhance(invalid)
                self.assertEqual(error.exception.status_code, 422)
            load.assert_not_called()

    def test_invalid_model_output_is_rejected(self):
        samples = np.ones(service.RATE, dtype=np.float32)
        with patch.object(service, "_load", return_value=(None, "cpu")):
            for result, rate in (
                (torch.ones(service.RATE), 16000),
                (torch.ones(service.RATE - 1), service.RATE),
                (torch.ones((1, service.RATE)), service.RATE),
                (torch.full((service.RATE,), torch.nan), service.RATE),
            ):
                with patch.object(service, "inference", return_value=(result, rate)), self.assertRaises(RuntimeError):
                    service._restore(samples)
