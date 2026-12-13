import io
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch
from fastapi import HTTPException, UploadFile

import runtime
import service


def upload(samples, rate=runtime.RATE):
    buffer = io.BytesIO()
    sf.write(buffer, samples, rate, format="WAV", subtype="FLOAT")
    buffer.seek(0)
    return UploadFile(buffer, filename="unused.wav")


class Vevo2Tests(unittest.TestCase):
    def test_only_timbre_transfer_and_preserve_every_sample(self):
        source = np.sin(np.arange(11527, dtype=np.float32)) * .2
        reference = np.cos(np.arange(24012, dtype=np.float32)) * .3

        def inference(*, src_wav_path, timbre_ref_wav_path, use_pitch_shift, flow_matching_steps):
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertFalse(use_pitch_shift)
            self.assertEqual(flow_matching_steps, 32)
            for path, data in ((src_wav_path, source), (timbre_ref_wav_path, reference)):
                wave, rate = sf.read(path, dtype="float32")
                self.assertEqual(rate, 24000)
                self.assertEqual(len(wave) % 1920, 0)
                np.testing.assert_array_equal(wave[:len(data)], data)
                np.testing.assert_array_equal(wave[len(data):], 0)
            return torch.from_numpy(sf.read(src_wav_path, dtype="float32")[0])[None] * .5

        with patch.object(runtime, "_load_model") as load:
            load.return_value.inference_fm.side_effect = inference
            response = service.convert_wav(upload(source), upload(reference))
            load.return_value.inference_fm.assert_called_once()
        samples, rate = sf.read(io.BytesIO(response.body), dtype="float32")
        self.assertEqual(rate, runtime.RATE)
        np.testing.assert_array_equal(samples, source * .5)

    def test_invalid_rate_fails_before_weight_download(self):
        with patch.object(runtime, "_load_model") as load, self.assertRaises(HTTPException) as error:
            service.convert_wav(upload(np.ones(1920), 16000), upload(np.ones(24000)))
        self.assertEqual(error.exception.status_code, 422)
        load.assert_not_called()

    def test_missing_or_nonfinite_frame_is_rejected(self):
        for bad in (torch.zeros(1, 1920), torch.full((1, 3840), float("nan"))):
            with patch.object(runtime, "_load_model") as load:
                load.return_value.inference_fm.return_value = bad
                with self.assertRaises(HTTPException) as error:
                    service.convert_wav(upload(np.ones(3840)), upload(np.ones(24000)))
                self.assertEqual(error.exception.status_code, 500)
