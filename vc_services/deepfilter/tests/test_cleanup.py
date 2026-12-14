"""Mount this directory at /tests in the worker and run python -m unittest discover -s /tests."""

import io
import shutil
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
from fastapi import HTTPException, UploadFile

import service


def upload(data, rate=service.RATE):
    buffer = io.BytesIO()
    sf.write(buffer, data, rate, format="WAV", subtype="FLOAT")
    buffer.seek(0)
    return UploadFile(buffer, filename="unused.wav")


class CleanupTests(unittest.TestCase):
    def test_bad_audio_is_rejected_before_inference(self):
        x = np.ones(1200)
        with patch.object(service.subprocess, "run") as run:
            for audio in (
                upload(x, 24000), upload(np.column_stack((x, x))), upload(x[:0]),
                upload(x * np.nan), upload(np.zeros(service.MAX_FRAMES + 1)),
                UploadFile(io.BytesIO(b"bad")),
            ):
                with self.assertRaises(HTTPException) as error:
                    service.enhance(audio)
                self.assertEqual(error.exception.status_code, 422)
            run.assert_not_called()

    def test_rejects_unexpected_model_length_instead_of_trimming(self):
        def malformed_output(command, **kwargs):
            output = Path(command[-2])
            output.mkdir()
            sf.write(output / Path(command[-1]).name, np.zeros(961), service.RATE)

        with patch.object(service.subprocess, "run", side_effect=malformed_output):
            with self.assertLogs(level="ERROR"), self.assertRaises(HTTPException) as error:
                service.enhance(upload(np.ones(481)))
        self.assertEqual(error.exception.status_code, 500)
        self.assertIn("Expected 960 mono frames", error.exception.detail)

    @unittest.skipUnless(shutil.which("deep-filter"), "Requires the DeepFilterNet3 executable")
    def test_native_model_preserves_duration_and_both_ends(self):
        # A modulated noisy tone gives an unambiguous correlation peak.
        n = 15 * service.RATE
        t = np.arange(n) / service.RATE
        phase = 2 * np.pi * (135 * t + 20 * t**2 + .5 * np.sin(6 * np.pi * t))
        tone = .45 * np.sin(phase) + .25 * np.sin(3 * phase) + .09 * np.cos(7 * phase)
        samples = tone + np.random.default_rng(42).normal(0, .04, n)
        for size in (1, 479, 480, 481, 48013, n):
            with self.subTest(frames=size):
                response = service.enhance(upload(samples[:size]))
                self.assertEqual(response.media_type, "audio/wav")
                with sf.SoundFile(io.BytesIO(response.body)) as result:
                    self.assertEqual((result.samplerate, result.channels, result.subtype), (48000, 1, "FLOAT"))
                    self.assertEqual(len(result), size)
                    y = result.read()
                self.assertTrue(np.isfinite(y).all())
                self.assertGreater(np.max(np.abs(y[-480:])), .01)
                if size > 10000:
                    self.assertLess(np.std(y), .7 * np.std(samples[:size]))
                    for start in (0, size - 10000):
                        x_part = tone[start:start + 10000]
                        y_part = y[start:start + 10000]
                        lag = np.argmax(np.correlate(x_part, y_part, "full")) - len(y_part) + 1
                        self.assertEqual(lag, 0)
