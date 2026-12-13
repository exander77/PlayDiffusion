import io
import socket
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import requests
import soundfile as sf
import uvicorn

import runtime
import service


def wav(samples, rate=22050):
    buffer = io.BytesIO()
    sf.write(buffer, samples, rate, format="WAV", subtype="FLOAT")
    return buffer.getvalue()


class ServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Exercise the actual multipart routes with the sidecar's installed packages.
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        cls.url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(service.app, log_level="error", lifespan="off"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        cls.addClassCleanup(sock.close)
        cls.addClassCleanup(thread.join, 5)
        cls.addClassCleanup(setattr, server, "should_exit", True)
        deadline = time.monotonic() + 5
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.01)
        if not server.started:
            raise RuntimeError("Test server failed to start")

    def test_round_trip_returns_native_float_wav_and_timbre_controls(self):
        source = np.sin(np.arange(6000, dtype=np.float32)) * 0.3
        reference = source[::-1]
        rendered = np.array([0.12345678, -0.9812345], dtype=np.float32)
        paths = []

        class Model:
            def convert_voice_with_streaming(model, **kwargs):
                for key, expected in (("source_audio_path", source), ("target_audio_path", reference)):
                    path = Path(kwargs[key])
                    paths.append(path)
                    audio, rate = sf.read(path, dtype="float32")
                    np.testing.assert_array_equal(audio, expected)
                    self.assertEqual(rate, 24000)
                self.assertEqual(kwargs["diffusion_steps"], 8)
                self.assertEqual(kwargs["similarity_cfg_rate"], 0.9)
                self.assertEqual(kwargs["intelligebility_cfg_rate"], 0.0)
                self.assertEqual(kwargs["length_adjust"], 1.0)
                self.assertFalse(kwargs["convert_style"])
                self.assertFalse(kwargs["anonymization_only"])
                self.assertFalse(kwargs["stream_output"])
                yield None, (22050, rendered)

        with patch.object(runtime, "_load_model", return_value=(Model(), "cpu")) as loader:
            health = requests.get(self.url + "/health", timeout=5)
            self.assertEqual(health.json(), {"status": "ok"})
            loader.assert_not_called()
            response = requests.post(
                self.url + "/convert", data={"steps": 8, "similarity": 0.9, "intelligibility": 0},
                files={"source": ("duplicate.wav", wav(source, 24000)),
                       "reference": ("duplicate.wav", wav(reference, 24000))}, timeout=15,
            )
        self.assertEqual(response.status_code, 200, response.text if not response.ok else "")
        self.assertEqual(response.headers["Content-Type"], "audio/wav")
        with sf.SoundFile(io.BytesIO(response.content)) as output:
            self.assertEqual((output.samplerate, output.channels, output.subtype), (22050, 1, "FLOAT"))
            np.testing.assert_array_equal(output.read(dtype="float32"), rendered)
        self.assertTrue(all(not path.exists() for path in paths))

    def test_malformed_audio_and_parameters_rejected_before_model_load(self):
        valid = wav(np.ones(4000, dtype=np.float32))
        cases = [
            (b"not a WAV", valid, {}),
            (valid, wav(np.full(2000, np.nan, dtype=np.float32)), {}),
            (valid, wav(np.ones(900, dtype=np.float32)), {}),
            (valid, valid, {"steps": 0}),
            (valid, valid, {"similarity": 1.2}),
            (valid, valid, {"intelligibility": -0.01}),
            (valid, valid, {"intelligibility": "nan"}),
            (valid, valid, {"seed": -1}),
            (valid, valid, {"seed": 2147483648}),
            (valid, valid, {"seed": .5}),
        ]
        with patch.object(runtime, "_load_model") as loader:
            for source, reference, data in cases:
                with self.subTest(data=data):
                    response = requests.post(self.url + "/convert", data=data,
                                             files={"source": source, "reference": reference}, timeout=5)
                    self.assertEqual(response.status_code, 422, response.text)
            loader.assert_not_called()

    def test_fixed_seed_is_repeatable_and_leaves_random_takes_independent(self):
        import torch

        class Model:
            def convert_voice_with_streaming(self, **kwargs):
                yield None, (22050, torch.randn(512).numpy())

        clip = wav(np.ones(4000, dtype=np.float32))

        def render(seed=None):
            data = {} if seed is None else {"seed": seed}
            response = requests.post(self.url + "/convert", data=data,
                                     files={"source": clip, "reference": clip}, timeout=10)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers.get("X-Seed-VC-Seed"), None if seed is None else str(seed))
            return response.content

        with patch.object(runtime, "_load_model", return_value=(Model(), "cpu")):
            state = torch.random.get_rng_state()
            first = render(0)
            self.assertNotEqual(first, render(426))
            self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
            self.assertNotEqual(render(), render())
            self.assertEqual(first, render(0))

    def test_concurrent_requests_serialize_generator_execution(self):
        calls = []

        class Model:
            def convert_voice_with_streaming(self, source_audio_path, **kwargs):
                calls.append(("start", source_audio_path))
                time.sleep(0.025)
                yield None, (22050, np.ones(512, dtype=np.float32))
                calls.append(("end", source_audio_path))

        with patch.object(runtime, "_load_model", return_value=(Model(), "cpu")):
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs = [pool.submit(runtime.convert, name, "ref", 1, 0.7) for name in ("a", "b")]
                for job in jobs:
                    job.result(timeout=5)
        first, second = calls[0][1], calls[2][1]
        self.assertNotEqual(first, second)
        self.assertEqual(calls, [("start", first), ("end", first), ("start", second), ("end", second)])
