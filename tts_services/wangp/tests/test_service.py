"""Offline contract tests. Never import an installed WanGP or download a model."""

import io
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

import service


MODEL = "minimax_h3_tts_ref2va_pruned"
SCRIPT = "Speaker 1:\n[English, softly] Hello.\n\nSpeaker 2:\n[English] Who's there?"


def voice(seconds=2, channels=1):
    samples = np.sin(np.arange(seconds * 16000) * .1)
    stream = io.BytesIO()
    sf.write(stream, np.tile(samples[:, None], (1, channels)), 16000, format="WAV")
    return ("../../unsafe.wav", stream.getvalue(), "audio/wav")


class ServiceTests(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        for name in ("shared/api.py", "wgp.py", "models/minimax_h3/dialogue.py", f"defaults/{MODEL}.json"):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        self.client = TestClient(service.app)
        self.addCleanup(self.client.close)
        self.init = Mock()
        self.session = self.init.return_value
        # WanGP bfb63a8 defaults/minimax_h3_tts_ref2va_pruned.json has AB
        # enabled by default, even when the caller provides no references.
        self.session.get_default_settings.side_effect = lambda name: {
            "audio_prompt_type": "AB", "num_inference_steps": 20, "sample_solver": "euler",
        }
        self.plan = Mock(return_value=[SimpleNamespace(duration_s=4.0)] * 2)
        self.audio = np.array([[.2, -.3], [.35, -.5], [.1, -.1]], dtype=np.float32)
        self.artifact = SimpleNamespace(audio_sampling_rate=32000, audio_tensor=self.audio)
        self.result = SimpleNamespace(success=True, artifacts=[self.artifact])
        self.session.submit_task.return_value.result.return_value = self.result
        modules = {
            "shared.api": SimpleNamespace(init=self.init),
            "models.minimax_h3.dialogue": SimpleNamespace(plan_dialogue=self.plan, H3_DIALOGUE_PAUSE_SECONDS=.18),
        }
        for context in (patch.dict(os.environ, WANGP_ROOT=root.name), patch.dict(sys.modules, modules),
                        patch.object(sys, "path", sys.path.copy())):
            context.start()
            self.addCleanup(context.stop)

    def render(self, files=None, **fields):
        data = {"text": SCRIPT, "territory_confirmed": "true", **fields}
        return self.client.post("/synthesize", data=data, files=files)

    def test_health_and_denials_cannot_trigger_imports_or_downloads(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok", "model": MODEL})
        for data in ({}, {"text": "Hi"}, {"text": "Hi", "territory_confirmed": "false"}):
            self.assertEqual(self.client.post("/synthesize", data=data).status_code, 403)
        self.assertNotIn(str(self.root), sys.path)
        self.init.assert_not_called()
        self.plan.assert_not_called()

    def test_missing_installation_and_invalid_input(self):
        with patch.dict(os.environ, WANGP_ROOT=""):
            self.assertEqual(self.client.get("/health").status_code, 503)
            self.assertEqual(self.render().status_code, 503)
        for fields in ({"text": " "}, {"duration": 3}, {"duration": 301}, {"seed": -1},
                       {"files": {"reference_b": voice()}}, {"files": {"reference": voice(1)}},
                       {"files": {"reference": voice(channels=2)}}, {"files": {"reference": b"broken"}}):
            self.assertEqual(self.render(**fields).status_code, 422)
        self.init.assert_not_called()

    def test_omitted_or_clipped_turns_rejected_before_model_load(self):
        response = self.render(duration=8)
        self.assertEqual(response.status_code, 422)
        self.assertIn("9 seconds", response.text)
        self.plan.assert_called_once_with(SCRIPT, 42, None)
        self.plan.return_value = [SimpleNamespace(duration_s=45)] * 7
        self.assertEqual(self.render(duration=300).status_code, 422)
        self.plan.side_effect = ValueError("secret script")
        self.assertEqual(self.render().status_code, 422)
        self.init.assert_not_called()

    def test_native_task_and_stereo_response(self):
        keys = ("reference", "reference_b", "reference_c")
        for count, mode in enumerate(("", "A", "AB", "ABD")):
            with self.subTest(mode=mode):
                paths = []

                def submit(settings):
                    for i, key in enumerate(("audio_guide", "audio_guide2", "audio_guide3")):
                        if i >= count:
                            self.assertIsNone(settings[key])
                            continue
                        path = Path(settings[key])
                        paths.append(path)
                        self.assertTrue(path.is_absolute())
                        self.assertEqual(path.name, f"reference-{i + 1}.wav")
                        self.assertEqual(sf.info(path).duration, i + 2)
                    return SimpleNamespace(result=lambda: self.result)

                self.artifact.audio_tensor = self.audio if count % 2 else self.audio.T
                self.session.submit_task.side_effect = submit
                files = {key: voice(i + 2) for i, key in enumerate(keys[:count])}
                response = self.render(files=files, duration=0 if not count else 30, seed=100)
                self.assertEqual(response.status_code, 200, response.text if response.is_error else "")
                self.assertEqual(response.headers["content-type"], "audio/wav")
                samples, rate = sf.read(io.BytesIO(response.content))
                self.assertEqual(rate, 32000)
                np.testing.assert_array_equal(samples, self.audio)
                self.assertEqual(self.init.call_args.kwargs["root"], self.root)
                self.assertFalse(self.init.call_args.kwargs["console_output"])
                self.assertFalse(self.init.call_args.kwargs["output_dir"].parent.exists())
                self.assertFalse(any(path.exists() for path in paths))
                self.session.get_default_settings.assert_called_with(MODEL)
                settings = self.session.submit_task.call_args.args[0]
                expected = dict(model_type=MODEL, prompt=SCRIPT, duration_seconds=30 if count else 15, seed=100,
                                audio_prompt_type=mode, video_length=0, repeat_generation=1, sample_solver="euler",
                                num_inference_steps=20, multi_prompts_gen_type="FG", _api={"return_media": True})
                self.assertEqual({key: settings[key] for key in expected}, expected)

    def test_invalid_audio_and_engine_errors_do_not_leak_details(self):
        for audio in (self.audio[:, 0], np.zeros((3, 2)), self.audio * np.nan):
            self.artifact.audio_tensor = audio
            self.assertEqual(self.render().status_code, 502)
        self.artifact.audio_tensor = self.audio
        self.artifact.audio_sampling_rate = 44100
        self.assertEqual(self.render().status_code, 502)
        self.session.submit_task.side_effect = RuntimeError("secret token")
        with self.assertLogs(level="ERROR") as logged:
            response = self.render()
        self.assertEqual(response.status_code, 502)
        self.assertNotIn("secret", response.text + "".join(logged.output))


if __name__ == "__main__":
    unittest.main()
