import importlib.util
import io
import os
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from playdiffusion import tts_workflow as tts


def wav(samples, rate=24000):
    buffer = io.BytesIO()
    sf.write(buffer, samples, rate, format="WAV", subtype="FLOAT")
    return buffer.getvalue()


class TtsWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, GRADIO_TEMP_DIR=str(self.root / "gradio"),
                                     GRADIO_ANALYTICS_ENABLED="False", PLAYDIFFUSION_ASR_CACHE_DIR=str(self.root)))
        self.voice = str(self.root / "Speaker 2.wav")
        self.tone = .2 * np.sin(np.arange(16000 * 6, dtype=np.float32) * .1)
        sf.write(self.voice, np.column_stack((self.tone, self.tone * .5)), 16000, subtype="FLOAT")

    def test_reference_transcription_caches_by_language_and_model(self):
        whisper = Mock()
        whisper.transcribe.return_value = {"text": "Hi.", "segments": [
            {"words": [{"text": "Hi.", "start": .01, "end": 1.1}]}]}
        for language in ("cs", "en", "auto"):
            for _ in range(2):
                self.assertEqual(tts.transcribe_reference(self.voice, whisper, "small", language), "Hi.")
        self.assertEqual([call.kwargs["language"] for call in whisper.transcribe.call_args_list], ["cs", "en", None])
        whisper.transcribe.return_value = {"text": "Word " * 50, "segments": []}
        with self.assertRaisesRegex(ValueError, "manually"):
            tts.transcribe_reference(self.voice, whisper, "tiny", "en")

    def test_reference_progress_distinguishes_cached_and_new_transcripts(self):
        whisper = Mock()
        whisper.transcribe.return_value = {"text": "Hi.", "segments": []}
        for cached in (False, True):
            events = []
            tts.transcribe_reference(self.voice, whisper, "tiny", "en",
                                     progress=lambda x, desc: events.append((x, desc)))
            self.assertEqual(events, sorted(events))
            self.assertEqual(any("Loading cached" in desc for _, desc in events), cached)
            self.assertEqual(any("Loading Whisper" in desc for _, desc in events), not cached)
        whisper.transcribe.assert_called_once()

    def test_reference_limits_are_checked_before_inference(self):
        with self.assertRaises(ValueError):
            tts.check_reference(None, "playdiffusion")
        sf.write(self.voice, self.tone[:80000], 16000)
        with self.assertRaisesRegex(ValueError, "more than five"):
            tts.check_reference(self.voice, "chatterbox-tts")
        tts.check_reference(self.voice, "chatterbox-mtl")
        sf.write(self.voice, np.tile(self.tone, 3), 16000)
        with self.assertRaisesRegex(ValueError, "1–12"):
            tts.check_reference(self.voice, "f5-tts")
        tts.check_reference(self.voice, "firered")

    @unittest.skipUnless(importlib.util.find_spec("httpx"), "requires demo dependencies")
    def test_service_receives_mono_wav_text_and_only_the_chosen_parameters(self):
        import httpx

        with patch.dict(os.environ, PLAYDIFFUSION_FIRERED_URL="http://127.0.0.1:8888/"), \
                patch("httpx.post", return_value=httpx.Response(200, content=wav(self.tone))) as post:
            rate, samples = tts.synthesize_service("firered", "Ahoj!", self.voice, "Dobrý den.", "Czech")
            self.assertEqual(rate, 24000)
            np.testing.assert_array_equal(samples, self.tone)
            self.assertEqual(post.call_args.args[0], "http://127.0.0.1:8888/synthesize")
            args = post.call_args.kwargs
            self.assertFalse(args["trust_env"])
            self.assertEqual(args["data"], {"text": "Ahoj!", "language": "Czech", "reference_text": "Dobrý den."})
            name, data, mime = args["files"]["reference"]
            self.assertEqual((name, mime), ("reference.wav", "audio/wav"))
            mono, sr = sf.read(io.BytesIO(data))
            self.assertEqual(sr, 16000)
            np.testing.assert_allclose(mono, self.tone * .75)

    @unittest.skipUnless(importlib.util.find_spec("httpx"), "requires demo dependencies")
    def test_cosyvoice_clients_keep_models_and_reference_modes_separate(self):
        import httpx

        for backend, variant, port, variable in (
            ("cosyvoice-tts", "Base", 7872, "PLAYDIFFUSION_COSYVOICE_TTS_URL"),
            ("cosyvoice-rl", "RL", 7873, "PLAYDIFFUSION_COSYVOICE_RL_URL"),
        ):
            with self.subTest(backend=backend), patch.dict(os.environ), \
                    patch("httpx.post", return_value=httpx.Response(200, content=wav(self.tone))) as post:
                os.environ.pop(variable, None)
                self.assertEqual(tts.LABELS[backend], f"CosyVoice 3 0.5B {variant}")
                self.assertTrue(tts.needs_transcript(backend, voice_only=True))
                self.assertFalse(tts.needs_transcript(backend, cosy_mode="Cross-lingual"))
                with self.assertRaisesRegex(ValueError, "reference transcript"):
                    tts.synthesize_service(backend, "Hi", self.voice, "  ", "Auto")
                with self.assertRaisesRegex(ValueError, "mode"):
                    tts.synthesize_service(backend, "Hi", self.voice, "Hello", "English")
                post.assert_not_called()
                rate, _ = tts.synthesize_service(backend, "Hello!", self.voice, "  Hi! ", "Auto")
                self.assertEqual(rate, 24000)
                self.assertEqual(post.call_args.args[0], f"http://127.0.0.1:{port}/synthesize")
                self.assertEqual(post.call_args.kwargs["data"],
                                 {"text": "Hello!", "language": "Auto", "reference_text": "Hi!"})
                os.environ[variable] = "http://127.0.0.1:8089/"
                tts.synthesize_service(backend, "Hola.", self.voice, "Hidden transcript", "Cross-lingual")
                self.assertEqual(post.call_args.args[0], "http://127.0.0.1:8089/synthesize")
                self.assertEqual(post.call_args.kwargs["data"],
                                 {"text": "Hola.", "language": "Cross-lingual", "reference_text": ""})

    @unittest.skipUnless(importlib.util.find_spec("httpx"), "requires demo dependencies")
    def test_no_silent_fallback_or_invalid_result(self):
        import httpx

        with patch("httpx.post", side_effect=httpx.ConnectError("offline")) as post:
            with self.assertRaises(ValueError):
                tts.synthesize_service("qwen-tts", "Hello", self.voice, "", "Czech")
            post.assert_not_called()
            for backend, service in tts.SERVICES.items():
                startup = "WANGP_ROOT|PLAYDIFFUSION_WANGP_URL" if backend == "wangp" else f"--profile {backend}"
                with self.assertRaisesRegex(RuntimeError, startup):
                    tts.synthesize_service(backend, "Hi", self.voice, "Voice sample.", service.languages[0],
                                           territory_confirmed=backend == "wangp")

        for response in (httpx.Response(422, json={"detail": "License missing"}),
                         httpx.Response(200, content=b"bad"), httpx.Response(200, content=wav(np.zeros(4))),
                         httpx.Response(200, content=wav([np.nan])), httpx.Response(200, content=wav(np.ones((4, 2))))):
            with patch("httpx.post", return_value=response), self.assertRaises(RuntimeError):
                tts.synthesize_service("xtts", "Hi", self.voice, "", "Czech")

    def test_wangp_requires_confirmation_before_contact_and_preserves_stereo(self):
        import httpx

        stereo = np.column_stack((self.tone, -self.tone))
        with patch("httpx.post", return_value=httpx.Response(200, content=wav(stereo, 32000))) as post:
            for value in (False, None, "true", 1):
                with self.assertRaisesRegex(ValueError, "territory"):
                    tts.synthesize_service("wangp", "Hi", self.voice, "", "Auto", territory_confirmed=value)
            for extras in (dict(reference_c=self.voice), dict(duration=3), dict(seed=None)):
                with self.assertRaises(ValueError):
                    tts.synthesize_service("wangp", "Hi", self.voice, "", "Auto", territory_confirmed=True, **extras)
            post.assert_not_called()
            rate, audio = tts.synthesize_service("wangp", "Hi", self.voice, "", "Auto", duration=30, seed=3,
                                                 reference_b=self.voice, reference_c=self.voice, territory_confirmed=True)
            self.assertEqual(rate, 32000)
            np.testing.assert_array_equal(audio, stereo)
            args = post.call_args.kwargs
            self.assertEqual(args["data"], {"text": "Hi", "duration": 30, "seed": 3, "territory_confirmed": "true"})
            self.assertEqual(set(args["files"]), {"reference", "reference_b", "reference_c"})
            self.assertFalse(args["trust_env"])

    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("gradio", "openai", "whisper_timestamped")),
                         "requires demo dependencies")
    def test_gradio_dispatch_does_not_load_unrelated_models_or_reuse_hidden_transcripts(self):
        demo = runpy.run_path(str(Path(__file__).parents[1] / "demo" / "gradio-demo.py"))
        render = demo["render_tts"]
        native = Mock()
        native.return_value.tts.return_value = (48000, (self.tone * 32768).astype("int16"))
        transcribe = Mock(return_value="Detected.")
        with patch.dict(render.__globals__, get_inpainter=native, tts_transcript=transcribe), \
                patch("playdiffusion.f5_tts_backend.synthesize_f5", return_value=(24000, self.tone)) as f5, \
                patch.object(tts, "synthesize_service", return_value=(24000, self.tone)) as service:

            def submit(backend, transcript="Written.", voice_only=False, cosy_mode="Auto"):
                path = render("Hi!", self.voice, backend, transcript, "small", "cs", "Auto", voice_only,
                              "Czech", "Spanish", "Danish", 24, 1.25, 0,
                              30, 1, 1, .5, .7, 25, False, 12.5, cosy_mode)
                self.assertEqual(Path(path).name, f"Speaker 2-tts-{backend}.wav")
                self.assertEqual(sf.info(path).subtype, "PCM_16" if backend == "playdiffusion" else "FLOAT")

            for backend, language, transcript in [
                ("firered", "Czech", "Written."), ("qwen-tts", "Auto", "Written."),
                ("chatterbox-tts", "English", ""), ("xtts", "Spanish", ""), ("chatterbox-mtl", "Danish", ""),
            ]:
                submit(backend)
                service.assert_called_with(backend, "Hi!", self.voice, transcript, language)
            submit("qwen-tts", voice_only=True)
            service.assert_called_with("qwen-tts", "Hi!", self.voice, "", "Auto")
            transcribe.assert_not_called()
            f5.assert_not_called()
            submit("f5-tts", "  ")
            transcribe.assert_called_once_with(self.voice, "f5-tts", "small", "cs", progress=None)
            f5.assert_called_once_with("Hi!", self.voice, "Detected.", steps=24, speed=1.25, duration=None)
            native.assert_not_called()
            submit("playdiffusion")
            self.assertIsNone(native.return_value.tts.call_args.args[0].audio_token_syllable_ratio)
            self.assertEqual(service.call_count, 6)
            for backend in tts.COSYVOICE_BACKENDS:
                transcribe.reset_mock()
                submit(backend, voice_only=True)
                service.assert_called_with(backend, "Hi!", self.voice, "Written.", "Auto")
                submit(backend, cosy_mode="Cross-lingual")
                service.assert_called_with(backend, "Hi!", self.voice, "", "Cross-lingual")
                transcribe.assert_not_called()
                submit(backend, "   ")
                transcribe.assert_called_once_with(self.voice, backend, "small", "cs", progress=None)
                service.assert_called_with(backend, "Hi!", self.voice, "Detected.", "Auto")
