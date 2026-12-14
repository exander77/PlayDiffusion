import importlib.util
import io
import os
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from playdiffusion.inpaint_tts import synthesize_replacement


def tone(frames):
    return .2 * np.sin(.1 * np.arange(frames, dtype=np.float32))


@unittest.skipUnless(importlib.util.find_spec("httpx"), "requires demo dependencies")
class InpaintTtsTests(unittest.TestCase):
    def test_only_the_replacement_and_selected_reference_reach_each_worker(self):
        import httpx

        reference = tone(16000)
        expected = tone(12000)
        stream = io.BytesIO()
        sf.write(stream, expected, 24000, format="WAV", subtype="FLOAT")
        for backend, variable in (("cosyvoice-tts", "PLAYDIFFUSION_COSYVOICE_TTS_URL"),
                                  ("cosyvoice-rl", "PLAYDIFFUSION_COSYVOICE_RL_URL"),
                                  ("qwen-tts", "PLAYDIFFUSION_QWEN_TTS_URL")):
            url = f"http://127.0.0.1:8888/{backend}"
            with self.subTest(backend=backend), patch.dict(os.environ, {variable: url}), \
                    patch("httpx.post", return_value=httpx.Response(200, content=stream.getvalue())) as post:
                rate, audio = synthesize_replacement(backend, " hippogriffs! ", reference, 16000, " I saw ")
                post.assert_called_once()
                self.assertEqual(post.call_args.args[0], url + "/synthesize")
                fields = post.call_args.kwargs
                self.assertEqual(fields["data"], {"text": "hippogriffs!", "reference_text": "I saw",
                                                  "language": "Auto"})
                voice, sr = sf.read(io.BytesIO(fields["files"]["reference"][1]), dtype="float32")
                self.assertEqual(sr, 16000)
                np.testing.assert_array_equal(voice, reference)
                self.assertEqual((rate, audio.dtype), (24000, np.float32))
                np.testing.assert_array_equal(audio, expected)

    def test_trim_keeps_quiet_consonants_internal_pauses_and_short_margins(self):
        phrase = np.concatenate((tone(800) * .02, tone(1600), np.zeros(4800), tone(1600), tone(800) * .02))
        take = np.pad(phrase, (3200, 3201)).astype(np.float32)
        with patch("playdiffusion.tts_workflow.synthesize_service", return_value=(16000, take)) as synth:
            rate, audio = synthesize_replacement("cosyvoice-rl", "Soft steps.", tone(48000), 48000, "Hush.")
        self.assertFalse(synth.call_args.args[2].exists())
        self.assertEqual(rate, 16000)
        np.testing.assert_array_equal(audio, take[2800:len(take) - 2801])

    def test_bad_edits_and_references_never_reach_a_worker(self):
        voice = tone(16000)
        with patch("httpx.post") as post:
            for args in (("wangp", "hi", voice, 16000, "we"),
                         ("qwen-tts", " ", voice, 16000, "we"),
                         ("cosyvoice-tts", "hi", voice, 16000, " "),
                         ("qwen-tts", "hi", voice[:-1], 16000, "we"),
                         ("qwen-tts", "hi", voice[:, None], 16000, "we"),
                         ("cosyvoice-rl", "hi", np.zeros(16000), 16000, "we")):
                with self.assertRaises(ValueError):
                    synthesize_replacement(*args)
            post.assert_not_called()

    def test_failed_or_inaudible_generation_never_falls_back_to_another_model(self):
        import httpx

        with patch("httpx.post", side_effect=httpx.ConnectError("offline")) as post:
            with self.assertRaisesRegex(RuntimeError, "--profile cosyvoice-rl"):
                synthesize_replacement("cosyvoice-rl", "hi", tone(16000), 16000, "we")
            post.assert_called_once()
        with patch("playdiffusion.tts_workflow.synthesize_service", return_value=(24000, tone(8000) * 1e-6)):
            with self.assertRaisesRegex(RuntimeError, "too quiet"):
                synthesize_replacement("qwen-tts", "hi", tone(16000), 16000, "we")
