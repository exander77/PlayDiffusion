import importlib.util
import io
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from playdiffusion.inpaint_native import NativeAlignment, native_replacement


@unittest.skipUnless(importlib.util.find_spec("httpx"), "requires demo dependencies")
class NativeEditTests(unittest.TestCase):
    def setUp(self):
        self.rate = 24000
        self.wave = np.sin(np.arange(self.rate, dtype=np.float32) * .1) * .3
        self.source = "Come back. Come here.".split()
        self.args = (self.wave, self.rate, self.source, 3, 4, ["back."], .84, .99)
        self.post = self.enterContext(patch("httpx.post"))
        self.align = NativeAlignment()
        self.align.model = Mock()
        self.enterContext(patch.dict(os.environ, PLAYDIFFUSION_VOICECRAFT_URL="http://127.0.0.1:8081/"))

    def answer(self, scope, wave=None, **headers):
        import httpx

        payload = io.BytesIO()
        sf.write(payload, self.wave if wave is None else wave, self.rate, format="WAV", subtype="FLOAT")
        self.post.return_value = httpx.Response(
            200, content=payload.getvalue(), headers={"X-Edit-Scope": scope, **headers})

    def test_replacement_only_worker_receives_selected_occurrence_and_whole_local_context(self):
        self.answer("replacement", self.wave[:4000])
        rate, samples = native_replacement("voicecraft", *self.args, alignment=self.align)
        np.testing.assert_array_equal(samples, self.wave[:4000])
        self.assertEqual(rate, self.rate)
        self.assertEqual(self.post.call_args.args[0], "http://127.0.0.1:8081/edit")
        sent = self.post.call_args.kwargs
        self.assertEqual(sent["data"], {
            "source_text": "Come back. Come here.", "target_text": "Come back. Come back.",
            "original": "here.", "replacement": "back.", "start": .84, "end": .99,
        })
        self.assertFalse(sent["trust_env"])
        name, contents, mime = sent["files"]["audio"]
        self.assertEqual((name, mime), ("excerpt.wav", "audio/wav"))
        audio, rate = sf.read(io.BytesIO(contents))
        self.assertEqual(rate, self.rate)
        np.testing.assert_array_equal(audio, self.wave)
        self.align.model.align.assert_not_called()

    def test_full_clip_aligned_on_output_clock_with_repeated_phrase(self):
        self.answer("full")
        self.align.model.align.return_value = [[
            SimpleNamespace(text=text, start_time=a, end_time=b)
            for text, a, b in [("come", 0, .08), ("back", .08, .24),
                               ("come", .32, .48), ("back", .48, .72)]
        ]]
        rate, speech = native_replacement("firered-instruct", *self.args, alignment=self.align)
        self.assertEqual(rate, self.rate)
        np.testing.assert_array_equal(speech, self.wave[11520:17280])
        call = self.align.model.align.call_args.kwargs
        self.assertEqual(call["text"], "Come back. Come back.")
        self.assertEqual(call["language"], "English")
        self.assertEqual((len(call["audio"][0]), call["audio"][1]), (16000, 16000))

    def test_punctuation_and_multiple_words_do_not_shift_phrase_indices(self):
        self.answer("full")
        source = ["Hey", "—", "you", "there."]
        self.align.model.align.return_value = [[
            SimpleNamespace(text=word, start_time=i / 4, end_time=(i + 1) / 4)
            for i, word in enumerate(("hey", "wait", "right", "there"))
        ]]
        _, samples = native_replacement("firered-instruct", self.wave, self.rate, source, 2, 3,
                                        ["wait", "right"], .2, .5, alignment=self.align)
        np.testing.assert_array_equal(samples, self.wave[6000:18000])

    def test_worker_timings_bypass_alignment_for_same_word_repair(self):
        self.answer("full", **{"X-Edit-Start": ".25", "X-Edit-End": ".5"})
        _, samples = native_replacement("firered-instruct", self.wave, self.rate, self.source,
                                        2, 3, ["Come"], .5, .7, alignment=self.align)
        data = self.post.call_args.kwargs["data"]
        self.assertEqual(data["target_text"], data["source_text"])
        np.testing.assert_array_equal(samples, self.wave[6000:12000])
        self.align.model.align.assert_not_called()

    def test_rejects_missing_scope_untrusted_timings_or_silent_selected_interval(self):
        for scope, headers in (("", {}), ("full", {"X-Edit-Start": "0.01"}),
                               ("full", {"X-Edit-Start": "nan", "X-Edit-End": ".5"}),
                               ("full", {"X-Edit-Start": ".75", "X-Edit-End": "1.1"})):
            self.answer(scope, **headers)
            with self.subTest(scope=scope, headers=headers), self.assertRaises(RuntimeError):
                native_replacement("firered-instruct", *self.args, alignment=self.align)
        self.align.model.align.assert_not_called()
        self.answer("full")
        self.align.model.align.return_value = [[]]
        with self.assertRaisesRegex(ValueError, "Could not align"):
            native_replacement("firered-instruct", *self.args, alignment=self.align)
        self.answer("full", np.pad(self.wave[:12000], (0, 12000)),
                    **{"X-Edit-Start": ".75", "X-Edit-End": "1"})
        with self.assertRaisesRegex(ValueError, "no audible speech"):
            native_replacement("firered-instruct", *self.args, alignment=self.align)

    def test_invalid_requests_fail_before_sending_audio(self):
        for backend, wave in (("bad", self.wave), ("voicecraft", np.tile(self.wave, 17)),
                              ("firered-instruct", np.tile(self.wave, 21))):
            with self.subTest(backend=backend), self.assertRaises(ValueError):
                native_replacement(backend, wave, *self.args[1:])
        with self.assertRaisesRegex(ValueError, "spoken replacement"):
            native_replacement("voicecraft", *self.args[:5], [], .84, .99)
        self.post.assert_not_called()

    def test_actionable_error_when_worker_not_running_or_rejects_request(self):
        import httpx

        self.post.side_effect = httpx.ConnectError("refused")
        with self.assertRaisesRegex(RuntimeError, "docker compose up -d --build voicecraft"):
            native_replacement("voicecraft", *self.args)
        self.post.side_effect = None
        self.post.return_value = httpx.Response(422, json={"detail": "Different transcript."})
        with self.assertRaisesRegex(RuntimeError, "Different transcript"):
            native_replacement("firered-instruct", *self.args)
