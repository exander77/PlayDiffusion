import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np
import soundfile as sf

from playdiffusion import video_dub, tts_workflow


class VideoDubTests(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.movie = self.work / "clip.mp4"
        self.movie.write_bytes(b"selected frames")
        self.voice = self.work / "speaker.wav"
        tone = .18 * np.sin(2 * np.pi * 440 * np.arange(64000) / 16000)
        sf.write(self.voice, np.column_stack([tone, tone]), 16000)
        buffer = io.BytesIO()
        sf.write(buffer, tone, 16000, format="WAV")
        self.post = self.enterContext(patch("httpx.post", return_value=httpx.Response(200, content=buffer.getvalue())))

    def dub(self, backend, script="Here.", **kwargs):
        return video_dub.generate(backend, script, self.movie, self.voice, 4., self.work,
                                  skip_silence=False, **kwargs)

    def test_dual_turns_send_only_selected_speakers_and_silent_video(self):
        self.dub("cinedub", "A: Hi!\nB: Hello.\nA: Again?", reference_a=self.voice,
                 reference_b=self.voice, direction_a="Sharp", direction_b="Amused", seed=17)
        args = self.post.call_args.kwargs
        self.assertFalse(args["trust_env"])
        self.assertEqual(set(args["files"]), {"reference_a", "reference_b", "video"})
        for who in ("a", "b"):
            info = sf.info(io.BytesIO(args["files"]["reference_" + who][1]))
            self.assertEqual((info.channels, info.duration), (1, 1.5))
        self.assertEqual(args["data"]["seed"], 17)
        turns = json.loads(args["data"]["turns"])
        self.assertEqual([x["speaker"] for x in turns], list("ABA"))
        self.assertEqual(turns[1], {"speaker": "B", "text": "Hello.", "direction": "Amused"})
        self.dub("cinedub", reference_b=self.voice)
        self.assertEqual(set(self.post.call_args.kwargs["files"]), {"video"})

    def test_fail_before_inference_on_ambiguous_or_incomplete_requests(self):
        for text in ("B: Hi.", "A: Yes.\nNo.", "One\nTwo", "A:"):
            with self.assertRaises(ValueError):
                self.dub("cinedub", text)
        with self.assertRaisesRegex(ValueError, "both"):
            self.dub("cinedub", "A: A\nB: B", reference_a=self.voice)
        with self.assertRaisesRegex(ValueError, "target"):
            self.dub("cineforge")
        with self.assertRaisesRegex(ValueError, "2.1"):
            video_dub.generate("cineforge", "Hi", self.movie, self.voice, 2, self.work, reference_a=self.voice)
        with self.assertRaisesRegex(ValueError, "seed"):
            self.dub("cinedub", seed=-1)
        self.post.assert_not_called()

    def test_cineforge_uses_reference_a_and_the_guide(self):
        details = {}
        self.post.return_value.headers["X-CineForge-Face-Frames"] = "0"
        self.dub("cineforge", reference_a=self.voice, reference_b=self.voice, details=details)
        self.assertEqual(details, {"face_frames": 0})
        args = self.post.call_args.kwargs
        self.assertEqual(set(args["files"]), {"source_audio", "reference_a", "video"})
        self.assertEqual(sf.info(io.BytesIO(args["files"]["source_audio"][1])).channels, 1)
        self.post.return_value = httpx.Response(503, json={"detail": "Get the local weights."})
        with self.assertRaisesRegex(RuntimeError, "Get the local weights"):
            self.dub("cinedub")

    def test_wangp_gate_and_speaker_script_exclude_movie_and_source_audio(self):
        with self.assertRaisesRegex(ValueError, "territory"):
            self.dub("wangp")
        self.post.assert_not_called()
        with patch.object(tts_workflow, "synthesize_service", return_value=None) as request:
            self.dub("wangp", "A: Hello.\nB: Again?", direction_a="English, softly", territory_confirmed=True)
            self.assertEqual(request.call_args.args,
                             ("wangp", "Speaker 1:\n[English, softly] Hello.\n\nSpeaker 2:\nAgain?", None, "", "Auto"))
            self.assertIs(request.call_args.kwargs["territory_confirmed"], True)
            self.assertGreater(request.call_args.kwargs["duration"], 10)

    def test_dramabox_never_sends_video_or_unused_reference(self):
        self.dub("dramabox", direction_a="Softly.", reference_b=self.voice)
        args = self.post.call_args.kwargs
        self.assertFalse(args["files"])
        self.assertEqual(args["data"], {"text": 'Softly. "Here."', "duration": 4., "seed": 42})
        self.dub("dramabox", '“First.” He sighs. “Second.”', reference_a=self.voice)
        args = self.post.call_args.kwargs
        self.assertEqual(set(args["files"]), {"reference"})
        self.assertEqual(args["data"]["text"], '"First." He sighs. "Second."')
        for duration in (.5, 65):
            with self.assertRaises(ValueError):
                tts_workflow.synthesize_service("dramabox", "Hey", None, "", "English", duration=duration)

    def test_long_take_keeps_raw_audio_and_disables_export(self):
        from playdiffusion import video_tab

        def copy_to_cache(path):
            return shutil.copy(path, self.work)

        with patch.object(video_tab.video_clip, "render_clip", return_value=(self.movie, None)), \
                patch.object(video_tab, "_cache", side_effect=copy_to_cache):
            result = video_tab.dub_video(self.movie, 0, 1, "dramabox", "Hi", "", None, "", None,
                                         42, False, True, True, progress=lambda *args, **kwargs: None)
        _, preview, raw, fitted, message, state, export, download = result
        self.assertEqual(sf.info(raw).duration, 4)
        self.assertIn("Raw speech", message)
        self.assertFalse(export["interactive"])
        self.assertEqual((preview, fitted, state, download), (None,) * 4)

    def test_mix_keeps_new_words_during_prior_silence_and_fades_at_both_ends(self):
        before, rate = sf.read(self.voice)
        before[16000:32000] = 0
        sf.write(self.voice, before, rate, subtype="FLOAT")
        speech = .04 * np.sin(2 * np.pi * 880 * np.arange(96000) / 24000)
        result_rate, out = video_dub.mix_selection(self.voice, 1, 5, 24000, speech)
        self.assertEqual(result_rate, rate)
        self.assertEqual(out.shape, before.shape)
        np.testing.assert_allclose(out[[0, -1]], before[[0, -1]], atol=1e-6)
        self.assertGreater(np.std(out[18000:30000]), .08)
        self.assertLessEqual(np.abs(out).max(), 1.)

    @unittest.skipUnless(shutil.which("ffmpeg"), "requires ffmpeg")
    def test_fit_does_not_change_pitch_or_shift_later_dialogue(self):
        rate = 16000
        voice = .2 * np.sin(np.arange(rate * 4) * 2 * np.pi * 440 / rate)
        _, out = video_dub.mix_selection(None, .5, 3.5, rate, voice)
        self.assertEqual(out.shape, (3 * rate, 1))
        self.assertAlmostEqual(np.argmax(abs(np.fft.rfft(out[:, 0]))) / 3, 440., delta=1)
        with self.assertRaisesRegex(ValueError, "selection length"):
            video_dub.mix_selection(None, 0, 1, rate, voice)
