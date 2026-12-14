import io
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np
import soundfile as sf

from playdiffusion import video_engine, video_clip


def tone(seconds, rate=16000, frequency=300):
    return .1 * np.sin(2 * np.pi * frequency * np.arange(round(seconds * rate)) / rate)


def response(samples, rate=16000, **headers):
    wave = io.BytesIO()
    sf.write(wave, samples, rate, format="WAV", subtype="FLOAT")
    return httpx.Response(200, content=wave.getvalue(), headers=headers)


class VideoEngineTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.reference = self.root / "target.wav"
        sf.write(self.reference, tone(4), 16000)
        self.post = self.enterContext(patch("httpx.post", return_value=response(tone(3))))
        self.render = self.enterContext(patch.object(video_clip, "render_clip", side_effect=self.clip))
        self.preview = self.enterContext(patch.object(video_clip, "preview", side_effect=self.video))

    @staticmethod
    def clip(path, start, end, folder):
        movie, source = folder / "clip.mp4", folder / "source.wav"
        movie.write_bytes(b"selection")
        x = tone(end - start, frequency=440)
        sf.write(source, np.column_stack((x, x)), 16000)
        return movie, source

    @staticmethod
    def video(movie, wav, output):
        output.write_bytes(wav.read_bytes())
        return output

    def dub(self, backend, **options):
        turn = dict(backend=backend, start=6.125, end=9.125, speaker="Speaker 2",
                    text="Does it work?", ids=["two"], error="")
        speaker = dict(backend=backend, reference=self.reference, direction="Softly")
        turn.update(options.pop("turn", {}))
        speaker.update(options.pop("speaker", {}))
        return video_engine.render_turn("source.mp4", turn, speaker, self.root, **options)

    def test_bad_assignments_and_unconfirmed_downloads_stop_before_decoding(self):
        for backend, options, message in [
                ("wangp", {}, "territory"), ("wangp", {"territory_confirmed": "true"}, "territory"),
                ("dramabox", {"speaker": {"backend": "wangp"}}, "model changed"),
                ("cosyvoice", {"speaker": {"reference": None}}, "target voice"),
                ("cosyvoice", {"turn": {"original": "Other words."}}, "edited text"),
                ("cinedub", {"turn": {"error": "Select another line"}}, "Select another line")]:
            with self.subTest(backend=backend, options=options), self.assertRaisesRegex(ValueError, message):
                self.dub(backend, **options)
        self.render.assert_not_called()
        self.post.assert_not_called()

    def test_turn_uses_one_voice_and_keeps_repeated_renders_separate(self):
        first = self.dub("cinedub", seed=4, turn={"text": "B: choose\nthis letter."})
        args = self.post.call_args.kwargs
        self.assertEqual(set(args["files"]), {"video", "reference_a"})
        self.assertEqual(args["data"]["seed"], 4)
        self.assertEqual(json.loads(args["data"]["turns"]),
                         [{"speaker": "A", "direction": "Softly", "text": "B: choose this letter."}])
        self.post.return_value = response(tone(3), **{"X-CineForge-Face-Frames": "0"})
        second = self.dub("cineforge")
        self.assertIn("No face detected", second["status"])
        self.assertIn("source_audio", self.post.call_args.kwargs["files"])
        for key in ("mixed", "raw", "preview", "original"):
            self.assertTrue(first[key].is_relative_to(self.root) and first[key].is_file())
            self.assertNotEqual(first[key].parent, second[key].parent)
        self.assertEqual(sf.info(second["mixed"]).subtype, "PCM_24")
        self.assertEqual(sf.info(second["mixed"]).channels, 2)

    def test_confirmed_h3_keeps_stereo_speech_and_forwards_only_one_voice(self):
        x = tone(3, 32000)
        self.post.return_value = response(np.column_stack((x, .5 * x)), 32000)
        result = self.dub("wangp", territory_confirmed=True)
        args = self.post.call_args.kwargs
        self.assertEqual(args["data"]["territory_confirmed"], "true")
        self.assertEqual(args["data"]["text"], "Speaker 1:\n[Softly] Does it work?")
        self.assertEqual(set(args["files"]), {"reference"})
        self.assertEqual(sf.info(result["mixed"]).frames, 48000)
        self.assertEqual(sf.info(result["raw"]).channels, 2)
        self.assertEqual(sf.info(result["raw"]).samplerate, 32000)

    @unittest.skipUnless(shutil.which("ffmpeg"), "requires ffmpeg")
    def test_timing_feedback_reports_only_tempo_adjustments(self):
        for seconds, expected in ((4.11, "37.0% faster"), (2.1, "30.0% slower"), (3.04, None)):
            self.post.return_value = response(tone(seconds))
            result = self.dub("cineforge")
            self.assertIsNotNone(result["mixed"])
            if expected:
                self.assertIn(expected, result["status"])
            else:
                self.assertNotIn("Fitted speech plays", result["status"])

    def test_fit_failure_exposes_only_original_and_raw_take(self):
        self.post.return_value = response(tone(7))
        result = self.dub("dramabox")
        self.assertIsNone(result["mixed"])
        self.assertIsNone(result["preview"])
        self.assertIn("Adjust the script", result["status"])
        self.assertTrue(result["original"].is_file())
        self.assertEqual(sf.info(result["raw"]).duration, 7.)
        self.preview.assert_called_once()

    def test_cosyvoice_converts_original_performance_and_keeps_exact_frame_count(self):
        def convert(url, **kwargs):
            self.assertTrue(url.endswith("/convert"))
            self.assertEqual(set(kwargs["files"]), {"source", "reference"})
            self.assertFalse(kwargs["data"])
            source, rate = sf.read(io.BytesIO(kwargs["files"]["source"][1]))
            self.assertEqual(rate, 24000)
            self.assertEqual(source.shape, (3 * rate + 2 * 1920,))
            return response(.2 * tone(len(source) / rate, rate), rate)

        self.post.side_effect = convert
        default = self.dub("cosyvoice")
        custom = self.dub("cosyvoice", match_levels=False, stereo_room=False)
        self.assertEqual(self.post.call_count, 2)
        samples, rate = sf.read(default["mixed"])
        self.assertEqual((samples.shape, rate), ((48000, 2), 16000))
        self.assertEqual(sf.info(default["raw"]).frames, 48000)
        self.assertGreater(samples.std(), .06)
        dry, _ = sf.read(custom["mixed"])
        self.assertLess(dry.std(), .02)
        np.testing.assert_allclose(dry[400:-400, 0], sf.read(custom["raw"])[0][400:-400], atol=2e-7)

    def test_cosyvoice_rejects_empty_source(self):
        self.render.side_effect = None
        self.render.return_value = self.root / "empty.mp4", None
        self.preview.side_effect = None
        with self.assertRaisesRegex(ValueError, "audio track"):
            self.dub("cosyvoice")
        self.post.assert_not_called()


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires ffmpeg and ffprobe")
class VideoEnginePreviewTests(unittest.TestCase):
    def test_real_previews_and_exact_patch_on_fractional_video_timeline(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "source.mp4"
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=160x90:d=3",
                            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:d=3",
                            "-c:v", "libx264", "-threads", "2", "-c:a", "aac", path], check=True, timeout=30)
            turn = dict(start=.8521, end=2.2197, speaker="Speaker 1", backend="dramabox", text="Hello.")
            with patch("httpx.post", return_value=response(tone(1.7))):
                result = video_engine.render_turn(path, turn, dict(backend="dramabox"), work)
            for name in ("original", "preview"):
                self.assertAlmostEqual(video_clip.probe_video(result[name]), turn["end"] - turn["start"], delta=.04)
            frames = round(turn["end"] * 44100) - round(turn["start"] * 44100)
            self.assertEqual(sf.info(result["mixed"]).frames, frames)
            self.assertAlmostEqual(sf.info(result["raw"]).duration, 1.7)
