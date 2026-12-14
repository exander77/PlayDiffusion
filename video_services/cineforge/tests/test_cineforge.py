"""Offline checks for the optional video service (no model weights required)."""

import io
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import soundfile as sf
from fastapi import HTTPException, UploadFile

import runtime
import service


def upload(data):
    return UploadFile(file=io.BytesIO(data), size=len(data))


def audio(duration=3, rate=44100, silent=False):
    data = io.BytesIO()
    samples = np.sin(np.arange(round(rate * duration)) * .2) * (0 if silent else .1)
    sf.write(data, samples, rate, format="WAV", subtype="FLOAT")
    return upload(data.getvalue())


class CineForgeTests(unittest.TestCase):
    turns = '[{"speaker":"A","text":" Hello! ","direction":"Softly."}]'

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def video(self, frames=75):
        path = self.root / "source.mp4"
        subprocess.run([
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=size=64x64:rate=25",
            "-frames:v", str(frames), "-an", "-c:v", "libx264", "-y", str(path),
        ], check=True)
        return upload(path.read_bytes())

    def test_caption_and_frame_units(self):
        turn = service._line(self.turns)
        record = runtime._script("v.mp4", 75, "face.pkl", "r.wav", turn)
        self.assertEqual((record["speech_length"], record["end"]), (75, 3.))
        data = {x["role"]: x["content"] for x in record["messages"]}
        self.assertEqual((data["text"], data["clue"]), ("Hello!", "Softly."))
        self.assertEqual(data["dialogue"][0]["duration"], 3.)
        self.assertEqual(data["vocal"], "r.wav")
        for invalid in ("[]", self.turns.replace("A", "B"), "[{},{}]", self.turns.replace("Hello!", "<|bad|>")):
            with self.assertRaises(ValueError):
                service._line(invalid)

    def test_audio_resampling_and_missing_source(self):
        path = self.root / "mono.wav"
        service._audio(None, path, source_frames=75)
        self.assertEqual(sf.info(path).frames, 48000)
        self.assertFalse(sf.read(path)[0].any())
        service._audio(audio(3.02), path, source_frames=75)
        self.assertEqual(sf.info(path).frames, 48000)
        self.assertEqual(sf.info(path).samplerate, 16000)
        for ref in (None, audio(2), audio(silent=True), upload(b"oops")):
            with self.assertRaises(ValueError):
                service._audio(ref, path)

    def test_strict_clip_validation(self):
        path = self.root / "clip.mp4"
        for stream in (upload(b"not a movie"), self.video(50), self.video(251)):
            with self.assertRaises(ValueError):
                service._video(stream, path)

    def test_staged_inputs_and_output(self):
        with patch.object(runtime, "dub", return_value=(24000, np.ones(60000, np.float32), 7)) as synth:
            response = service.dub(self.video(), self.turns, reference_a=audio(), source_audio=audio(), seed=71)
        path, frames, source, ref, turn, seed = synth.call_args.args
        self.assertEqual((frames, turn.text, seed), (75, "Hello!", 71))
        self.assertFalse(any(f.exists() for f in (path, source, ref)))
        self.assertEqual(response.headers["X-CineForge-Face-Frames"], "7")
        y, rate = sf.read(io.BytesIO(response.body))
        self.assertEqual((rate, len(y)), (24000, 60000))

    def test_cache_error_and_bad_reference(self):
        with patch.object(runtime, "dub", side_effect=runtime.SetupError("cache unavailable")) as synth:
            for ref, expected in ((None, 422), (audio(), 503)):
                with self.assertRaises(HTTPException) as error:
                    service.dub(self.video(), self.turns, reference_a=ref)
                self.assertEqual(error.exception.status_code, expected)
            synth.assert_called_once()

    def test_cache_and_torchscript_validation(self):
        self.assertNotIn("funcineforge_zh_en/llm/config.yaml", runtime.FILES)
        fan = self.root / "untrusted.zip"
        fan.write_bytes(b"invalid")
        with patch.object(runtime, "WEIGHTS", self.root), patch.object(runtime, "hf_hub_download", return_value=str(fan)):
            with self.assertRaisesRegex(runtime.SetupError, "facial landmark"):
                runtime.prepare()
