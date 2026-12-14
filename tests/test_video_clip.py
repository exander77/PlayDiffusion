import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from playdiffusion.video_clip import (
    extract_selection_audio, extract_track, probe_video, render_clip, replace_clip_audio, replace_clips_audio,
)


def ffmpeg(*args):
    return subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", *args], timeout=30)


def video_hash(path):
    return ffmpeg("-i", path, "-map", "0:v", "-c:v", "copy", "-f", "hash", "-")


def sound(path):
    raw = ffmpeg("-i", path, "-map", "0:a", "-ac", "1", "-ar", "48000", "-f", "f32le", "-")
    return np.frombuffer(raw, dtype="<f4")


def peak(samples):
    return np.argmax(abs(np.fft.rfft(samples))) * 48000 / len(samples)


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires ffmpeg and ffprobe")
class VideoClipTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = self.root / "source film.mp4"
        self.out = self.root / "result.mp4"
        self.dub = self.root / "mix.wav"
        sf.write(self.dub, .1 * np.sin(np.arange(24123) * 2 * np.pi * 880 / 24000), 24000)

    def movie(self, *, silent=False, offset=0):
        audio = [] if silent else ["-itsoffset", str(offset), "-f", "lavfi", "-i",
                                  "sine=frequency=440:sample_rate=48000:d=3", "-ac", "2", "-c:a", "aac"]
        ffmpeg("-f", "lavfi", "-i", "testsrc2=s=160x90:r=30:d=3", *audio, "-c:v", "libx264",
               "-threads", "2", "-pix_fmt", "yuv420p", self.source)

    def test_extract_silent_model_clip_and_sample_accurate_audio(self):
        self.movie()
        self.assertAlmostEqual(probe_video(self.source), 3.)
        clip, source = render_clip(self.source, .301, 1.314, self.root)
        self.assertLessEqual(abs(probe_video(clip) - 1.013), .04)
        streams = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries",
                                           "stream=codec_type,r_frame_rate", "-of", "csv=p=0", clip])
        self.assertEqual(streams.strip(), b"video,25/1")
        x, rate = sf.read(source)
        self.assertEqual(rate, 48000)
        self.assertEqual(x.shape, (48624, 2))
        self.assertAlmostEqual(peak(x[:, 0]), 440, delta=1)
        with tempfile.TemporaryDirectory() as work:
            recovered = extract_selection_audio(self.source, .301, 1.314, work)
            np.testing.assert_array_equal(sf.read(recovered)[0], x)

    def test_analysis_wav_is_repeatable_and_keeps_video_clock(self):
        self.movie(offset=1)
        first = extract_track(self.source, self.root / "analysis.wav")
        second = extract_track(self.source, self.root / "another.wav")
        self.assertEqual(first.read_bytes(), second.read_bytes())
        samples, rate = sf.read(first)
        self.assertEqual(rate, 16000)
        self.assertEqual(samples.shape, (3 * rate,))
        self.assertLess(np.abs(samples[:14000]).max(), .001)
        self.assertGreater(np.abs(samples[17000:]).max(), .03)

    def test_analysis_needs_an_audio_track(self):
        self.movie(silent=True)
        with self.assertRaisesRegex(ValueError, "no audio track"):
            extract_track(self.source, self.root / "analysis.wav")

    def test_analysis_pads_short_audio_without_overshooting_the_last_frame(self):
        ffmpeg("-f", "lavfi", "-i", "testsrc2=s=160x90:r=24:d=1.04",
               "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:d=0.5",
               "-c:v", "libx264", "-threads", "2", "-c:a", "aac", self.source)
        samples, rate = sf.read(extract_track(self.source, self.root / "analysis.wav"))
        self.assertLess(np.abs(samples[10000:]).max(), .001)
        remaining = probe_video(self.source) - len(samples) / rate
        self.assertGreaterEqual(remaining, 0)
        self.assertLess(remaining, 1 / rate)

    def test_batch_export_sorts_lines_keeps_gaps_and_handles_touching_edits(self):
        self.movie()
        second = self.root / "second.wav"
        tone = .1 * np.sin(np.arange(32000) * 2 * np.pi * 1320 / 32000)
        sf.write(second, np.column_stack([tone, tone]), 32000)
        edits = [(2.5, 3, second), (0, .5, self.dub), (1.5, 2, self.dub), (1., 1.5, second)]
        self.assertEqual(replace_clips_audio(self.source, edits, self.out), self.out)
        self.assertEqual(video_hash(self.out), video_hash(self.source))
        audio = sound(self.out)
        self.assertLess(abs(len(audio) - 144000), 1024)
        for i, freq in enumerate((880, 440, 1320, 880, 440, 1320)):
            self.assertAlmostEqual(peak(audio[i * 24000 + 2400:(i + 1) * 24000 - 2400]), freq, delta=1)

    def test_many_subsecond_edits_do_not_accumulate_timing_errors(self):
        self.movie()
        # A patch can be longer than its slot. Only the exact interval is replaced.
        edits = [(i / 101, (i + 1) / 101, self.dub) for i in range(101)]
        edits.append((2, 3, self.dub))
        replace_clips_audio(self.source, edits, self.out)
        audio = sound(self.out)
        self.assertAlmostEqual(peak(audio[50000:94000]), 440, delta=1)
        self.assertAlmostEqual(peak(audio[98000:142000]), 880, delta=1)
        self.assertLess(abs(len(audio) - 144000), 1024)

    def test_export_rejects_unusable_selections(self):
        self.movie()
        for spans in ([], [(1, 2), (.5, 1.01)], [(0, 0)], [(-.1, 1)], [(1, 4)], [(1, float("nan"))]):
            with self.subTest(spans=spans), self.assertRaises(ValueError):
                replace_clips_audio(self.source, [(a, b, self.dub) for a, b in spans], self.out)
        self.assertFalse(self.out.exists())

    def test_mux_preserves_picture_and_restores_audio_at_end_of_range(self):
        self.movie()
        self.assertEqual(replace_clip_audio(self.source, self.dub, 1, 2, self.out), self.out)
        self.assertEqual(video_hash(self.out), video_hash(self.source))
        self.assertAlmostEqual(probe_video(self.out), 3.)
        x = sound(self.out)
        self.assertLess(abs(len(x) - 144000), 1024)
        for i, freq in enumerate((440, 880, 440)):
            self.assertAlmostEqual(peak(x[i * 48000 + 2400:(i + 1) * 48000 - 2400]), freq, delta=1)

    def test_silent_footage_has_silence_outside_selection(self):
        self.movie(silent=True)
        _, wav = render_clip(self.source, 1, 2, self.root)
        self.assertIsNone(wav)
        for first in (0, 1, 2):
            output = self.root / f"{first}.mp4"
            replace_clip_audio(self.source, self.dub, first, first + 1, output)
            samples = sound(output)
            self.assertLess(abs(len(samples) - 144000), 2048)
            for i in range(3):
                part = samples[i * 48000 + 2400:(i + 1) * 48000 - 2400]
                if first == i:
                    self.assertAlmostEqual(peak(part), 880, delta=1)
                else:
                    self.assertLess(np.abs(part).max(), .001)

    def test_late_audio_keeps_its_offset(self):
        self.movie(offset=1)
        self.assertAlmostEqual(probe_video(self.source), 3.)
        _, wav = render_clip(self.source, .5, 1.5, self.root)
        samples, rate = sf.read(wav)
        self.assertLess(np.abs(samples[:int(.4 * rate)]).max(), .001)
        self.assertGreater(np.abs(samples[int(.6 * rate):]).max(), .03)
        replace_clip_audio(self.source, self.dub, 2, 3, self.out)
        audio = sound(self.out)
        self.assertLess(np.abs(audio[:40000]).max(), .001)
        self.assertAlmostEqual(peak(audio[50000:90000]), 440, delta=1)

    def test_entire_clip_uses_only_the_new_audio_and_pads_its_tail(self):
        self.movie()
        replace_clip_audio(self.source, self.dub, 0, 3, self.out)
        audio = sound(self.out)
        self.assertAlmostEqual(peak(audio[5000:45000]), 880, delta=1)
        self.assertLess(np.abs(audio[52000:]).max(), .001)
        self.assertEqual(video_hash(self.out), video_hash(self.source))

    def test_bad_selections_and_playlists_are_rejected(self):
        self.movie()
        for a, b in ((-1, 1), (2, 1), (0, .1), (0, 4), (0, 11), (0, 10 ** 400),
                     (0, float("nan")), (None, 3)):
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                render_clip(self.source, a, b, self.root)
        playlist = self.root / "fake.mp4"
        playlist.write_text("ffconcat version 1.0\nfile 'source film.mp4'\n")
        for source in (playlist, "https://example.invalid/video.mp4", self.dub):
            with self.subTest(source=source), self.assertRaises(ValueError):
                probe_video(source)
