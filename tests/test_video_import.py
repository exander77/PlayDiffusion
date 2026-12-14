import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from playdiffusion.video_import import audio_encoder_options, export_edit_video, extract_edit_audio, source_audio_codec


class AudioEncoderTests(unittest.TestCase):
    def test_codec_selection_is_allowlisted_and_respects_channel_limits(self):
        for codec, channels in [("copy", 2), ("-i", 1), ("mp3", 3), ("ac3", 7), ("eac3", 8)]:
            with self.subTest(codec=codec), self.assertRaisesRegex(ValueError, "AAC or ALAC"):
                audio_encoder_options(codec, channels, 48000)
        self.assertIn("48000", audio_encoder_options("aac", 2, 192000))
        self.assertNotIn("-ar", audio_encoder_options("alac", 2, 192000))
        self.assertIn("s32p", audio_encoder_options("alac", 2, 48000))


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires ffmpeg and ffprobe")
class VideoImportTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.wave = self.root / "soundtrack.wav"
        self.output = self.root / "edited film.mp4"

    def video(self, *audio, suffix=".mp4", length=2):
        path = self.root / ("source film" + suffix)
        video_codec = "libvpx-vp9" if suffix == ".webm" else "libx264"
        subprocess.check_call([
            "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", f"color=s=128x72:r=25:d={length}",
            *audio, "-c:v", video_codec, "-threads", "2", path,
        ], timeout=30)
        return path

    @staticmethod
    def streams(path):
        return json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-show_entries",
            "stream=codec_type,codec_name,duration,width,height,avg_frame_rate,channels,sample_rate",
            "-of", "json", path,
        ], timeout=20))["streams"]

    @staticmethod
    def picture_hash(path):
        return subprocess.check_output([
            "ffmpeg", "-nostdin", "-v", "error", "-i", path, "-map", "0:V:0", "-c:v", "copy", "-f", "hash", "-",
        ], timeout=30)

    def test_export_copies_entire_movie_and_replaces_all_audio_with_one_edited_track(self):
        movie = self.video("-f", "lavfi", "-i", "sine=frequency=110:d=11",
                           "-f", "lavfi", "-i", "sine=frequency=220:d=11",
                           "-map", "0:v", "-map", "1:a", "-map", "2:a", "-c:a", "aac", length=11)
        x = np.arange(44100)[:, None] / 44100
        sf.write(self.wave, .1 * np.sin(2 * np.pi * x * [880, 1320]), 44100)
        self.assertEqual(export_edit_video(str(movie), str(self.wave), str(self.output)), self.output)
        self.assertEqual(self.picture_hash(movie), self.picture_hash(self.output))
        video, audio = self.streams(self.output)
        self.assertEqual((video["width"], video["height"], video["avg_frame_rate"]), (128, 72, "25/1"))
        self.assertAlmostEqual(float(video["duration"]), 11., places=4)
        self.assertAlmostEqual(float(audio["duration"]), 11., delta=.025)
        self.assertEqual((audio["codec_name"], audio["channels"], audio["sample_rate"]), ("aac", 2, "44100"))
        samples, rate = sf.read(extract_edit_audio(self.output, self.root / "roundtrip.wav"))
        np.testing.assert_array_equal(np.abs(np.fft.rfft(samples[:rate], axis=0)).argmax(axis=0), [880, 1320])
        self.assertLess(np.abs(samples[rate * 2:]).max(), .001)
        data = self.output.read_bytes()
        self.assertLess(data.index(b"moov"), data.index(b"mdat"))

    def test_alac_keeps_24_bit_sound_and_late_start_but_trims_after_last_frame(self):
        movie = self.video("-itsoffset", "0.5", "-f", "lavfi", "-i", "sine=sample_rate=48000:d=2",
                           "-c:a", "pcm_s24le", suffix=".mov")
        extract_edit_audio(movie, self.wave)
        audio, rate = sf.read(self.wave, dtype="int32")
        audio[28000:29000] += 256  # Signal below the 16-bit quantization step.
        sf.write(self.wave, audio, rate, subtype="PCM_24")
        export_edit_video(movie, self.wave, self.output, audio_format="alac")
        self.assertEqual(source_audio_codec(self.output), "alac")
        self.assertEqual(self.picture_hash(movie), self.picture_hash(self.output))
        decoded, out_rate = sf.read(extract_edit_audio(self.output, self.root / "lossless.wav"), dtype="int32")
        self.assertEqual(rate, out_rate)
        np.testing.assert_array_equal(decoded, audio[:2 * rate])

    def test_original_matches_first_track_codec_and_keeps_multiple_channels(self):
        movie = self.video("-f", "lavfi", "-i", "anullsrc=r=48000:cl=5.1:d=1",
                           "-f", "lavfi", "-i", "sine=d=1", "-map", "0:v", "-map", "1:a", "-map", "2:a",
                           "-c:a:0", "ac3", "-c:a:1", "aac", length=1)
        self.assertEqual(source_audio_codec(movie), "ac3")
        extract_edit_audio(movie, self.wave)
        self.assertEqual(source_audio_codec(self.wave), "pcm_f32le")
        export_edit_video(movie, self.wave, self.output, audio_format="original")
        _, track = self.streams(self.output)
        self.assertEqual((track["codec_name"], track["channels"]), ("ac3", 6))

    def test_original_does_not_silently_change_an_unsupported_codec(self):
        movie = self.video("-f", "lavfi", "-i", "sine=d=1", "-c:a", "pcm_s16le", suffix=".mov")
        extract_edit_audio(movie, self.wave)
        with self.assertRaisesRegex(ValueError, "AAC or ALAC"):
            export_edit_video(movie, self.wave, self.output, audio_format="original")
        self.assertFalse(self.output.exists())

    def test_mp4_supports_other_original_codecs(self):
        for codec, encoder in (("mp3", "libmp3lame"), ("opus", "libopus"), ("eac3", "eac3")):
            with self.subTest(codec=codec):
                movie = self.video("-f", "lavfi", "-i", "sine=sample_rate=48000:d=1",
                                   "-c:a", encoder, suffix=f"-{codec}.mkv", length=1)
                wave = extract_edit_audio(movie, self.root / f"{codec}.wav")
                output = export_edit_video(movie, wave, self.root / f"{codec}.mp4", "original")
                self.assertEqual(source_audio_codec(output), codec)

    def test_export_rejects_bad_audio_playlists_and_overwrite(self):
        movie = self.video("-f", "lavfi", "-i", "sine=d=2", "-c:a", "aac")
        self.wave.write_text("ffconcat version 1.0\nfile 'source film.mp4'\n")
        for bad in (self.wave, self.root / "missing.wav", "https://example.invalid/x.wav"):
            with self.subTest(source=bad), self.assertRaises(ValueError):
                source_audio_codec(bad)
            with self.assertRaises(ValueError):
                export_edit_video(movie, bad, self.output)
        sf.write(self.wave, np.zeros(48000), 48000)
        with self.assertRaises(ValueError):
            export_edit_video(movie, self.wave, self.output, audio_format="copy")
        self.assertFalse(self.output.exists())
        self.output.write_bytes(b"untouched")
        with self.assertRaises(ValueError):
            export_edit_video(movie, self.wave, self.output)
        self.assertEqual(self.output.read_bytes(), b"untouched")
        target = self.root / "missing.mp4"
        link = self.root / "link.mp4"
        link.symlink_to(target)
        with self.assertRaisesRegex(ValueError, "already exists"):
            export_edit_video(movie, self.wave, link)
        self.assertFalse(target.exists())

    def test_mp4_uses_first_track_and_preserves_rate_stereo_and_cache_bytes(self):
        movie = self.video("-f", "lavfi", "-i", "aevalsrc=0.1*sin(880*PI*t)|0.1*sin(1320*PI*t):s=44100:d=2",
                           "-f", "lavfi", "-i", "sine=frequency=110:sample_rate=48000:d=2",
                           "-map", "0:v", "-map", "1:a", "-map", "2:a", "-c:a", "aac")
        self.assertEqual(extract_edit_audio(str(movie), str(self.wave)), self.wave)
        samples, rate = sf.read(self.wave)
        self.assertEqual(rate, 44100)
        self.assertEqual(samples.shape, (2 * rate, 2))
        self.assertEqual(sf.info(self.wave).subtype, "FLOAT")
        np.testing.assert_array_equal(np.abs(np.fft.rfft(samples, axis=0)).argmax(axis=0), [880, 1320])
        repeat = extract_edit_audio(movie, self.root / "second.wav")
        self.assertEqual(self.wave.read_bytes(), repeat.read_bytes())

    def test_mov_remux_preserves_the_mp4_soundtrack_for_asr_cache(self):
        source = self.video("-f", "lavfi", "-i", "sine=sample_rate=48000:d=2", "-ac", "2", "-c:a", "aac")
        quicktime = self.root / "dialogue.MOV"
        subprocess.check_call([
            "ffmpeg", "-nostdin", "-v", "error", "-i", source, "-c", "copy", "-f", "mov", quicktime,
        ], timeout=30)
        self.assertEqual(source_audio_codec(quicktime), "aac")
        reference = extract_edit_audio(quicktime, self.root / "reference.wav")
        self.assertEqual(reference.read_bytes(), extract_edit_audio(source, self.wave).read_bytes())

    def test_timeline_keeps_late_start_and_speech_after_last_frame(self):
        movie = self.video("-itsoffset", "0.5", "-f", "lavfi", "-i", "sine=sample_rate=48000:d=2",
                           "-c:a", "pcm_s24le", suffix=".mov")
        samples, rate = sf.read(extract_edit_audio(movie, self.wave))
        self.assertEqual(rate, 48000)
        self.assertEqual(samples.shape, (120000,))
        self.assertEqual(np.abs(samples[:24000]).max(), 0.)
        self.assertGreater(np.abs(samples[96000:]).max(), .1)

    def test_lossless_multichannel_audio_keeps_all_pcm_bits(self):
        pcm = self.root / "original.wav"
        samples = np.random.default_rng(42).integers(-2**31, 2**31, (48000, 6), dtype=np.int32)
        sf.write(pcm, samples, 48000, subtype="PCM_32")
        movie = self.video("-i", pcm, "-c:a", "copy", suffix=".mov", length=1)
        decoded, rate = sf.read(extract_edit_audio(movie, self.wave), dtype="int32")
        self.assertEqual(rate, 48000)
        np.testing.assert_array_equal(decoded, samples)

    def test_short_audio_is_padded_to_picture_duration(self):
        movie = self.video("-f", "lavfi", "-i", "sine=sample_rate=16000:d=1", "-c:a", "pcm_s16le", suffix=".mkv")
        samples, rate = sf.read(extract_edit_audio(movie, self.wave))
        self.assertEqual(rate, 16000)
        self.assertEqual(len(samples), 32000)
        self.assertGreater(np.abs(samples[:rate]).max(), .1)
        self.assertEqual(np.abs(samples[rate:]).max(), 0.)

    def test_webm_opus_decodes_to_mono(self):
        movie = self.video("-f", "lavfi", "-i", "sine=sample_rate=48000:d=2", "-c:a", "libopus", suffix=".webm")
        info = sf.info(extract_edit_audio(movie, self.wave))
        self.assertEqual((info.samplerate, info.channels), (48000, 1))
        self.assertAlmostEqual(info.duration, 2., delta=.03)

    def test_missing_soundtrack_and_unsupported_sources_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "no audio track"):
            extract_edit_audio(self.video(), self.wave)
        playlist = self.root / "playlist.mp4"
        playlist.write_text("ffconcat version 1.0\nfile 'source film.mp4'\n")
        with self.assertRaises(ValueError):
            extract_edit_audio(playlist, self.wave)
        self.assertFalse(self.wave.exists())

    def test_large_decode_rejected_before_render(self):
        with patch("playdiffusion.video_import._probe", return_value=(43200, {"sample_rate": 96000, "channels": 6})), \
                patch("playdiffusion.video_import._run", return_value=b'{"streams":[{}]}') as run:
            with self.assertRaisesRegex(ValueError, "too large"):
                extract_edit_audio(self.root / "source.mp4", self.wave)
            self.assertEqual(run.call_count, 1)
