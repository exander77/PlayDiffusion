import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from playdiffusion.audio_export import export_edit_audio


class AudioExportTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.wave = self.root / "film 03-edited-playdiffusion-2.000s-3.000s.wav"
        self.source = self.root / "source.wav"
        self.rate = 44100
        ticks = np.arange(self.rate) / self.rate
        sf.write(self.wave, .2 * np.column_stack([np.sin(2 * np.pi * frequency * ticks)
                                                  for frequency in (440, 660)]), self.rate, subtype="PCM_24")
        sf.write(self.source, np.zeros(self.rate), self.rate, subtype="PCM_16")

    def test_existing_wave_is_reused_and_explicit_format_ignores_source(self):
        with patch("playdiffusion.audio_export.source_audio_codec", return_value="pcm_s24le") as probe, \
                patch("playdiffusion.audio_export._run") as encode:
            self.assertEqual(export_edit_audio(self.wave, None, "wav", self.root), self.wave)
            probe.assert_not_called()
            self.assertEqual(export_edit_audio(self.wave, self.source, "original", self.root), self.wave)
            probe.assert_called_once_with(self.source)
            encode.assert_not_called()

    def test_unsupported_formats_never_fall_back_to_lossy_encoding(self):
        with patch("playdiffusion.audio_export.source_audio_codec", return_value="unsupported") as probe, \
                patch("playdiffusion.audio_export._run") as encode:
            with self.assertRaisesRegex(ValueError, "supported audio format"):
                export_edit_audio(self.wave, self.source, "../aac", self.root)
            probe.assert_not_called()
            with self.assertRaisesRegex(ValueError, "original audio codec"):
                export_edit_audio(self.wave, self.source, "original", self.root)
            encode.assert_not_called()

    def test_missing_and_empty_edits_cannot_be_exported(self):
        with self.assertRaisesRegex(ValueError, "Run Inpaint"):
            export_edit_audio(None, self.source, "wav", self.root)
        sf.write(self.wave, np.empty(0), self.rate)
        with self.assertRaisesRegex(ValueError, "Run Inpaint"):
            export_edit_audio(self.wave, self.source, "wav", self.root)

    def test_existing_export_is_never_overwritten_or_returned_as_a_new_edit(self):
        destination = self.wave.with_suffix(".flac")
        destination.write_bytes(b"old")
        with self.assertRaisesRegex(ValueError, "already exists"):
            export_edit_audio(self.wave, self.source, "flac", self.root)
        self.assertEqual(destination.read_bytes(), b"old")

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires ffmpeg and ffprobe")
    def test_requested_codecs_and_original_use_edited_samples(self):
        before = self.wave.read_bytes()
        original_dir = self.root / "original exports"
        original_dir.mkdir()
        for codec, suffix in (("aac", ".m4a"), ("alac", ".m4a"), ("mp3", ".mp3"), ("flac", ".flac")):
            with self.subTest(codec=codec):
                result = export_edit_audio(self.wave, self.source, codec, self.root)
                self.assertEqual(result.suffix, suffix)
                self.assertIn(self.wave.stem, result.stem)
                # The encoded file supplies only the codec for the second pass.
                repeated = export_edit_audio(self.wave, result, "original", original_dir)
                for path in (result, repeated):
                    probe = subprocess.check_output([
                        "ffprobe", "-v", "error", "-show_entries", "stream=codec_name,channels,sample_rate",
                        "-of", "json", path,
                    ], timeout=15)
                    stream, = json.loads(probe)["streams"]
                    self.assertEqual((stream["codec_name"], stream["channels"], int(stream["sample_rate"])),
                                     (codec, 2, self.rate))
                pcm = subprocess.check_output(["ffmpeg", "-v", "error", "-i", result,
                                               "-f", "s32le", "-c:a", "pcm_s32le", "pipe:1"], timeout=15)
                decoded = np.frombuffer(pcm, dtype="<i4").reshape(-1, 2)
                if codec in ("flac", "alac"):
                    np.testing.assert_array_equal(decoded, sf.read(self.wave, dtype="int32")[0])
                else:
                    self.assertAlmostEqual(len(decoded) / self.rate, 1, delta=.05)
                    peaks = np.abs(np.fft.rfft(decoded[:self.rate], axis=0)).argmax(axis=0)
                    np.testing.assert_array_equal(peaks, [440, 660])
        self.assertEqual(self.wave.read_bytes(), before)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires ffmpeg and ffprobe")
    def test_original_pcm_precision_can_differ_from_rendered_wav(self):
        folder = self.root / "pcm"
        folder.mkdir()
        result = export_edit_audio(self.wave, self.source, "original", folder)
        self.assertEqual(result, folder / self.wave.name)
        self.assertEqual(sf.info(result).subtype, "PCM_16")
        self.assertEqual(sf.info(self.wave).subtype, "PCM_24")
        self.assertEqual(sf.info(result).channels, 2)
        self.assertGreater(np.max(np.abs(sf.read(result)[0])), .19)
