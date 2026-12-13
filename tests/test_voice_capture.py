import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from playdiffusion.audio_diagnostics import save_voice_capture


class VoiceCaptureTests(unittest.TestCase):
    def setUp(self):
        self.run = Path(self.enterContext(tempfile.TemporaryDirectory())) / "run"
        # 24-bit PCM is left-aligned when read as int32. Keep one channel silent.
        original = np.zeros((800, 2), dtype=np.int32)
        original[::2, 0] = 1234567 << 8
        self.turn = dict(rate=16000, subtype="PCM_24", start_frame=32000,
                         original=original, raw_render=np.linspace(-.75, 1.1, len(original)),
                         final=-original, backend="seed-vc", preview=True,
                         settings={"steps": 30, "similarity": .7}, mix={"fade_frames": 240})

    def test_selected_turn_preserves_pcm_and_pre_mix_float_levels(self):
        self.turn["speaker_similarity"] = {"raw_vs_target": .52, "short_clip": True}
        self.assertTrue(save_voice_capture(self.run, 1, **self.turn))
        capture = self.run / "voice-001"
        report = json.loads((capture / "levels.json").read_text())
        self.assertEqual(report["backend"], "seed-vc")
        self.assertTrue(report["preview"])
        self.assertFalse(report["reused_preview"])
        self.assertFalse(report["skipped_silence"])
        self.assertEqual(report["generation_settings"], self.turn["settings"])
        self.assertEqual(report["mix"], self.turn["mix"])
        self.assertEqual(report["speaker_similarity"], self.turn["speaker_similarity"])
        self.assertEqual(report["sample_rate_hz"], 16000)
        self.assertEqual(report["selection_in_recording"], {
            "start_frame": 32000, "end_frame_exclusive": 32800,
            "start_seconds": 2, "end_seconds": 2.05,
        })
        expected = {"original.wav": self.turn["original"] / 2**31,
                    "raw-render.wav": self.turn["raw_render"].astype(np.float32)[:, None],
                    "final.wav": self.turn["final"] / 2**31}
        self.assertEqual(set(report["files"]), set(expected))
        self.assertEqual({p.name for p in capture.iterdir()}, {*expected, "levels.json"})
        for name, audio in expected.items():
            saved, rate = sf.read(capture / name, always_2d=True)
            self.assertEqual(rate, 16000)
            np.testing.assert_array_equal(saved, audio)
            info = report["files"][name]
            subtype = "FLOAT" if name == "raw-render.wav" else "PCM_24"
            self.assertEqual(sf.info(capture / name).subtype, subtype)
            self.assertEqual(info["subtype"], subtype)
            self.assertEqual((info["frames"], info["channels"]), saved.shape)
            levels = info["splice_levels_per_channel"]
            for channel, samples in enumerate(saved.T):
                peak, rms = abs(samples).max(), np.sqrt(np.mean(samples**2))
                for key, value in (("peak_dbfs", peak), ("rms_dbfs", rms)):
                    if value == 0:
                        self.assertIsNone(levels[key][channel])
                    else:
                        self.assertAlmostEqual(levels[key][channel], 20 * np.log10(value))

    def test_cached_preview_and_skipped_silence_distinguish_missing_raw_audio(self):
        self.turn.update(raw_render=None, preview=False)
        for index, silent in enumerate((False, True), 1):
            if silent:
                self.turn.update(original=np.zeros_like(self.turn["original"]),
                                 final=np.zeros_like(self.turn["final"]))
            self.assertTrue(save_voice_capture(self.run, index, **self.turn, skipped_silence=silent))
            capture = self.run / f"voice-{index:03d}"
            report = json.loads((capture / "levels.json").read_text())
            self.assertFalse(report["preview"])
            self.assertEqual(report["skipped_silence"], silent)
            self.assertEqual(report["reused_preview"], not silent)
            self.assertNotIn("speaker_similarity", report)
            self.assertNotIn("raw_vs_original", report)
            self.assertEqual(set(report["files"]), {"original.wav", "final.wav"})
            self.assertFalse((capture / "raw-render.wav").exists())

    def test_capture_failure_never_publishes_partial_audio(self):
        self.turn["mix"] = {"gain": float("inf")}
        self.assertFalse(save_voice_capture(self.run, 1, **self.turn))
        self.assertEqual(list(self.run.iterdir()), [])
        blocked = self.run / "blocked"
        blocked.touch()
        self.assertFalse(save_voice_capture(blocked, 2, **self.turn))

    def test_drop_diagnostics_separate_model_dips_from_a_uniform_volume_difference(self):
        x = self.turn["original"]
        raw = x.mean(axis=1) / 2**31 * .25
        raw[320:640] *= .05
        self.turn.update(raw_render=raw, final=x // 2)
        self.assertTrue(save_voice_capture(self.run, 1, **self.turn))
        report = json.loads((self.run / "voice-001/levels.json").read_text())
        self.assertEqual(report["raw_vs_original"]["relative_drop_windows_over_12_db"], 1)
        self.assertAlmostEqual(report["raw_vs_original"]["deepest_drop_at_seconds"], 2.02)
        self.assertEqual(report["final_vs_original"]["relative_drop_windows_over_12_db"], 0)
        self.assertIsNone(report["final_vs_original"]["deepest_drop_at_seconds"])

    def test_short_burst_is_reported_at_recording_time_and_digital_silence_is_finite(self):
        x = np.full((800, 2), 1 << 26, dtype="int32")
        y = x.copy()
        y[320:640] *= 4
        self.turn.update(original=x, final=y)
        self.assertTrue(save_voice_capture(self.run, 1, **self.turn))
        result = json.loads((self.run / "voice-001/levels.json").read_text())["final_vs_original"]
        self.assertEqual(result["window_frames"], 320)
        self.assertAlmostEqual(result["largest_change_at_seconds"], 2.02)
        self.assertAlmostEqual(result["largest_rms_change_db"], 20 * np.log10(4))
        self.assertAlmostEqual(result["mean_absolute_rms_change_db"], 20 * np.log10(4) * .4)
        self.turn.update(original=x * 0, final=y * 0, raw_render=None, skipped_silence=True)
        self.assertTrue(save_voice_capture(self.run, 2, **self.turn))
        quiet = json.loads((self.run / "voice-002/levels.json").read_text())["final_vs_original"]
        self.assertEqual(quiet["mean_absolute_rms_change_db"], 0)
        self.assertIsNone(quiet["treble_share_change_above_3500_hz_db"])
