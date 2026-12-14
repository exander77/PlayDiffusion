import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from playdiffusion.audio_diagnostics import save_dub_capture


class DubCaptureTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.run = self.root / "diagnostics"
        self.metadata = dict(backend="wangp", start_seconds=10.4, end_seconds=11.04,
                             speaker="Speaker 1", text="Fair point.", seed=42)
        self.source = self.root / "private-source.wav"
        self.fitted = self.root / "private-mix.wav"
        self.raw = self.root / "private-render.wav"
        self.reference = self.root / "private-reference.wav"
        original = np.full((30720, 2), .25)
        sf.write(self.source, original, 48000, subtype="PCM_16")
        original[4800:9600] = 0
        sf.write(self.fitted, original, 48000, subtype="PCM_24")
        speech = np.zeros((32000, 2))
        speech[3200:28800] = [.5, -.5]
        speech[3200] = [1., -1.1]
        speech[3201, 0] = 1.05
        sf.write(self.raw, speech, 32000, subtype="FLOAT")
        sf.write(self.reference, np.ones(16000), 16000)

    def report(self, index=1):
        return json.loads((self.run / f"dub-{index:03d}" / "levels.json").read_text())

    def test_native_formats_quiet_regions_levels_and_local_comparison(self):
        with patch("playdiffusion.speaker_embeddings.reference_comparison") as encoder:
            encoder.return_value.return_value = {"final_vs_target": .7}
            self.assertTrue(save_dub_capture(self.run, 1, metadata=self.metadata, original=self.source,
                                             raw=self.raw, fitted=self.fitted, reference=self.reference))
            encoder.assert_called_once_with(self.reference, local_files_only=True)
            self.assertIsNone(encoder.return_value.call_args.args[1])
        report = self.report()
        folder = self.run / "dub-001"
        self.assertEqual({p.name for p in folder.iterdir()}, {"levels.json", "original.wav", "raw.wav", "fitted.wav"})
        self.assertNotIn("private-", json.dumps(report))
        self.assertNotIn("files", self.metadata)
        self.assertEqual(report["text"], "Fair point.")
        self.assertAlmostEqual(report["raw_to_target_duration_ratio"], 1 / .64)
        self.assertAlmostEqual(report["speaker_similarity"]["final_vs_target"], .7)
        self.assertEqual(report["final_vs_original"]["relative_drop_windows_over_12_db"], 5)
        self.assertAlmostEqual(report["final_vs_original"]["deepest_drop_at_seconds"], 10.5)
        for name, path in (("original.wav", self.source), ("raw.wav", self.raw), ("fitted.wav", self.fitted)):
            before, after = sf.info(path), sf.info(folder / name)
            self.assertEqual((before.samplerate, before.channels, before.subtype),
                             (after.samplerate, after.channels, after.subtype))
            np.testing.assert_array_equal(sf.read(path)[0], sf.read(folder / name)[0])
        raw = report["files"]["raw.wav"]
        self.assertEqual(raw["sample_rate_hz"], 32000)
        self.assertEqual(raw["duration_seconds"], 1)
        self.assertAlmostEqual(raw["active_seconds"], .8)
        self.assertAlmostEqual(raw["quiet_seconds"], .2)
        self.assertEqual([(i["start_seconds"], i["end_seconds"]) for i in raw["quiet_intervals"]],
                         [(0., .1), (.9, 1.)])
        self.assertAlmostEqual(raw["first_active_seconds"], .1)
        self.assertAlmostEqual(raw["last_active_end_seconds"], .9)
        self.assertEqual(raw["full_scale_samples_per_channel"], [2, 1])
        self.assertGreater(raw["levels_per_channel"]["peak_dbfs"][0], 0)
        self.assertAlmostEqual(report["files"]["original.wav"]["levels_per_channel"]["rms_dbfs"][0],
                               20 * np.log10(.25))

    def test_failed_fit_and_failed_generation_keep_available_stages(self):
        self.assertTrue(save_dub_capture(self.run, 1, metadata=dict(self.metadata, status="fit failed"),
                                         original=self.source, raw=self.raw))
        self.assertEqual(set(self.report()["files"]), {"original.wav", "raw.wav"})
        self.assertNotIn("final_vs_original", self.report())
        self.assertTrue(save_dub_capture(self.run, 2, metadata=dict(self.metadata, status="worker unavailable")))
        self.assertEqual(self.report(2)["files"], {})
        self.assertEqual(self.report(2)["status"], "worker unavailable")

    def test_raw_only_silence_and_short_final_window(self):
        sf.write(self.raw, np.zeros(321), 16000)
        self.assertTrue(save_dub_capture(self.run, 1, metadata={"backend": "test"}, raw=self.raw))
        report = self.report()
        self.assertNotIn("raw_to_target_duration_ratio", report)
        raw = report["files"]["raw.wav"]
        self.assertEqual(raw["channels"], 1)
        self.assertEqual(raw["levels_per_channel"]["peak_dbfs"], [None])
        self.assertEqual(raw["quiet_seconds"], 321 / 16000)
        self.assertEqual(raw["quiet_intervals"][0]["end_frame_exclusive"], 321)
        self.assertIsNone(raw["first_active_seconds"])

    def test_unavailable_encoder_preserves_audio_and_report(self):
        with patch("playdiffusion.speaker_embeddings.reference_comparison", side_effect=RuntimeError("unavailable")):
            self.assertTrue(save_dub_capture(self.run, 1, metadata=self.metadata, original=self.source,
                                             fitted=self.fitted, reference=self.reference))
        self.assertNotIn("speaker_similarity", self.report())
        self.assertEqual(set(self.report()["files"]), {"original.wav", "fitted.wav"})

    def test_io_and_json_errors_do_not_publish_incomplete_folders(self):
        self.assertFalse(save_dub_capture(self.root / "blocked", 1, metadata=self.metadata,
                                         original=self.source, raw=self.root / "missing.wav"))
        self.assertFalse(save_dub_capture(self.source, 1, metadata=self.metadata))
        self.assertFalse(save_dub_capture(self.run, 1, metadata={"bad": float("inf")}, raw=self.raw))
        self.assertEqual(list(self.run.iterdir()), [])
        self.assertEqual(list((self.root / "blocked").iterdir()), [])
