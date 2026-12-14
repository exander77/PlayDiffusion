import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from playdiffusion import video_tab


class ManualDubCaptureTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.captures = self.root / "diagnostics"
        self.enterContext(patch.dict(os.environ, PLAYDIFFUSION_DIAGNOSTICS_DIR=str(self.captures)))
        self.movie, source = self.root / "private.mp4", self.root / "private-source.wav"
        self.samples = .12 * np.sin(.1 * np.arange(32000))
        sf.write(source, self.samples, 16000)
        self.extract = self.enterContext(patch.object(video_tab.video_clip, "render_clip",
                                                    return_value=(self.movie, source)))
        self.enterContext(patch.object(video_tab.video_clip, "preview", return_value=self.movie))
        self.enterContext(patch.object(video_tab, "_cache", side_effect=str))
        self.generate = self.enterContext(patch.object(video_tab.video_dub, "generate",
                                                     return_value=(16000, self.samples)))

    def render(self, **options):
        return video_tab.dub_video(self.movie, 1, 3, "wangp", "A: One.\nB: Two.",
                                   "Quiet", "private-A.wav", "Louder", "private-B.wav",
                                   42, True, True, True, progress=Mock(), **options)

    def test_confirmed_generation_is_opt_in_and_cancel_skips_capture(self):
        self.render(diagnostics=True, territory_confirmed=False)
        self.extract.assert_not_called()
        self.generate.assert_not_called()
        result = self.render(territory_confirmed=True)
        self.assertTrue(result[6]["interactive"])
        self.assertFalse(self.captures.exists())

    def test_success_includes_only_selected_audio_and_settings(self):
        result = self.render(diagnostics=True, territory_confirmed=True)
        folder, = self.captures.glob("*/dub-001")
        self.assertIn(folder.parent.name, result[4])
        self.assertTrue(result[6]["interactive"])
        self.assertEqual({f.name for f in folder.iterdir()},
                         {"original.wav", "raw.wav", "fitted.wav", "levels.json"})
        text = (folder / "levels.json").read_text()
        self.assertNotIn("private", text)
        report = json.loads(text)
        self.assertEqual((report["backend"], report["status"], report["seed"]), ("wangp", "ready", 42))
        self.assertEqual((report["start_seconds"], report["end_seconds"]), (1, 3))
        self.assertEqual(report["turns"][1], {"speaker": "B", "text": "Two.", "direction": "Louder"})

    def test_failed_fit_keeps_original_and_full_raw_audio(self):
        self.generate.return_value = (16000, np.tile(self.samples, 3))
        result = self.render(diagnostics=True, territory_confirmed=True)
        folder, = self.captures.glob("*/dub-001")
        self.assertIn("Could not fit", result[4])
        self.assertIn(folder.parent.name, result[4])
        self.assertFalse(result[6]["interactive"])
        self.assertEqual(sf.info(folder / "original.wav").duration, 2)
        self.assertEqual(sf.info(folder / "raw.wav").duration, 6)
        self.assertFalse((folder / "fitted.wav").exists())
        self.assertEqual(json.loads((folder / "levels.json").read_text())["status"], "fit_failed")

    def test_capture_failure_still_allows_export(self):
        with patch.object(video_tab.audio_diagnostics, "save_dub_capture", return_value=False):
            result = self.render(diagnostics=True, territory_confirmed=True)
        self.assertIn("Could not save dubbing diagnostics", result[4])
        self.assertTrue(result[6]["interactive"])
