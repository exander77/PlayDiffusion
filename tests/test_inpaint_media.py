import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf


@unittest.skipUnless(importlib.util.find_spec("gradio"), "requires Gradio")
class InpaintMediaTests(unittest.TestCase):
    def setUp(self):
        from playdiffusion import inpaint_media

        self.ui = inpaint_media
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.audio = str(folder / "extracted.wav")
        self.wave = str(folder / "film-edited.wav")
        for path in (self.audio, self.wave):
            sf.write(path, np.zeros(48000), 48000)
        self.movie = "original.mp4"
        self.review = ([(.2, .4, .2, .4)], self.wave)
        self.binding = (self.movie, self.audio)
        self.order = {"review_id": "first", "media": (self.audio, self.movie, self.wave)}
        self.args = (self.order, self.review, self.audio, self.movie, self.binding)

    def test_slow_movie_import_cannot_replace_new_movie_or_audio(self):
        stage = (*self.binding, "aac")
        self.assertEqual(self.ui.publish_soundtrack(stage, self.movie), (self.audio, self.binding, "aac"))
        for current in ("other.mp4", None):
            self.assertEqual(self.ui.publish_soundtrack(stage, current), self.ui.gr.skip())

    def test_movie_clear_removes_only_its_own_audio_and_codec(self):
        self.assertEqual(self.ui.clear_soundtrack(self.audio, self.binding), (None, None, None))
        for binding in (self.binding, None):
            self.assertEqual(self.ui.clear_soundtrack("different.wav", binding), (self.ui.gr.skip(), None, None))

    def test_browser_only_offers_video_export_for_the_matching_movie(self):
        controls = self.ui.export_controls(*self.args)
        self.assertTrue(controls[0]["visible"])
        self.assertTrue(controls[1]["visible"])
        self.assertFalse(controls[2])
        self.assertEqual(controls[3:], (None, None))
        # Two different videos can share a byte-identical extracted audio file.
        with patch.object(self.ui, "export_edit_video") as mux:
            for binding in (None, ("other.mp4", self.audio), (self.movie, "replacement.wav")):
                args = (*self.args[:4], binding)
                self.assertFalse(self.ui.export_controls(*args)[1]["visible"])
                with self.assertRaises(self.ui.gr.Error):
                    self.ui.encode_edit(*args, "aac", video=True)
            mux.assert_not_called()

    def test_edited_wav_export_is_independent_of_the_original_video(self):
        with patch.object(self.ui, "export_edit_audio", return_value=Path(self.wave)) as encode:
            self.ui.encode_edit(*self.args, "original", video=False)
            self.assertEqual(encode.call_args.args[1], self.movie)
        self.order["media"] = (self.audio, None, self.wave)
        args = (self.order, self.review, self.audio, None, None)
        controls = self.ui.export_controls(*args)
        self.assertTrue(controls[0]["visible"])
        self.assertFalse(controls[1]["visible"])
        with self.assertRaises(self.ui.gr.Error):
            self.ui.encode_edit(*args, "aac", video=True)
        staged = self.ui.encode_edit(*args, "wav", video=False)
        self.assertEqual(self.ui.publish_export(staged, *args, "wav"), self.wave)

    def test_export_reuses_render_and_discards_late_results(self):
        with patch.object(self.ui, "export_edit_video", return_value=Path("result.mp4")) as mux, \
                patch.object(self.ui, "_cache", return_value="result.mp4"):
            staged = self.ui.encode_edit(*self.args, "alac", video=True)
            self.assertEqual(mux.call_args.args[:2], (self.movie, Path(self.wave)))
            self.assertEqual(mux.call_args.args[2].name, "film-edited-alac.mp4")
            self.assertEqual(mux.call_args.args[3], "alac")
        self.assertEqual(self.ui.publish_export(staged, *self.args, "alac"), "result.mp4")
        self.assertEqual(self.ui.publish_export(staged, *self.args, "aac"), self.ui.gr.skip())
        self.order["review_id"] = "next"
        self.assertEqual(self.ui.publish_export(staged, *self.args, "alac"), self.ui.gr.skip())

    def test_timing_warning_accounts_for_offsetting_edits(self):
        self.review[0][:] = [(.1, .2, .1, .3), (.5, .8, .6, .8)]
        self.assertIn("Timing changed", self.ui.export_controls(*self.args)[2])
        self.review[0].clear()
        sf.write(self.wave, np.zeros(48100), 48000)
        self.assertIn("Timing changed", self.ui.export_controls(*self.args)[2])
