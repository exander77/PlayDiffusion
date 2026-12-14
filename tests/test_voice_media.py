import importlib.util
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("gradio"), "requires Gradio")
class VoiceMediaTests(unittest.TestCase):
    def setUp(self):
        from playdiffusion import voice_media

        self.ui = voice_media
        self.review = dict(revision=4, source="audio.wav", movie="film.mp4", full_id="first",
                           full_path="best.wav", recordings=("first.wav", "best.wav"))
        self.order = dict(latest=4, converted=self.review)
        self.binding = ("film.mp4", "audio.wav")
        self.args = (self.order, 4, "audio.wav", "film.mp4", self.binding)

    def test_inpaint_copy_only_transfers_a_matching_movie(self):
        self.assertEqual(self.ui.attached_movie("audio.wav", "film.mp4", self.binding, "aac"),
                         ("film.mp4", self.binding, "aac"))
        self.assertEqual(self.ui.attached_movie("other.wav", None, self.binding, "aac"), (None, None, None))
        with self.assertRaises(self.ui.gr.Error):
            self.ui.attached_movie("other.wav", "film.mp4", self.binding, "aac")

    def test_export_each_full_take_independently(self):
        controls = self.ui.export_controls((4, None, None), *self.args)
        self.assertTrue(controls[0]["visible"])
        self.assertTrue(controls[1]["visible"])
        self.assertIn("best fit", controls[2]["value"])
        for default, audio in ((True, "first.wav"), (False, "best.wav")):
            with patch.object(self.ui, "cache_movie", return_value="result.mp4") as encode:
                staged = self.ui.encode_voice(*self.args, "alac", default=default)
            encode.assert_called_once_with("film.mp4", audio, "alac")
            self.assertEqual(self.ui.publish_voice_export(staged, *self.args, "alac"), "result.mp4")
        self.review["recordings"] = None
        self.assertFalse(self.ui.export_controls((4, None, None), *self.args)[1]["visible"])
        with self.assertRaises(self.ui.gr.Error):
            self.ui.encode_voice(*self.args, "aac", default=True)

    def test_no_exports_for_an_excerpt_audio_only_or_detached_movie(self):
        for movie, binding in ((None, None), ("film.mp4", None), ("other.mp4", ("other.mp4", "audio.wav"))):
            args = (*self.args[:3], movie, binding)
            self.assertEqual(self.ui.export_controls((4,), *args), self.ui.gr.skip())
        self.review.pop("full_id")
        self.assertEqual(self.ui.export_controls((4,), *self.args), self.ui.gr.skip())
        with self.assertRaises(self.ui.gr.Error):
            self.ui.encode_voice(*self.args, "aac", default=False)

    def test_reject_stale_exports_after_codec_setting_or_take_changes(self):
        staged = ("first", "aac", "old.mp4")
        skip = self.ui.gr.skip()
        self.assertEqual(self.ui.publish_voice_export(staged, *self.args, "alac"), skip)
        self.order["latest"] = 5
        self.assertEqual(self.ui.publish_voice_export(staged, *self.args, "aac"), skip)
        self.order["latest"] = 4
        self.review["full_id"] = "second"
        self.assertEqual(self.ui.publish_voice_export(staged, *self.args, "aac"), skip)
