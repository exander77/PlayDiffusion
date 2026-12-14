import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from playdiffusion import video_project as project
from playdiffusion.video_editor import (
    _analyze_upload, _build_movie, _notice, _publish_analysis, _publish_results, _table, _update,
)


class VideoProjectTests(unittest.TestCase):
    def setUp(self):
        track = Path(self.enterContext(tempfile.TemporaryDirectory())) / "guide.wav"
        sf.write(track, np.sin(.1 * np.arange(16000 * 10)) * .2, 16000)
        rows = [dict(id=str(n), original="Hi.", text="Hi.", speaker=speaker, selected=n != 1,
                     start=n * 3, end=n * 3 + 2, words=[dict(word="Hi.", start=n * 3, end=n * 3 + 2)])
                for n, speaker in enumerate(["Speaker 1", "Uncertain", "Speaker 2"])]
        self.plan = project.new_project("film.mp4", str(track), 10, rows, ["Speaker 1", "Speaker 2"], "dramabox")
        self.edits = [[r["id"], r["speaker"], r["text"], r["selected"]] for r in rows]
        self.cards = ["Alice", "dramabox", "quiet", "upload", None, None, None,
                      "Bob", "cosyvoice", "", "sentences", None, 6, None]
        self.render = self.enterContext(patch.object(project.video_engine, "render_turn"))
        self.render.return_value = dict(original="a", preview="b", raw="c", mixed="d", status="ok")

    def reviewed(self):
        payload = json.dumps([self.plan["version"], self.edits])
        return project.edited_project(self.plan, "film.mp4", payload, self.cards)

    def generate(self, plan, takes=None, redo=None, seed=42):
        return project.generate(plan, project.jobs_for(plan, {}), takes, seed, {}, False,
                                lambda path: path, Mock(), redo)

    def click(self, action="build", takes=None, *, backup="off", consent="", diagnostics=False):
        values = json.dumps([self.plan["version"], self.edits])
        with patch("playdiffusion.video_editor._cache", side_effect=str):
            return _update(action, self.plan, "film.mp4", values, None, None, "dramabox",
                           takes, 42, True, True, True, diagnostics, backup, consent, *self.cards, progress=Mock())

    def test_analysis_only_starts_for_a_new_transcript_upload_and_ignores_late_results(self):
        result = self.plan, "Recognized"
        with patch("playdiffusion.video_editor.analyze", return_value=result) as analyze:
            for mode, auto, current in (("manual", True, None), ("transcript", False, None),
                                        ("transcript", True, self.plan)):
                self.assertIsNone(_analyze_upload("film.mp4", mode, auto, current, progress=Mock()))
            analyze.assert_not_called()
            self.assertEqual(_analyze_upload("film.mp4", "transcript", True, None, progress=Mock()), result)
            analyze.assert_called_once()
        self.assertEqual(_publish_analysis(result, "other.mp4"), _publish_analysis(None, None))
        self.assertEqual(_publish_analysis(result, "film.mp4")[0], self.plan)

    def test_a_replaced_project_cannot_publish_an_old_movie(self):
        staged = self.plan["version"], ("ready.mp4",)
        self.assertEqual(_publish_results(staged, self.plan), staged[1])
        self.assertEqual(_publish_results(staged, None), _publish_results(staged, {"version": "new"}))
        self.assertNotEqual(_publish_results(staged, None), staged[1])
        self.assertIsNone(_notice("No selection", clear_download=True)[-1])

    def test_enable_capture_after_generation_reuses_matching_takes(self):
        self.edits[2][-1] = False
        self.render.return_value.update(source="source.wav", face_frames=4)
        with patch.object(project.audio_diagnostics, "save_dub_capture") as save, \
                patch.object(project.video_clip, "extract_selection_audio", return_value="recovered.wav") as recover:
            first = self.click("generate")
            save.assert_not_called()
            cached = self.click("generate", first[4], diagnostics=True)
            self.render.assert_called_once()
            recover.assert_called_once()
            self.assertIn("Saved diagnostics for 1 of 1", cached[5])
            fields = save.call_args.kwargs
            self.assertTrue(fields["metadata"]["reused"])
            self.assertEqual(fields["metadata"]["face_frames"], 4)
            self.assertEqual(fields["original"], "recovered.wav")
            self.assertEqual((fields["raw"], fields["fitted"]), ("c", "d"))
            self.edits[0][2] = "New line."
            again = self.click("generate", cached[4], diagnostics=True)
            self.assertIn("1 of 1 takes ready", again[5])
            self.assertEqual(self.render.call_count, 2)
            self.assertEqual(save.call_args.kwargs["original"], "source.wav")
            self.assertFalse(save.call_args.kwargs["metadata"]["reused"])
            self.assertEqual(save.call_args.kwargs["metadata"]["text"], "New line.")
            recover.assert_called_once()

    def test_diagnostics_do_not_lose_failed_fits_or_block_a_dub(self):
        self.render.side_effect = [dict(self.render.return_value, mixed=None), RuntimeError("private path")]
        with patch.object(project.audio_diagnostics, "save_dub_capture") as save:
            result = self.click("generate", diagnostics=True)
            self.assertIn("0 of 2 takes ready", result[5])
            fit, failed = [call.kwargs for call in save.call_args_list]
            self.assertEqual(fit["metadata"]["status"], "fit_failed")
            self.assertEqual(fit["raw"], "c")
            self.assertIsNone(fit["fitted"])
            self.assertEqual(failed["metadata"]["error_type"], "RuntimeError")
            self.assertNotIn("private path", json.dumps(failed["metadata"]))
            self.render.side_effect = None
            save.side_effect = OSError("permission denied")
            retry = self.click("generate", result[4], diagnostics=True)
            self.assertIn("2 of 2 takes ready", retry[5])
            self.assertIn("Could not save", retry[5])

    def test_partial_movie_keeps_all_parts_of_an_incomplete_sentence_original(self):
        jobs = [dict(key=key, ids=[line], error="") for key, line in (("a", "0"), ("b", "0"), ("c", "2"))]
        takes = {key: {"mixed": "ready.wav"} for key in ("a", "c")}
        report = []
        with patch("playdiffusion.video_editor._export") as export:
            _build_movie(self.plan, jobs, takes, report, Mock())
            export.assert_called_once_with(self.plan, jobs[2:], takes, partial=True)
        self.assertIn("Kept original audio for #1", "".join(report))

    @patch.object(project.video_clip, "replace_clips_audio", side_effect=lambda path, edits, output: output)
    def test_build_retries_only_missing_takes_and_exports_complete_lines(self, mux):
        self.render.side_effect = [self.render.return_value, RuntimeError("model unavailable")]
        partial = self.click()
        self.assertIn("partial-dub", partial[-1])
        self.assertIn("Kept original audio for #3", partial[5])
        self.assertIn("model unavailable", partial[5])
        self.assertEqual(mux.call_args.args[1], [(0, 2, "d")])
        with self.assertRaisesRegex(ValueError, "1 selected"):
            self.click("export", partial[4])
        self.render.side_effect = None
        ready = self.click(takes=partial[4])
        self.assertIn("All selected lines were dubbed", ready[5])
        self.assertTrue(ready[-1].endswith("film-dubbed-2-takes.mp4"))
        self.assertEqual(mux.call_args.args[1], [(0, 2, "d"), (6, 8, "d")])
        self.assertIn("Reused", self.click(takes=ready[4])[5])
        self.assertEqual(self.render.call_count, 3)

    @patch.object(project.video_clip, "replace_clips_audio", side_effect=lambda path, edits, output: output)
    def test_timing_error_explained_and_backup_uses_original_voice_and_bounds(self, mux):
        self.plan["rows"][0]["end"] = .64
        self.cards[1], self.cards[4] = "cineforge", "alice.wav"
        self.edits[2][-1] = False
        failed = self.click()
        self.assertIsNone(failed[-1])
        self.assertIn("2.12 s minimum", failed[5])
        with self.assertRaisesRegex(ValueError, r"#1 .*0\.64 s.*2\.12 s minimum"):
            self.click("export", failed[4])
        mux.assert_not_called()
        self.render.assert_not_called()
        ready = self.click(backup="cosyvoice")
        _, job, speaker, _ = self.render.call_args.args
        self.assertEqual((job["backend"], speaker["backend"], speaker["reference"]),
                         ("cosyvoice", "cosyvoice", "alice.wav"))
        self.assertIn("backup for Fun-CineForge", ready[5])
        self.assertEqual(mux.call_args.args[1], [(0, .64, "d")])

    @patch.object(project.video_clip, "replace_clips_audio", side_effect=lambda path, edits, output: output)
    def test_h3_backup_requires_confirmation_before_any_generation(self, mux):
        self.plan["rows"][0]["end"] = .64
        self.cards[1] = "cineforge"
        with self.assertRaisesRegex(ValueError, "Confirm"):
            self.click(backup="wangp")
        self.assertIn("Cancelled", self.click(backup="wangp", consent="cancel")[5])
        self.render.assert_not_called()
        mux.assert_not_called()
        self.click(backup="wangp", consent="confirmed")
        first = self.render.call_args_list[0]
        self.assertEqual(first.args[1]["backend"], "wangp")
        self.assertTrue(first.kwargs["territory_confirmed"])
        mux.assert_called_once()

    @patch.object(project.video_clip, "replace_clips_audio", side_effect=RuntimeError("mux failed"))
    def test_build_keeps_takes_after_export_failure(self, mux):
        failed = self.click()
        self.assertIn("mux failed", failed[5])
        self.assertIsNone(failed[-1])
        mux.side_effect = lambda path, edits, output: output
        self.assertTrue(self.click("export", failed[4])[-1].endswith(".mp4"))
        self.assertEqual(self.render.call_count, 2)

    def test_browser_cannot_change_times_or_replay_an_old_form(self):
        self.edits[1][-1] = True
        self.assertFalse(self.reviewed()["rows"][1]["selected"])
        self.edits[1][1] = "Speaker 2"
        self.assertTrue(self.reviewed()["rows"][1]["selected"])
        self.edits[1][0] = "old"
        with self.assertRaisesRegex(ValueError, "dialogue changed"):
            self.reviewed()
        with self.assertRaisesRegex(ValueError, "Analyze"):
            project.edited_project(self.plan, "other.mp4", "", self.cards)
        self.edits[1][0] = "1"
        self.cards[7] = "alice"
        with self.assertRaisesRegex(ValueError, "unique"):
            self.reviewed()

    def test_dialogue_and_names_are_escaped_and_preserved_on_add(self):
        self.edits[0][2] = "</textarea><img>"
        self.cards[0] = "<Alice>"
        edited = self.reviewed()
        changed = project.restructure(edited, "add", None, None, "cosyvoice")
        self.assertEqual(changed["rows"][0]["text"], "</textarea><img>")
        self.assertEqual(len(changed["speakers"]), 3)
        table = _table(changed)
        self.assertNotIn("<img>", table)
        self.assertIn("&lt;Alice&gt;", table)
        self.assertIn("&lt;/textarea&gt;", table)
        self.assertNotEqual(changed["version"], edited["version"])

    def test_seed_only_affects_new_takes_and_individual_retries(self):
        plan = self.reviewed()
        takes, errors, _ = self.generate(plan)
        self.assertFalse(errors)
        self.assertEqual(len(takes), 2)
        self.assertEqual(self.render.call_count, 2)
        self.generate(plan, takes, seed=44)
        self.assertEqual(self.render.call_count, 2)
        result, _, key = self.generate(plan, takes, redo="2", seed=50)
        self.assertEqual(self.render.call_count, 3)
        self.assertEqual(self.render.call_args.args[1]["ids"], ["2"])
        self.assertEqual(result[key]["seed"], 50)
        self.assertEqual(takes[key]["seed"], 42)
        self.render.side_effect = RuntimeError("model unavailable")
        retry, errors, _ = self.generate(plan, result, redo="2")
        self.assertEqual(retry, result)
        self.assertIn("model unavailable", errors[0][1])

    def test_edit_invalidates_only_that_take_and_blocks_stale_export(self):
        plan = self.reviewed()
        jobs = project.jobs_for(plan, {})
        takes, _, _ = self.generate(plan)
        with patch.object(project.video_clip, "replace_clips_audio") as mux:
            project.export(plan, jobs, takes, "out.mp4")
            self.assertEqual(mux.call_args.args[1], [(0, 2, "d"), (6, 8, "d")])
            self.edits[0][2] = "A changed line."
            updated = self.reviewed()
            with self.assertRaisesRegex(ValueError, "1 selected"):
                project.export(updated, project.jobs_for(updated, {}), takes, "out.mp4")
            self.generate(updated, takes)
            self.assertEqual(self.render.call_count, 3)
            self.assertEqual(self.render.call_args.args[1]["text"], "A changed line.")
            self.cards[-2] = 0
            self.assertNotEqual(jobs[1]["key"], project.jobs_for(self.reviewed(), {})[1]["key"])

    def test_no_h3_analysis_or_generation_on_a_missing_confirmation(self):
        self.cards[8] = "wangp"
        plan = self.reviewed()
        with self.assertRaisesRegex(ValueError, "Confirm"):
            self.generate(plan)
        self.render.assert_not_called()
        self.generate(plan, redo="0")
        self.assertEqual(self.render.call_count, 1)
        self.assertEqual(self.render.call_args.args[1]["backend"], "dramabox")

    def test_invalid_reference_does_not_discard_successful_line(self):
        self.cards[-2] = None
        plan = self.reviewed()
        takes, errors, _ = self.generate(plan)
        self.assertEqual(len(takes), 1)
        self.assertIn("first sentence", errors[0][1])
        self.assertEqual(self.render.call_count, 1)
        self.assertIn("Bob", errors[0][0])

    def test_generate_explains_empty_selection_missing_reference_and_reuse(self):
        for edit in self.edits:
            edit[-1] = False
        with self.assertRaisesRegex(ValueError, "No lines selected"):
            self.generate(self.reviewed())
        self.edits[0][-1] = True
        self.cards[1] = "cineforge"
        self.plan["rows"][0]["end"] = 2.4
        _, errors, _ = self.generate(self.reviewed())
        self.render.assert_not_called()
        self.assertIn("voice reference", errors[0][1])
        self.cards[1] = "dramabox"
        result = self.click("generate")
        self.assertIn("1 of 1 takes ready", result[5])
        self.assertIn("Reused", self.click("generate", result[4])[5])
        self.render.assert_called_once()
        self.assertIn("&lt;line&gt;", _notice("<line>")[5])
