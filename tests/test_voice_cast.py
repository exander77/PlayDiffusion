import importlib.util
import json
import os
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from playdiffusion import voice_cast
from playdiffusion.voice_workflow import sentence_index


class VoiceCastTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = str(self.root / "Dialogue.wav")
        sf.write(self.source, .1 * np.sin(np.arange(8 * 16000) * .1), 16000)
        self.text = "Hi. Wait! Hi. What?"
        self.words = [dict(word=w, start=2*i + .2, end=2*i + 1.7)
                      for i, w in enumerate(self.text.split())]
        self.index = sentence_index(self.source, self.text, self.words)
        self.keys = list(self.index["sentences"])
        self.labels = dict(zip(self.keys, ["Speaker 1", "Speaker 2", "Speaker 1", "Uncertain"]))
        self.plan = voice_cast.new_cast(self.index, self.labels)

    def test_move_multiple_lines_to_bound_speaker_then_keep_original(self):
        a, b, c, d = self.keys
        plan, chosen = voice_cast.set_speaker_target(self.plan, [b], "Speaker 1", True, "one.wav", "upload", 0, 0)
        self.assertEqual(chosen, [a, b, c])
        plan = voice_cast.add_speaker(plan, "  Another  speaker ")
        plan, chosen = voice_cast.move_lines(plan, chosen, [c, d], "Another speaker")
        self.assertEqual(chosen, [a, b])
        plan, chosen = voice_cast.set_speaker_target(plan, chosen, "Another speaker", True, None, "source", 1, 3)
        self.assertEqual(voice_cast.sentence_targets(plan, chosen), {
            (.2, 1.7): ("one.wav", None), (4.2, 5.7): (None, (1, 3)), (6.2, 7.7): (None, (1, 3)),
        })
        plan, chosen = voice_cast.move_lines(plan, [a, d], [c, d], "Speaker 1")
        self.assertEqual(chosen, [a, c, d])
        self.assertEqual(set(voice_cast.sentence_targets(plan, chosen).values()), {("one.wav", None)})
        plan, chosen = voice_cast.set_speaker_target(plan, chosen, "Speaker 1", False, None, "upload", 0, 0)
        self.assertEqual(chosen, [])
        self.assertNotIn("Speaker 1", plan["targets"])
        self.assertEqual(self.plan["labels"], self.labels)
        self.assertEqual(self.plan["targets"], {})

    def test_fully_manual_assignment_and_stale_edits(self):
        start = voice_cast.new_cast(self.index)
        plan = voice_cast.add_speaker(start, "Narrator")
        with self.assertRaisesRegex(ValueError, "changed"):
            voice_cast.check_cast(plan, start["version"])
        for invalid in ("   ", "narrator", "Uncertain", "Unassigned", "x" * 61):
            with self.subTest(name=invalid), self.assertRaises(ValueError):
                voice_cast.add_speaker(plan, invalid)
        with self.assertRaisesRegex(ValueError, "older"):
            voice_cast.move_lines(plan, [], ["old"], "Narrator")
        with self.assertRaisesRegex(ValueError, "target"):
            voice_cast.set_speaker_target(plan, [], "Narrator", True, None, "upload", 0, 0)
        plan, _ = voice_cast.set_speaker_target(plan, [], "Narrator", True, "voice.wav", "upload", 0, 0)
        plan, chosen = voice_cast.move_lines(plan, [], self.keys[::2], "Narrator")
        self.assertEqual(chosen, self.keys[::2])
        self.assertEqual(plan["labels"][self.keys[1]], "Unassigned")

    def load_demo(self):
        if not all(importlib.util.find_spec(name) for name in ("gradio", "openai", "whisper_timestamped")):
            self.skipTest("requires the demo dependencies")
        self.enterContext(patch.dict(os.environ, GRADIO_TEMP_DIR=str(self.root / "gradio"),
                                     PLAYDIFFUSION_ASR_CACHE_DIR=str(self.root / "asr")))
        return runpy.run_path(str(Path(__file__).parents[1] / "demo" / "gradio-demo.py"))

    def test_copy_actual_inpaint_timeline_without_recognition_or_cache(self):
        app = self.load_demo()
        key = app["repair_key"](self.source, self.text, self.words)
        copy = app["use_inpaint"]
        with patch.dict(copy.__globals__, lookup_asr=None, run_asr=None):
            copied = copy(self.source, "Local Whisper", "tiny", self.text, self.words, key, False, 0)
        self.assertEqual(copied[3]["text"], self.text)
        self.assertEqual(copied[3]["words"], self.words)
        self.assertEqual(copied[3]["speakers"], [])
        self.assertIn("was off", copied[3]["detection_note"])
        self.assertEqual(app["voice_editor"].read_lines(copied[3], copied[5])[1], [])
        self.assertEqual(copied[9].count("Play sentence "), 4)
        self.assertEqual(copied[9].count("Speaker for sentence "), 4)
        self.assertIsNone(copy(self.source, "Local Whisper", "tiny", self.text, self.words, "stale", False, 0)[3])

    def test_cache_shared_both_directions_and_speaker_failure_preserves_sentences(self):
        app = self.load_demo()
        source = (self.source, "Local Whisper", "tiny")
        with patch.dict(app["run_asr"].__globals__, transcribe_local=lambda *args: (self.text, self.words)):
            plan = app["load_voice_transcript"](*source, "", False, False, 0)[0]
            self.assertEqual(app["use_cached_asr"](*source), (self.text, self.text, self.words))
            self.assertEqual(app["run_asr"](*source), (self.text, self.text, self.words))
        with patch.dict(app["find_voice_sentences"].__globals__, run_asr=None), \
                patch("playdiffusion.voice_speakers.detect_speakers", side_effect=RuntimeError("offline")), \
                patch.object(app["gr"], "Warning") as warning:
            loaded = app["load_voice_transcript"](*source, "", True, True, 0)[0]
        warning.assert_called_once()
        self.assertEqual(list(loaded["sentences"].values()), list(plan["sentences"].values()))
        self.assertEqual(loaded["speakers"], [])
        self.assertIn("failed", loaded["detection_note"])
        self.assertFalse(app["cache_offer"](self.source, "Local Whisper", "large")["visible"])
        self.assertIsNotNone(voice_cast.add_speaker(loaded, "Guest"))

    def test_punctuation_split_in_cached_video_keeps_two_speakers_and_separate_edits(self):
        app = self.load_demo()
        text = "Already? I could. You know. Why? Hmm. Fair."
        spans = [(.2, 1.), (1.5, 1.7), (1.7, 2.14), (2.14, 2.3), (2.3, 2.5),
                 (3., 4.6), (5., 5.16), (6., 6.64)]
        words = [dict(word=w, start=start, end=end) for w, (start, end) in zip(text.split(), spans, strict=True)]
        source = (self.source, app["QWEN_BACKEND"], "tiny")
        self.assertTrue(app["store_asr"](*source, text, words))
        vectors = [[.9, .1], [1, 0], [0, 1], [0, 0], [.8, .2]]
        with patch("playdiffusion.speaker_embeddings.embed_sentences", return_value=vectors) as embed:
            loaded = app["load_voice_transcript"](*source, "", True, True, 0)
        plan = loaded[0]
        self.assertEqual(embed.call_args.args[1], [(.2, 1.), (1.5, 2.5), (3., 4.6), (5., 5.16), (6., 6.64)])
        self.assertEqual(plan["speakers"], ["Speaker 1", "Speaker 2"])
        self.assertIn("2 speakers", plan["detection_note"])
        self.assertIn("1 of 6", plan["detection_note"])
        self.assertEqual(list(plan["labels"].values()),
                         ["Speaker 1", "Speaker 1", "Speaker 1", "Speaker 2", "Uncertain", "Speaker 1"])
        self.assertEqual([x[1] for x in plan["sentences"].values()][1:3], [(1.5, 2.14), (2.14, 2.5)])
        self.assertEqual(app["use_cached_asr"](*source), (text, text, words))
        ids = list(plan["sentences"])
        edited, _ = voice_cast.move_lines(plan, [], [ids[2]], "Speaker 2")
        self.assertEqual(edited["labels"][ids[1]], "Speaker 1")
        self.assertEqual(edited["labels"][ids[2]], "Speaker 2")

    def test_assignment_table_escapes_text_and_target_changes_expire_previews(self):
        app = self.load_demo()
        editor = app["voice_editor"]
        plan = voice_cast.add_speaker(self.plan, "<Guest>")
        plan, chosen = voice_cast.move_lines(plan, [], self.keys[:1], "<Guest>")
        plan, chosen = voice_cast.set_speaker_target(plan, chosen, "<Guest>", True, "a&b.wav", "upload", 0, 0)
        summary = editor.summary(plan, chosen)
        self.assertIn("&lt;Guest&gt;", summary)
        self.assertIn("a&amp;b.wav", summary)
        args = (self.source, None, "upload", 0, 0, "sentences", 0, 0, chosen,
                "playdiffusion", 30, .7, chosen[0], plan, True, 1, {"latest": 0})
        with self.assertRaisesRegex(app["gr"].Error, "assignments changed"):
            app["render_voice"](*args, self.plan["version"])

    def test_picking_lines_before_adding_a_speaker_keeps_them_for_assignment(self):
        editor = self.load_demo()["voice_editor"]
        picked = self.keys[1:3]
        result = editor.edit_cast("add", self.plan, self.plan["version"], [], "Speaker 1", picked,
                                  "Visitor", None, "upload", 0, 0, 0)
        plan, version, _, speaker, pending = result[:5]
        self.assertEqual(pending["value"], picked)
        self.assertEqual(speaker["value"], "Visitor")
        result = editor.edit_cast("assign", plan, version, [], "Visitor", pending["value"],
                                  "", None, "upload", 0, 0, 0)
        self.assertEqual(result[4]["value"], [])
        self.assertEqual(list(result[0]["labels"].values()), ["Speaker 1", "Visitor", "Visitor", "Uncertain"])

    def test_per_line_changes_persist_when_uploading_renaming_and_keeping_a_speaker(self):
        editor = self.load_demo()["voice_editor"]
        rows = [["Speaker 2", False], ["Speaker 2", False], ["Uncertain", False], ["Speaker 1", True]]
        state = json.dumps([self.plan["version"], rows])
        result = editor.edit_cast("upload", self.plan, self.plan["version"], state, "Speaker 2",
                                  [], None, "two.wav", "upload", 0, 0, 0)
        plan, stamp, state = result[:3]
        self.assertEqual(editor.read_lines(plan, state)[1], [self.keys[i] for i in [0, 1, 3]])
        self.assertEqual(plan["labels"][self.keys[2]], "Uncertain")
        for invalid in ("[]", "[", json.dumps([stamp, []]), json.dumps([stamp, [["Missing", False]] * 4]),
                        json.dumps([stamp, [["Speaker 2", 1]] * 4])):
            with self.assertRaises(ValueError):
                editor.read_lines(plan, invalid)
        result = editor.edit_cast("rename", plan, stamp, state, "Speaker 2", [], "<Guest>", None, "upload", 0, 0, 0)
        self.assertEqual(result[5][0], plan["roster_id"])
        self.assertNotIn("<Guest>", result[6])
        self.assertIn("&lt;Guest&gt;", result[6])
        self.assertEqual(result[0]["targets"]["<Guest>"], ("two.wav", None))
        with self.assertRaisesRegex(ValueError, "changed"):
            editor.read_lines(result[0], state)
        plan, stamp, state = result[:3]
        result = editor.edit_cast("keep", plan, stamp, state, "<Guest>", [], None, None, "upload", 0, 0, 0)
        self.assertEqual(editor.read_lines(result[0], result[2])[1], self.keys[3:])
        self.assertEqual(result[0]["targets"]["<Guest>"], ("two.wav", None))

    def test_target_uses_whole_sentence_or_inclusive_end_and_rejects_reversed_order(self):
        app = self.load_demo()
        interval = app["voice_editor"].sentence_reference
        a, b, c, d = self.keys
        self.assertEqual(interval(self.plan, b), (2.2, 3.7))
        self.assertEqual(interval(self.plan, b, d), (2.2, 7.7))
        for first, last in ((d, a), ("stale", c), (b, "stale"), (None, None)):
            with self.assertRaises(ValueError):
                interval(self.plan, first, last)
        sample = app["listen_reference"](self.source, 0, 0, "sentences", self.plan, b, d)
        np.testing.assert_array_equal(sf.read(sample)[0], sf.read(self.source)[0][35200:123200])

    def test_speaker_preview_uses_current_assigned_reference_and_ignores_stale_cards(self):
        app = self.load_demo()
        preview = app["voice_editor"]._speaker_preview
        prepare = Mock(return_value="prepared.wav")
        plan = dict(self.plan, roster_id="current")
        key = ("current", 0)
        with self.assertRaisesRegex(app["gr"].Error, "default target"):
            preview(plan, key, "playdiffusion", True, prepare)
        self.assertEqual(preview(plan, ("previous", 0), "playdiffusion", True, prepare), app["gr"].skip())
        prepare.assert_not_called()
        plan, _ = voice_cast.set_speaker_target(plan, [], "Speaker 1", True, "one.wav", "upload", 0, 0)
        plan = voice_cast.rename_speaker(plan, "Speaker 1", "Alice")
        result = preview(plan, key, "seed-vc", True, prepare)
        self.assertTrue(result["visible"])
        self.assertEqual(result["value"], "prepared.wav")
        prepare.assert_called_once_with("one.wav", None, "seed-vc", True)
        self.assertEqual(plan["targets"]["Alice"], ("one.wav", None))
        plan, _ = voice_cast.set_speaker_target(plan, [], "Alice", True, None, "source", 1, 5)
        preview(plan, key, "chatterbox", False, prepare)
        prepare.assert_called_with(self.source, (1, 5), "chatterbox", False)
        self.assertEqual(plan["targets"]["Alice"], (None, (1, 5)))
