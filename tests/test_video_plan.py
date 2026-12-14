import unittest
from copy import deepcopy

from playdiffusion.video_plan import merge_next, plan_turns, split_line


def line(key, start, end, speaker="A", selected=True, text="Here."):
    terms = text.split()
    step = (end - start) / len(terms)
    words = [dict(word=word, start=start + step * i,
                  end=end if i == len(terms) - 1 else start + step * (i + 1))
             for i, word in enumerate(terms)]
    return dict(id=key, start=start, end=end, speaker=speaker, words=words,
                original=text, text=text, selected=selected)


def plan(rows, backend="cineforge", duration=30):
    return plan_turns(rows, {"A": {"backend": backend}, "B": {"backend": "dramabox"}}, duration)


class VideoPlanTests(unittest.TestCase):
    def test_padding_a_backup_cannot_pull_an_edited_reply_into_voice_conversion(self):
        rows = [line("a", .2, .6), line("b", 1.4, 2.8)]
        rows[1]["text"] = "Very true."
        first, second = plan_turns(rows, {"A": {"backend": "cineforge"}}, 5, backup="cosyvoice")
        self.assertEqual((first["backend"], first["ids"]), ("cosyvoice", ["a"]))
        self.assertEqual((second["backend"], second["text"]), ("cineforge", "Very true."))
        self.assertFalse(second["error"])

    def test_backup_respects_script_edits_and_selected_boundaries(self):
        rows = [line("a", 9.76, 9.92, "B", False), line("b", 10.4, 11.04, text="Fair point.")]
        speakers = {"A": {"backend": "cineforge"}}
        before = deepcopy(rows)
        default, = plan_turns(rows, speakers, 15, backup="off")
        self.assertIn("2.12", default["error"])
        short, = plan_turns(rows, speakers, 15, backup="cosyvoice")
        self.assertFalse(short["error"])
        self.assertEqual((short["start"], short["end"]), (10.4, 11.04))
        self.assertEqual((short["backend"], short["fallback_from"]), ("cosyvoice", "cineforge"))
        self.assertEqual(rows, before)
        rows[1]["text"] = "Very true."
        refused, = plan_turns(rows, speakers, 15, backup="cosyvoice")
        self.assertIn("scripted backup", refused["error"])
        scripted, = plan_turns(rows, speakers, 15, backup="dramabox")
        self.assertEqual((scripted["text"], scripted["backend"]), ("Very true.", "dramabox"))
        self.assertFalse(scripted["error"])
        self.assertGreaterEqual(scripted["start"], rows[0]["end"])
        self.assertAlmostEqual(scripted["end"] - scripted["start"], 1.)

    def test_short_backup_never_changes_a_valid_group_or_an_invalid_script(self):
        rows = [line("a", 1, 2), line("b", 2.2, 3.4), line("c", 6, 6.1), line("d", 9, 9.7)]
        rows[-1]["text"] = "  "
        jobs = plan_turns(rows, {"A": {"backend": "cineforge"}}, 10, backup="cosyvoice")
        self.assertEqual(jobs[0]["ids"], ["a", "b"])
        self.assertEqual(jobs[0]["backend"], "cineforge")
        self.assertIn("backup also needs", jobs[1]["error"])
        self.assertIn("Enter dialogue", jobs[2]["error"])

    def test_group_sample_dialogue_and_preserve_untouched_lines(self):
        rows = [line("a", 2.08, 2.88, text="Out of bed again?"),
                line("b", 3.44, 4.48, text="I could report you, you know."),
                line("c", 6.48, 8.08, "B"), line("d", 9.76, 9.92, "Uncertain", False),
                line("e", 10.4, 11.04)]
        rows[1]["text"] = "I'm telling!"
        before = deepcopy(rows)
        first, second, short = plan(rows)
        self.assertEqual(first, dict(ids=["a", "b"], start=2.08, end=4.48, backend="cineforge", speaker="A",
                                     text="Out of bed again? I'm telling!", error=""))
        self.assertEqual((second["backend"], second["start"], second["end"]), ("dramabox", 6.48, 8.08))
        self.assertIn("2.12", short["error"])
        self.assertEqual(rows, before)

    def test_pad_short_lines_without_touching_other_voices_or_changing_with_selection(self):
        rows = [line("a", 0, .8), line("b", 1.2, 1.9, "B"), line("c", 2.4, 3.2)]
        first, second, third = plan(rows, "wangp", 3.2)
        for job in (first, second, third):
            self.assertFalse(job["error"])
            self.assertAlmostEqual(job["end"] - job["start"], 1.)
        self.assertLessEqual(first["end"], second["start"])
        self.assertLessEqual(second["end"], third["start"])
        self.assertEqual((first["start"], third["end"]), (0, 3.2))
        rows[1]["selected"] = False
        self.assertEqual(plan(rows, "wangp", 3.2), [first, third])

    def test_merge_trailing_short_reply_but_never_cross_a_skipped_sentence(self):
        rows = [line("a", 0, 3), line("b", 3.1, 3.4), line("c", 3.5, 3.8, selected=False),
                line("d", 3.9, 4.3), line("e", 8, 11)]
        first, short, last = plan(rows)
        self.assertEqual(first["ids"], ["a", "b"])
        self.assertEqual(short["ids"], ["d"])
        self.assertTrue(short["error"])
        self.assertEqual(last["ids"], ["e"])

    def test_never_group_over_ten_seconds_or_stretch_tiny_speech_across_silence(self):
        rows = [line("a", 1, 1.1), line("b", 1.65, 1.75), line("c", 2.25, 2.35),
                line("d", 2.5, 12.5)]
        jobs = plan(rows, "cinedub")
        self.assertTrue(jobs[0]["error"])
        self.assertEqual(jobs[-1]["ids"], ["d"])
        self.assertEqual(jobs[-1]["error"], "")

    def test_cosyvoice_and_other_model_errors_stay_local(self):
        rows = [line("a", 0, .5), line("b", 1, 3), line("c", 4, 6, "Uncertain"),
                line("d", 7, 9, "missing"), line("e", 10, 13, "B")]
        rows[1]["text"] = "Say something new."
        rows[4]["text"] = "  "
        valid, edited, unsure, missing, empty = plan(rows, "cosyvoice")
        self.assertFalse(valid["error"])
        self.assertIn("CosyVoice", edited["error"])
        self.assertIn("speaker", unsure["error"])
        self.assertIn("speaker", missing["error"])
        self.assertIn("dialogue", empty["error"])
        self.assertTrue(plan(rows, "unknown")[0]["error"])

    def test_split_long_at_clause_and_keep_every_word_once(self):
        words = [str(i) for i in range(14)]
        words[5] += ","
        row = line("a", 2, 16, text=" ".join(words))
        for backend in ("cineforge", "cosyvoice"):
            first, second = plan([row], backend)
            self.assertEqual((first["ids"], second["ids"]), (["a"], ["a"]))
            self.assertEqual((first["start"], first["end"], second["start"], second["end"]), (2, 8, 8, 16))
            self.assertEqual(first["text"] + " " + second["text"], row["original"])
            self.assertFalse(first["error"] or second["error"])

    def test_long_edited_or_indivisible_rows_explain_next_action(self):
        row = line("a", 0, 11)
        self.assertIn("Split", plan([row])[0]["error"])
        row["text"] = "New dialogue."
        self.assertIn("Restore", plan([row])[0]["error"])
        self.assertEqual(plan([row])[0]["text"], "New dialogue.")

    def test_split_and_merge_keep_word_edges_and_edits(self):
        row = line("a", 0, 2, text="One, two. Three?")
        row["words"][1]["end"] = 1.1
        first, second = split_line([row], "a", 2)
        self.assertEqual((first["text"], second["text"]), ("One, two.", "Three?"))
        self.assertEqual(first["end"], 1.1)
        self.assertEqual(second["start"], row["words"][2]["start"])
        self.assertEqual(len({"a", first["id"], second["id"]}), 3)
        first["text"], second["text"], second["selected"] = "Hi.", "Hello?", False
        merged, = merge_next([first, second], first["id"])
        self.assertFalse(merged["selected"])
        self.assertNotIn(merged["id"], ("a", first["id"], second["id"]))
        self.assertEqual(merged["words"], row["words"])
        self.assertEqual(merged["original"], row["original"])
        self.assertEqual(merged["text"], "Hi. Hello?")
        self.assertEqual(row["text"], "One, two. Three?")

    def test_unsafe_manual_changes_are_rejected(self):
        rows = [line("a", 0, 2, text="One two"), line("b", 3, 5, "B")]
        for after in (0, 2, True, 1.1):
            with self.assertRaises(ValueError):
                split_line(rows, "a", after)
        for key in ("stale", "a", "b"):
            with self.assertRaises(ValueError):
                merge_next(rows, key)
        rows[0]["text"] = "New text."
        with self.assertRaisesRegex(ValueError, "Restore"):
            split_line(rows, "a", 1)

    def test_bad_timeline_rejected_and_subsample_end_rounding_clamped(self):
        for row in (line("a", 3, 4), line("b", 1, 4), line("b", 2, 31), line("b", 2, float("nan"))):
            with self.assertRaises(ValueError):
                plan([line("a", 0, 2, selected=False), row])
        row = line("a", 0, 3.00001)
        job, = plan([row], duration=3)
        self.assertEqual(job["end"], 3)
        self.assertEqual(row["end"], 3.00001)
