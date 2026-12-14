import importlib.util
import json
import unittest

from playdiffusion import sample_table


class SampleTableTests(unittest.TestCase):
    def setUp(self):
        self.plan = dict(
            source="/private/movie.wav", roster_id="example", version="v1",
            speakers=['A & "B"', "C"], labels={"a": 'A & "B"', "b": "C", "c": 'A & "B"', "d": "Uncertain"},
            sentences={
                "a": ("0:01–0:02 · <Hello>", (1., 2.)),
                "b": ("0:03–0:05 · No?", (3., 5.)),
                "c": ("0:06–0:07 · Yes!", (6., 7.25)),
                "d": ("0:08–0:09 · Hmm.", (8., 9.)),
            },
        )

    def test_selected_lines_exclude_other_voices_and_uncertainty(self):
        value, table = sample_table.render(self.plan, ["a", "c", "d"])
        self.assertEqual(json.loads(value), ["v1", [['A & "B"', True], ["C", False],
                                                     ['A & "B"', True], ["Uncertain", False]]])
        self.assertIn("2 lines selected · 2.25 s · 1 speaker", table)
        self.assertEqual(table.count("Play reference sentence"), 4)
        self.assertEqual(table.count(" checked"), 2)
        self.assertEqual(table.count(" disabled"), 1)
        self.assertIn('data-start="6.0" data-end="7.25"', table)
        self.assertIn("&lt;Hello&gt;", table)
        self.assertIn("A &amp; &quot;B&quot;", table)
        self.assertNotIn(self.plan["source"], table + value)

    def test_empty_manual_and_mixed_speaker_states(self):
        self.assertEqual(sample_table.render(None), ("", ""))
        _, table = sample_table.render(self.plan, ["a", "b"])
        self.assertIn("2 lines selected · 3.00 s · 2 speakers", table)
        self.assertNotIn("one speaker only", table)
        value, table = sample_table.render({**self.plan, "speakers": []}, ["a"])
        self.assertEqual(json.loads(value)[1], [["Uncertain", False]] * 4)
        self.assertIn("0 lines selected · 0.00 s · 0 speakers", table)

    @unittest.skipUnless(importlib.util.find_spec("gradio"), "requires demo dependencies")
    def test_round_trip_with_cast_validator(self):
        from playdiffusion.voice_editor import read_lines

        value, _ = sample_table.render(self.plan, ["a", "b", "c"])
        plan, chosen = read_lines(self.plan, value)
        self.assertEqual(plan["labels"], self.plan["labels"])
        self.assertEqual(chosen, ["a", "b", "c"])
        with self.assertRaisesRegex(ValueError, "changed"):
            read_lines({**self.plan, "version": "v2"}, value)
