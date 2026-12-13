import importlib.util
import re
import unittest
from pathlib import Path
from unittest.mock import patch


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("gradio", "openai", "whisper_timestamped")),
                     "requires the demo dependencies")
class ManualSelectionTests(unittest.TestCase):
    source = "one red two blue one green three gold four"
    audio = "clip.wav"

    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "demo" / "gradio-demo.py"
        spec = importlib.util.spec_from_file_location("selection_demo", path)
        cls.app = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.app)

    def setUp(self):
        self.times = [dict(word=w, start=i + 0.1, end=i + 0.8) for i, w in enumerate(self.source.split())]
        self.args = (self.audio, self.source, self.times)
        self.key = self.app.repair_key(*self.args)
        self.ids = [value for label, value in self.app.repair_word_choices(*self.args)]

    def add(self, first, last=None, previous=None):
        update = self.app.add_repair_selection(*self.args, self.ids[first],
                                               self.ids[last] if last is not None else None, previous)
        self.assertIsNone(update[0])
        self.assertIsNone(update[1]["value"])
        self.assertTrue(update[2]["visible"])
        return update[2]["value"]

    def render(self, desired, **kwargs):
        return self.app.run_inpainter(self.source, desired, self.times, self.audio,
                                       30, 1, 1, .5, .7, 25, False, None, **kwargs)

    def test_table_includes_every_selection_and_replacement_in_source_order(self):
        added = self.add(7, 8)
        added = self.add(0, previous=added)
        self.assertEqual(self.add(0, previous=added), added)
        target = "one bright pink two blue [one] green three gold four"
        table = self.app.compare_words(self.source, target, self.key, self.ids[2], self.ids[3], added)
        self.assertIn("<th>Original words</th><th>Replacement words</th>", table)
        rows = re.findall(r"<tr><td>(.*?)</td><td>(.*?)</td></tr>", table)
        self.assertEqual(len(rows), 5)
        for (original, replacement), phrase, number in zip(rows, ["one", "red", "two blue", "one", "gold four"],
                                                          ["word 1", "word 2", "words 3–4", "word 5", "words 8–9"]):
            self.assertIn(phrase, original)
            self.assertIn(number, original)
            if phrase == "red":
                self.assertIn("bright pink", replacement)
            else:
                self.assertIn(phrase, replacement)
                self.assertIn("Regenerate", replacement)
        # Unchecking one entry leaves the others and inline marks active.
        self.assertEqual(self.app.compare_words(self.source, target, self.key,
                                                 added_selections=added[:1]).count("Regenerate"), 2)

    def test_both_model_requests_use_clean_text_and_original_indices(self):
        target = "one bright pink two blue [one] green three gold four"
        added = self.add(7, 8)
        class RenderCaptured(Exception):
            pass

        with patch.object(self.app, "get_inpainter") as native, \
                patch("playdiffusion.local_inpaint.inpaint_f5_with_spans") as f5:
            for backend, render in (("playdiffusion", native.return_value.inpaint_with_spans), ("f5-tts", f5)):
                render.side_effect = RenderCaptured
                with self.subTest(backend=backend), self.assertRaises(RenderCaptured):
                    self.render(target, first_word=self.ids[2], last_word=self.ids[3],
                                added_selections=added, inpaint_backend=backend)
                request = render.call_args.args[0]
                self.assertEqual(request.output_text, target.replace("[one]", "one"))
                self.assertEqual(request.regenerate_word_ranges, [(2, 4), (4, 5), (7, 9)])

    def test_overlapping_marks_render_once_and_clear_keeps_text_edits(self):
        target = "one red [two blue one] green three silver four"
        table = self.app.compare_words(self.source, target, self.key, self.ids[3], self.ids[5], self.add(4))
        self.assertEqual(table.count("Regenerate"), 1)
        self.assertIn("two blue one green", table)
        first, last, added, clean = self.app.clear_repair_selections(target)
        self.assertIsNone(first)
        self.assertIsNone(last["value"])
        self.assertEqual(added["choices"], [])
        self.assertEqual(added["value"], [])
        self.assertEqual(clean, self.source.replace("gold", "silver"))
        self.assertEqual(self.app.compare_words(self.source, clean).count("<tr><td>"), 1)

    def test_alignment_and_stale_selection_validation(self):
        added = self.add(2)
        for replacement in [("new.wav", self.source, self.times), (self.audio, self.source, []),
                            (self.audio, self.source, [{**self.times[0], "start": .01}, *self.times[1:]])]:
            update = self.app.update_repair_choices(*replacement, self.key)
            self.assertEqual(update[-1]["value"], [])
            self.assertFalse(update[-1]["visible"])
            with self.assertRaises(ValueError):
                self.app.prepare_edits(self.source, self.source, update[-2], None, None, added)
        self.assertEqual(self.app.update_repair_choices(*self.args, self.key)[-1], self.app.gr.skip())
        with self.assertRaises(self.app.gr.Error):
            self.add(4, 3)

    def test_preview_handles_stale_browser_values_during_transcript_refresh(self):
        # A queued preview can arrive with an earlier dropdown value after a
        # different ASR result is loaded. Render requests still require valid IDs.
        with self.app.gr.Blocks(analytics_enabled=False) as blocks:
            self.app.build_modes(blocks)
        events = {event.fn: event for event in blocks.fns.values()}
        self.assertFalse(events[self.app.compare_words].preprocess)
        self.assertTrue(events[self.app.run_inpainter].preprocess)
        preview = self.app.compare_words(self.source, self.source, "new", self.ids[0])
        self.assertIn("previous transcription", preview)
        self.assertEqual(self.app.compare_words(self.source, self.source, "new"), "")
        self.assertEqual(self.app.compare_words("", "", None, self.ids[0]), "")

    def test_bad_markup_is_visible_and_blocks_inference(self):
        with patch.object(self.app, "get_inpainter") as native:
            self.assertIn('role="alert"', self.app.compare_words(self.source, "[one"))
            with self.assertRaisesRegex(self.app.gr.Error, "Unclosed"):
                self.render("[one")
            native.assert_not_called()
        table = self.app.compare_words("one <em>", "[one] <script>")
        self.assertNotIn("<script>", table)
        self.assertIn("&lt;script&gt;", table)
        self.assertIn("&lt;em&gt;", table)

    def test_literal_asr_markers_round_trip_on_fresh_and_cached_transcripts(self):
        original = "[Music] one"
        with patch.object(self.app, "lookup_asr", return_value=(original, self.times[:2])), \
                patch.object(self.app, "transcribe_local", return_value=(original, self.times[:2])), \
                patch.object(self.app, "is_cacheable_transcript", return_value=True), \
                patch.object(self.app, "store_asr"):
            for source, target, _ in [self.app.run_asr(self.audio),
                                      self.app.use_cached_asr(self.audio, "Local Whisper", "tiny")]:
                self.assertEqual(source, original)
                self.assertEqual(target, r"\[Music\] one")
                self.assertEqual(self.app.compare_words(source, target), "")
