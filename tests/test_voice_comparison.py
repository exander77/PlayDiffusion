import importlib.util
import unittest
from types import SimpleNamespace


@unittest.skipUnless(importlib.util.find_spec("gradio"), "requires the demo dependencies")
class VoiceComparisonTests(unittest.TestCase):
    def setUp(self):
        from playdiffusion import voice_editor

        self.editor = voice_editor
        self.report = dict(selected=2, original_vs_target=.587, short_clip=True, candidates=[
            dict(description="First", target_similarity=.664, level_outlier_windows=0),
            dict(description="Extra <context>", target_similarity=.670, level_outlier_windows=0),
        ])
        self.line = SimpleNamespace(text="Reply", speaker="Jo", preview=True)
        self.score = dict(original_vs_target=.587, final_vs_target=.670, short_clip=True, analyzed_seconds=1)

    def test_playback_and_table_compare_the_same_default_and_winner(self):
        summary = self.editor.playback_comparison(self.report)
        self.assertIn("Original 0.587", summary)
        self.assertIn("Default 0.664 → Best fit 0.670 (+0.006)", summary)
        self.assertIn("Take 2/2", summary)
        self.assertIn("Short clip", summary)
        table = self.editor.similarity_table({(0, 1): self.line}, {(0, 1): self.score}, {(0, 1): self.report})
        self.assertIn("<th>vs. default</th><th>vs. original</th>", table)
        self.assertIn("<td>+0.006</td><td>+0.083</td>", table)
        self.assertIn("Extra &lt;context&gt;", table)

    def test_first_winner_and_unscored_default(self):
        summary = self.editor.playback_comparison(dict(self.report, selected=1))
        self.assertIn("Default 0.664 → Best fit 0.664 (+0.000)", summary)
        self.report["candidates"][0]["target_similarity"] = None
        summary = self.editor.playback_comparison(self.report)
        self.assertIn("Default unscored → Best fit 0.670", summary)
        self.assertNotIn("(+", summary)
        table = self.editor.similarity_table({(0, 1): self.line, (2, 3): self.line},
                                             {(0, 1): self.score, (2, 3): "Insufficient speech"},
                                             {(0, 1): self.report})
        self.assertIn("<td>—</td><td>+0.083</td>", table)
        self.assertIn('<td colspan="5">Insufficient speech</td>', table)

    def test_single_take_omits_default_comparison(self):
        self.assertEqual(self.editor.playback_comparison(None), "")
        table = self.editor.similarity_table({(0, 1): self.line}, {(0, 1): self.score}, {})
        self.assertNotIn("vs. default", table)
        self.assertIn("<th>Converted</th><th>vs. original</th>", table)
