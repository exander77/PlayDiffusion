import importlib.util
import json
import os
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from playdiffusion.voice_similarity import measure_lines, rendered_lines


class VoiceSimilarityTests(unittest.TestCase):
    rate = 16000

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = str(self.root / "source.wav")
        self.target = str(self.root / "target.wav")
        self.output = str(self.root / "converted.wav")
        self.audio = np.random.default_rng(42).uniform(-.2, .2, (self.rate * 14, 2)).astype("float32")
        for path, data in [(self.source, self.audio), (self.target, self.audio[:3*self.rate]),
                           (self.output, -self.audio)]:
            sf.write(path, data, self.rate, subtype="FLOAT")
        self.spans = [(0.5, 1.5), (4.25, 5.25), (7.5, 8.5)]
        self.plan = dict(source=self.source, sentences={
            "a": ("A · First.", self.spans[0]), "b": ("B · <Again?>", self.spans[1]),
            "c": ("C · Last.", self.spans[2]),
        }, labels={"a": "Pat", "b": "Jo & Kim", "c": "Pat"})

    def test_scoring_uses_prepared_references_once_and_ignores_neighbors(self):
        a, b, c = self.spans
        overrides = {b: (None, (10., 12.))}
        lines = rendered_lines([c, b, a], self.output, False, "sentences", self.plan,
                               overrides, (self.target, None))
        default, other = Mock(return_value={"final_vs_target": .7}), Mock(return_value={"final_vs_target": .5})
        prepared = []

        def build(path, *, local_files_only):
            self.assertFalse(local_files_only)
            prepared.append(sf.read(path, dtype="float32")[0])
            return default if len(prepared) == 1 else other

        with patch("playdiffusion.speaker_embeddings.reference_comparison", side_effect=build):
            results = measure_lines(self.source, lines, limit=1, skip_silence=False)
        self.assertEqual(list(results), [a, b, c])
        self.assertEqual([x["final_vs_target"] for x in results.values()], [.7, .5, .7])
        self.assertEqual(len(prepared), 2)
        np.testing.assert_array_equal(prepared[0], self.audio[:self.rate])
        np.testing.assert_array_equal(prepared[1], self.audio[10*self.rate:11*self.rate])
        for (start, end), call in zip(self.spans, [default.call_args_list[0], other.call_args, default.call_args]):
            original, raw, final, rate = call.args
            self.assertIsNone(raw)
            self.assertEqual(rate, self.rate)
            np.testing.assert_array_equal(original, self.audio[round(start*rate):round(end*rate)])
            np.testing.assert_array_equal(final, -original)

    def test_preview_offsets_at_recording_edges_and_bounded_entire_recording(self):
        compare = Mock(return_value={"final_vs_target": .52})
        with patch("playdiffusion.speaker_embeddings.reference_comparison", return_value=compare):
            for start, end in [(0.5, 1.5), (12.5, 14)]:
                preview = self.root / "preview.wav"
                first = max(0, round((start - 3) * self.rate))
                last = round((end + 3) * self.rate)
                sf.write(preview, -self.audio[first:last], self.rate, subtype="FLOAT")
                lines = rendered_lines([(start, end)], preview, True, "range", None, {}, (self.target, None))
                measure_lines(self.source, lines, limit=None, skip_silence=True)
                np.testing.assert_array_equal(compare.call_args.args[2],
                                              -self.audio[round(start*self.rate):round(end*self.rate)])
            lines = rendered_lines([(0, 14)], self.output, False, "entire", None, {}, (self.target, None))
            measure_lines(self.source, lines, limit=None, skip_silence=True)
            self.assertEqual(len(compare.call_args.args[2]), 10 * self.rate)

    def test_unmeasurable_rows_remain_visible(self):
        short, missing, quiet, lost = (0, .4), (1, 2), (3, 4), (5, 6)
        lines = rendered_lines([short, missing, quiet], self.output, False, "range", None,
                               {missing: ("missing-reference.wav", None)}, (self.target, None))
        lines.update(rendered_lines([lost], "expired.wav", False, "range", None, {}, (self.target, None)))
        with patch("playdiffusion.speaker_embeddings.reference_comparison", return_value=Mock(return_value={})):
            scores = measure_lines(self.source, lines, limit=None, skip_silence=False)
        self.assertEqual(scores, {short: "Under 0.6 s", missing: "Reference unavailable",
                                  quiet: "Insufficient speech", lost: "Output unavailable"})

    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("gradio", "openai", "whisper_timestamped")),
                         "requires the demo dependencies")
    def test_default_and_best_files_preserve_both_actual_preview_takes(self):
        self.enterContext(patch.dict(os.environ, GRADIO_TEMP_DIR=str(self.root / "gradio"),
                                     GRADIO_ANALYTICS_ENABLED="False"))
        ui = runpy.run_path(str(Path(__file__).parents[1] / "demo" / "gradio-demo.py"))
        stage, publish = ui["stage_voice_job"], ui["publish_voice_controls"]
        order = {"latest": 1}
        args = [self.source, self.target, "upload", 0, None, "sentences", 0, None, ["a", "c"],
                "miocodec", 30, .7, "c", self.plan]
        rendered = []

        def factory(backend, path, **settings):
            def convert(samples, rate):
                rendered.append(settings)
                return -samples if settings.get("reference_context") else samples

            return convert

        def score(before, raw, final, rate):
            return dict(original_vs_target=.31, final_vs_target=.76 if np.sum(before * final) < 0 else .44,
                        analyzed_seconds=1, short_clip=True)

        with patch("playdiffusion.voice_service.ServiceVoiceConverter", side_effect=factory), \
                patch("playdiffusion.speaker_embeddings.reference_comparison", return_value=score):
            staged, message = stage(*args, True, 1, order, take_count=2)
            self.assertIn("uses take 2", message)
            preview = publish(staged, order)
            self.assertEqual(len(rendered), 2)
            first, best = [sf.read(control["value"])[0] for control in preview[-2:]]
            self.assertEqual(preview[1]["value"], preview[-1]["value"])
            self.assertEqual(preview[1]["label"], "Best fit excerpt")
            self.assertEqual(preview[7]["value"], preview[-2]["value"])
            self.assertIn("Default 0.440 → Best fit 0.760 (+0.320)", preview[8]["value"])
            self.assertFalse(np.array_equal(first, best))
            self.assertIn("preview", preview[-1]["label"])
            audition = ui["audition_voice_controls"]
            self.assertTrue(all(not item["visible"] for item in audition("a", 1, order)))
            self.assertEqual(audition("c", 1, order)[2:], preview[7:])
            staged, _ = stage(*args, False, 1, order, take_count=2)
            full = publish(staged, order)
            self.assertEqual(len(rendered), 4)  # two for each line, including the preview
            self.assertEqual(full[2]["value"], full[-1]["value"])
            self.assertEqual(full[2]["label"], "Best fit recording")
            self.assertEqual(full[6]["value"], full[-2]["value"])
            self.assertEqual(len(full[3]["value"]), 4)
            self.assertEqual(full[7]["value"], full[3]["value"][2])
            self.assertEqual(full[8], preview[8])
            for i, key in enumerate(("a", "c")):
                played = audition(key, 1, order)
                self.assertEqual(played[2]["value"], full[3]["value"][2*i])
                self.assertEqual(played[1]["value"], full[3]["value"][2*i + 1])
                self.assertEqual(played[-2:], (ui["gr"].skip(), ui["gr"].skip()))
            table = ui["measure_voice_similarity"](1, order)
            self.assertIn("Take 2/2", table)
            self.assertIn("<th>Default</th><th>Best fit</th>", table)
            self.assertIn("<td>0.440</td><td><strong>0.760</strong></td>", table)
            for i, (name, clip) in enumerate((("default", first), ("best-fit", best))):
                path = full[-2 + i]["value"]
                self.assertTrue(path.endswith(f"-{name}.wav"))
                self.assertEqual(sf.info(path).subtype, "FLOAT")
                mix, rate = sf.read(path)
                self.assertEqual(mix.shape, self.audio.shape)
                np.testing.assert_array_equal(mix[round(4.5*rate):round(11.5*rate)], clip)
                np.testing.assert_array_equal(sf.read(full[3]["value"][2+i])[0], clip)
                np.testing.assert_array_equal(mix[2*rate:7*rate], self.audio[2*rate:7*rate])
            self.assertEqual(len(rendered), 4)
            self.assertTrue(all(not item["visible"] for item in ui["clear_voice_result"](2, order)[6:]))
            self.assertEqual(audition("a", 1, order), ui["gr"].skip())

            # Switching the initial setting puts the winning variant first.
            staged, message = stage(*args, True, 2, order, take_count=2, mio_context=True)
            self.assertIn("same audio", message)
            one, two = (Path(update["value"]) for update in publish(staged, order)[-2:])
            self.assertNotEqual(one.name, two.name)
            np.testing.assert_array_equal(sf.read(one)[0], sf.read(two)[0])

    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("gradio", "openai", "whisper_timestamped")),
                         "requires the demo dependencies")
    def test_comparison_for_ranges_and_entire_recordings(self):
        self.enterContext(patch.dict(os.environ, GRADIO_TEMP_DIR=str(self.root / "gradio"),
                                     GRADIO_ANALYTICS_ENABLED="False"))
        ui = runpy.run_path(str(Path(__file__).parents[1] / "demo" / "gradio-demo.py"))
        with patch("playdiffusion.voice_service.ServiceVoiceConverter") as service, \
                patch("playdiffusion.speaker_embeddings.reference_comparison") as factory:
            service.return_value.side_effect = lambda samples, rate: -samples
            factory.return_value.return_value = {"final_vs_target": .48, "original_vs_target": .22}
            for mode in ("range", "entire"):
                with self.subTest(mode=mode):
                    order = {"latest": 1}
                    staged, _ = ui["stage_voice_job"](
                        self.source, self.target, "upload", 0, None, mode, 3, 5, [],
                        "miocodec", 30, .7, None, None, False, 1, order, take_count=2)
                    result = ui["publish_voice_controls"](staged, order)
                    self.assertEqual(result[6]["value"], result[-2]["value"])
                    self.assertEqual(result[2]["value"], result[-1]["value"])
                    self.assertIn("Default 0.480 → Best fit 0.480 (+0.000)", result[8]["value"])
                    for player in (result[0], result[1], result[7]):
                        self.assertEqual(player["visible"], mode == "range")
                    if mode == "range":
                        self.assertEqual(result[7]["value"], result[3]["value"][0])
                        self.assertEqual(result[1]["value"], result[3]["value"][1])

    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("gradio", "openai", "whisper_timestamped")),
                         "requires the demo dependencies")
    def test_mono_pcm24_default_patch_is_exact(self):
        ui = runpy.run_path(str(Path(__file__).parents[1] / "demo" / "gradio-demo.py"))
        x = (np.arange(16000, dtype=np.int32) - 8000) << 13
        path = ui["cache_wav"]("default.wav", x, 16000, "PCM_24", patches={20: -x[20:40, None]})
        x[20:40] *= -1
        np.testing.assert_array_equal(sf.read(path, dtype="int32")[0], x)

    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("gradio", "openai", "whisper_timestamped")),
                         "requires the demo dependencies")
    def test_browser_edits_reused_preview_and_stale_measurements(self):
        import gradio as gr

        self.enterContext(patch.dict(os.environ, GRADIO_TEMP_DIR=str(self.root / "gradio"),
                                     GRADIO_ANALYTICS_ENABLED="False"))
        ui = runpy.run_path(str(Path(__file__).parents[1] / "demo" / "gradio-demo.py"))
        plan = dict(self.plan, speakers=["Pat", "Jo & Kim"], version="v1",
                    targets={"Jo & Kim": (None, (10., 12.))})
        selected = json.dumps(["v1", [["Pat", False], ["Jo & Kim", True], ["Pat", True]]])
        choices = ui["preview_choices"](plan, selected, "sentences", "c")
        self.assertEqual(choices["choices"], [("2. Jo & Kim · B · <Again?>", "b"), ("3. Pat · C · Last.", "c")])
        self.assertEqual(choices["value"], "c")
        self.assertEqual(ui["preview_choices"](plan, selected, "sentences", "a")["value"], "b")
        self.assertFalse(ui["preview_choices"](plan, selected, "range")["visible"])
        self.assertFalse(ui["preview_choices"](plan, selected, "entire")["visible"])
        args = [self.source, self.target, "upload", 0, None, "sentences", 0, None, selected,
                "cosyvoice", 30, .7, "b", plan]
        order = {"latest": 1}
        score = dict(original_vs_target=.31, final_vs_target=.76, analyzed_seconds=1, short_clip=True)
        with patch("playdiffusion.voice_service.ServiceVoiceConverter") as service, \
                patch("playdiffusion.speaker_embeddings.reference_comparison") as factory:
            service.return_value.side_effect = lambda samples, rate: -samples
            factory.return_value.return_value = score
            stage, publish = ui["stage_voice_job"], ui["publish_voice_controls"]
            measure = ui["measure_voice_similarity"]
            staged, _ = stage(*args, True, 1, order, version="v1")
            self.assertTrue(publish(staged, order)[4]["interactive"])
            factory.assert_not_called()
            preview = measure(1, order)
            self.assertNotIn("<th>Default</th>", preview)
            self.assertIn("Preview", preview)
            self.assertIn("2. &lt;Again?&gt;", preview)
            self.assertIn("Jo &amp; Kim", preview)
            self.assertIn("+0.450", preview)
            self.assertNotIn("Last.", preview)
            self.assertNotIn(self.root.name, preview)
            self.assertEqual(service.return_value.call_count, 1)
            staged, _ = stage(*args, False, 1, order, version="v1")
            published = publish(staged, order)
            self.assertEqual(published[5], "")
            self.assertEqual(published[2]["label"], "Converted recording")
            self.assertTrue(all(not item["visible"] for item in published[6:]))
            report = measure(1, order)
            self.assertNotIn("Preview", report)
            self.assertIn("3. Last.", report)
            self.assertIn("Pat · Default target", report)
            self.assertNotIn("First.", report)
            self.assertEqual(service.return_value.call_count, 2)
            with patch("playdiffusion.voice_similarity.measure_lines",
                       side_effect=lambda *a, **k: order.update(converted=order["converted"].copy())):
                self.assertEqual(measure(1, order), gr.skip())
            self.assertFalse(ui["clear_voice_result"](2, order)[4]["interactive"])
            self.assertEqual(measure(1, order), gr.skip())
            self.assertEqual(publish(staged, order), gr.skip())
