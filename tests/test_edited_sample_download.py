import importlib.util
import os
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from playdiffusion import PlayDiffusion
from playdiffusion.edit_spans import EditSpan


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("gradio", "openai", "whisper_timestamped")),
                     "requires the demo dependencies")
class EditedSampleDownloadTests(unittest.TestCase):
    rate = 22050

    @classmethod
    def setUpClass(cls):
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.enterClassContext(patch.dict(os.environ, GRADIO_TEMP_DIR=str(root / "gradio"),
                                         GRADIO_ANALYTICS_ENABLED="False", MPLCONFIGDIR=str(root / "mpl")))
        demo_path = Path(__file__).resolve().parents[1] / "demo" / "gradio-demo.py"
        spec = importlib.util.spec_from_file_location("edited_sample_demo", demo_path)
        cls.app = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.app)
        with cls.app.gr.Blocks(analytics_enabled=False) as blocks:
            cls.app.build_modes(blocks)
        cls.dependencies = list(blocks.fns.values())
        cls.events = {event.fn: event for event in cls.dependencies if event.fn}

    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = str(root / "source.wav")
        # Input and output have different clocks, waveforms and channel counts.
        sf.write(self.source, np.zeros(16 * 16000, dtype=np.int16), 16000)
        self.pcm = np.random.default_rng(42).integers(
            -1400, 1400, (18 * self.rate, 2), dtype=np.int16,
        )
        self.order = {"latest": 0}
        self.engine = Mock()
        self.enterContext(patch.object(self.app, "get_inpainter", return_value=self.engine))
        outputs = self.events[self.app.run_inpainter].outputs
        self.files, = [component for component in outputs if isinstance(component, self.app.gr.File)]
        self.assertEqual(self.files.file_count, "multiple")
        self.run_files = outputs.index(self.files)
        self.clear_files = self.events[self.app.clear_edit_result].outputs.index(self.files)

    def render(self, spans, *, revision=1, backend="playdiffusion"):
        self.engine.inpaint_with_spans.return_value = (self.rate, self.pcm), spans
        return self.app.run_inpainter("old", "new", [dict(word="old", start=1.0, end=2.0)], self.source,
                                      30, 1, 1, .5, .7, 25, False, 10,
                                      inpaint_backend=backend, revision=revision, edit_order=self.order)

    def assert_download(self, file, first, stop):
        path = Path(file.path)
        self.assertEqual(file.orig_name, path.name)
        self.assertEqual(path.suffix.lower(), ".wav")
        with wave.open(str(path), "rb") as wav:
            self.assertEqual(wav.getframerate(), self.rate)
            self.assertEqual(wav.getsampwidth(), 2)
            self.assertEqual(wav.getnchannels(), 1 if self.pcm.ndim == 1 else self.pcm.shape[1])
            self.assertEqual(wav.getnframes(), stop - first)
            expected = self.pcm[first:stop].astype("<i2", copy=False).tobytes()
            self.assertTrue(wav.readframes(wav.getnframes()) == expected,
                            f"Downloaded PCM differs from output frames [{first}, {stop}).")
        return path.name

    def test_all_regions_have_separate_downloads_before_preview_selection(self):
        # The first edit adds two seconds. Fractional sample boundaries in the
        # middle edit distinguish rounding from truncating or rounding outward.
        start = (8 * self.rate + 107.75) / self.rate
        end = (9 * self.rate + 23.25) / self.rate
        spans = [EditSpan(0, .625, 0, 2.625), EditSpan(start - 2, end - 2, start, end),
                 EditSpan(15.5, 16, 17.5, 18)]
        first_result = self.render(spans)
        choices = first_result[3]["choices"]
        self.assertEqual(first_result[3]["value"], choices[0][1])
        update = first_result[self.run_files]
        self.assertTrue(update["visible"])
        files = self.files.postprocess(update["value"]).root
        self.assertEqual(len(files), 3)
        bounds = [(0, round(5.625 * self.rate)), (5 * self.rate + 108, 12 * self.rate + 23),
                  (round(14.5 * self.rate), len(self.pcm))]
        names = [self.assert_download(file, first, stop) for file, (first, stop) in zip(files, bounds)]
        self.assertEqual(len(set(names)), len(names))
        for i, (name, span) in enumerate(zip(names, spans), 1):
            self.assertIn(f"{i:02d}", name)
            self.assertIn(f"{span.output_start:.3f}s-{span.output_end:.3f}s", name)

        # Also check JS-only bindings: a selection must never hide the list
        # while the original and edited listening previews are loading.
        selector, = [c for c in self.events[self.app.run_inpainter].outputs if isinstance(c, self.app.gr.Dropdown)]
        for event in self.dependencies:
            if any(component_id == selector._id for component_id, _ in event.targets):
                self.assertNotIn(self.files, event.outputs)
        with patch.object(self.app, "save_edited_sample", side_effect=AssertionError("Preview re-exported a WAV")):
            previews = self.app.preview_edit(choices[2][1], first_result[1], self.source, 1, self.order, 2)
            self.assertEqual(len(previews), 2)
            self.assertTrue(all(preview["visible"] for preview in previews))
            delayed = self.app.preview_edit(choices[1][1], first_result[1], self.source, 1, self.order, 1)
            self.assertEqual(delayed, self.app.gr.skip())
        for file in files:
            self.assertTrue(Path(file.path).is_file())

        rerender = self.render([spans[1]], revision=1)
        self.assertTrue(rerender[self.run_files]["visible"])
        only_file, = self.files.postprocess(rerender[self.run_files]["value"]).root
        self.assert_download(only_file, *bounds[1])
        old_run = self.app.preview_edit(choices[2][1], rerender[1], self.source, 1, self.order, 3)
        self.assertEqual(old_run, self.app.gr.skip())

    def test_short_mono_download_and_clearing_old_results(self):
        self.pcm = self.pcm[:self.rate + 13, 1].copy()
        result = self.render([EditSpan(.1, .4, .25, .6)])
        mono, = self.files.postprocess(result[self.run_files]["value"]).root
        self.assert_download(mono, 0, len(self.pcm))
        clear = self.app.clear_edit_result(2, self.order)
        self.assertFalse(clear[self.clear_files]["visible"])
        self.assertIsNone(clear[self.clear_files]["value"])
        old_choice = result[3]["value"]
        self.assertEqual(self.app.preview_edit(old_choice, result[1], self.source, 1, self.order), self.app.gr.skip())
        with patch.object(self.app, "save_edited_sample", side_effect=AssertionError("No edit to export")):
            empty_result = self.render([], revision=2)
        self.assertFalse(empty_result[self.run_files]["visible"])
        self.assertIsNone(empty_result[self.run_files]["value"])
        self.assertEqual(self.render([EditSpan(.1, .4, .25, .6)], revision=1), self.app.gr.skip())
        self.assertEqual(self.app.preview_edit(old_choice, empty_result[1], self.source, 2, self.order),
                         self.app.gr.skip())

    def test_edit_cleared_while_wavs_are_exporting_cannot_republish_old_downloads(self):
        exporter = self.app.save_edited_sample

        def finish_after_clear(output, interval, index):
            self.app.clear_edit_result(2, self.order)
            return exporter(output, interval, index)

        with patch.object(self.app, "save_edited_sample", side_effect=finish_after_clear) as export:
            stale = self.render([EditSpan(1, 2, 1, 2)])
        export.assert_called_once()
        self.assertEqual(stale, self.app.gr.skip())

    def test_full_wav_filename_identifies_source_backend_and_output_interval(self):
        controls = self.events[self.app.run_inpainter].outputs
        player, = [c for c in controls if c.elem_id == "edit-output-audio"]
        span = EditSpan(3, 3.75, 4, 4.875)
        several = [EditSpan(0, .625, 0, 2.625), span, EditSpan(15.5, 16, 17.5, 18)]
        self.source = str(Path(self.source).rename(Path(self.source).with_name("Scene 03.wav")))
        for backend, spans, expected in (
            ("playdiffusion", [span], "Scene 03-edited-playdiffusion-4.000s-4.875s.wav"),
            ("f5-tts", [span], "Scene 03-edited-f5-tts-4.000s-4.875s.wav"),
            ("playdiffusion", several, "Scene 03-edited-playdiffusion-3-regions-0.000s-18.000s.wav"),
            ("playdiffusion", [], "Scene 03-render-playdiffusion.wav"),
        ):
            with self.subTest(expected=expected), patch("playdiffusion.local_inpaint.inpaint_f5_with_spans",
                    return_value=((self.rate, self.pcm), spans)):
                result = self.render(spans, backend=backend)
                full = player.postprocess(result[controls.index(player)])
                self.assertEqual(Path(full.path).name, expected)
                self.assertEqual(full.orig_name, expected)
                if spans:
                    regions = self.files.postprocess(result[self.run_files]["value"]).root
                    self.assertEqual([f.orig_name for f in regions], [
                        f"edited-region-{i:02d}-{s.output_start:.3f}s-{s.output_end:.3f}s.wav"
                        for i, s in enumerate(spans, 1)
                    ])

        source = Path(self.source)
        self.source = str(source.rename(source.with_name("録" * 75 + ".wav")))
        result = self.render([span])
        full = player.postprocess(result[controls.index(player)])
        name = Path(full.path).name
        self.assertTrue(name.startswith("録"))
        self.assertTrue(name.endswith("-edited-playdiffusion-4.000s-4.875s.wav"))
        self.assertLessEqual(len(name.encode("utf-8")), 200)

    def test_local_edit_with_missing_times_cannot_resynthesize_the_whole_recording(self):
        engine = PlayDiffusion.__new__(PlayDiffusion)
        engine._inpaint_full = Mock()
        with patch.object(self.app, "get_inpainter", return_value=engine):
            with self.assertRaisesRegex(self.app.gr.Error, "timestamps"):
                self.app.run_inpainter("old", "new", [], self.source, 30, 1, 1, .5, .7, 25, False, 10)
        engine._inpaint_full.assert_not_called()

    def test_full_wav_downloads_and_both_previews_retain_high_precision(self):
        controls = self.events[self.app.run_inpainter].outputs
        player, = [c for c in controls if c.elem_id == "edit-output-audio"]
        span = EditSpan(3, 3.75, 4, 4.875)
        for subtype, dtype, channels, backend in (
            ("PCM_24", "int32", 2, "playdiffusion"), ("PCM_32", "int32", 1, "f5-tts"),
            ("FLOAT", "float32", 2, "f5-tts"), ("DOUBLE", "float64", 1, "playdiffusion"),
        ):
            with self.subTest(subtype=subtype, backend=backend):
                shape = (self.rate * 10, channels) if channels > 1 else self.rate * 10
                rng = np.random.default_rng(16)
                if dtype == "int32":
                    self.pcm = rng.integers(-(2**30), 2**30, shape, dtype=np.int32)
                    if subtype == "PCM_24":
                        self.pcm &= ~255
                else:
                    self.pcm = rng.uniform(-.4, .4, shape).astype(dtype)
                    self.pcm[0] = 1.03333333333
                source = self.pcm[::-1].copy()
                sf.write(self.source, source, self.rate, subtype=subtype)
                with patch("playdiffusion.local_inpaint.inpaint_f5_with_spans",
                           return_value=((self.rate, self.pcm), [span])):
                    result = self.render([span], backend=backend)
                full = player.postprocess(result[controls.index(player)])
                region, = self.files.postprocess(result[self.run_files]["value"]).root
                original_ab, edited_ab = [c.postprocess(result[controls.index(c)]["value"])
                                          for c in self.events[self.app.preview_edit].outputs]
                for file, samples, first, last in (
                    (full, self.pcm, 0, 10), (region, self.pcm, 1, 7.875),
                    (original_ab, source, 2.75, 4), (edited_ab, self.pcm, 3.75, 5.125),
                ):
                    info = sf.info(file.path)
                    self.assertEqual((info.subtype, info.samplerate, info.channels), (subtype, self.rate, channels))
                    decoded, _ = sf.read(file.path, dtype=dtype)
                    np.testing.assert_array_equal(decoded, samples[round(first * self.rate):round(last * self.rate)])
