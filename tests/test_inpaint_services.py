import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from playdiffusion import InpaintInput, PlayDiffusion
from playdiffusion.inpaint_services import WORKERS
from playdiffusion.local_inpaint import inpaint_local


class ServiceEditTests(unittest.TestCase):
    rate = 22050

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = self.root / "source.wav"
        self.words = "We heard the same words today and heard the same words tomorrow again".split()
        times = [dict(word=w, start=i * .5, end=(i+1) * .5) for i, w in enumerate(self.words)]
        t = np.arange(round(len(self.words) * .5 * self.rate)) / self.rate
        x = .1 * np.column_stack((np.sin(t * 1280), np.sin(t * 1280 + .2)))
        sf.write(path, x, self.rate, subtype="PCM_24")
        self.source = sf.read(path, dtype="int32")[0]
        self.original = " ".join(self.words)
        self.request = InpaintInput(audio=str(path), input_text=self.original, input_word_times=times,
                                    output_text=self.original.replace("tomorrow", "yesterday"))
        self.clone = self.enterContext(patch("playdiffusion.inpaint_tts.synthesize_replacement"))
        self.native = self.enterContext(patch("playdiffusion.inpaint_native.native_replacement"))
        self.clone.return_value = self.native.return_value = self.tone(.5)

    @staticmethod
    def tone(seconds):
        return 24000, (.24 * np.sin(.09 * np.arange(round(seconds * 24000)))).astype(np.float32)

    def run_worker(self, key, **options):
        request = self.request.model_copy(update={"inpaint_backend": key, **options})
        spans = []
        rate, samples = inpaint_local(None, request, spans)
        self.assertEqual(rate, self.rate)
        self.assertEqual(samples.shape, self.source.shape)
        self.assertEqual(samples.dtype, self.source.dtype)
        cursor = 0
        for span in spans:
            self.assertEqual((span.input_start, span.input_end), (span.output_start, span.output_end))
            a, b = round(span.input_start * rate), round(span.input_end * rate)
            np.testing.assert_array_equal(samples[cursor:a], self.source[cursor:a])
            self.assertFalse(np.array_equal(samples[a:b], self.source[a:b]))
            np.testing.assert_array_equal(samples[[a, b-1]], self.source[[a, b-1]])
            cursor = b
        np.testing.assert_array_equal(samples[cursor:], self.source[cursor:])
        return [(s.input_start, s.input_end) for s in spans]

    def test_all_workers_combine_a_selected_occurrence_and_a_text_edit(self):
        for key in WORKERS:
            with self.subTest(key=key):
                self.native.reset_mock()
                self.clone.reset_mock()
                self.assertEqual(self.run_worker(key, regenerate_word_ranges=[(3, 4)]), [(1.5, 2.), (5.5, 6.)])
                if key in ("voicecraft", "firered-instruct"):
                    self.clone.assert_not_called()
                    self.assertEqual([call.args[6] for call in self.native.call_args_list], [["same"], ["yesterday"]])
                    self.assertEqual(self.native.call_args_list[0].args[4:6], (3, 4))
                else:
                    self.native.assert_not_called()
                    self.assertEqual([call.args[1] for call in self.clone.call_args_list], ["same", "yesterday"])

    def test_one_sided_prompts_exclude_the_other_speaker(self):
        for side, expected in (("after", "today and heard the same words"),
                               ("before", "We heard the same")):
            self.run_worker("cosyvoice-tts", reference_context=side, output_text=self.original,
                            regenerate_word_ranges=[(4, 5)])
            self.assertEqual(self.clone.call_args.args[-1], expected)
            self.assertEqual(len(self.clone.call_args.args[2]), round(.5 * len(expected.split()) * self.rate))

    def test_widened_overlapping_masks_merge_and_preserve_the_new_word_count(self):
        self.native.return_value = self.tone(2.5)
        self.assertEqual(self.run_worker("voicecraft", preserve_neighbor_words=False,
                                         output_text=self.original.replace("today", "last night"),
                                         regenerate_word_ranges=[(3, 4)]), [(1., 3.5)])
        self.native.assert_called_once()
        self.assertEqual(self.native.call_args.args[6], "the same words last night and".split())

    def test_short_line_can_use_its_own_original_voice_when_context_is_insufficient(self):
        self.request.input_text = "We heard the"
        self.request.input_word_times = self.request.input_word_times[:3]
        self.run_worker("cosyvoice-rl", output_text="We heard them")
        self.assertEqual(self.clone.call_args.args[-1], "We heard")
        self.clone.return_value = self.tone(1.)
        self.run_worker("cosyvoice-rl", output_text="We found them")
        self.assertEqual(self.clone.call_args.args[-1], "We heard the")
        with self.assertRaisesRegex(ValueError, "at least one second"):
            self.run_worker("cosyvoice-rl", output_text="We found them", reference_context="before")

    def test_insertions_bad_timing_and_unfit_outputs_fail_without_full_resynthesis(self):
        for backend in WORKERS:
            with self.assertRaisesRegex(ValueError, "fixed-duration"):
                self.run_worker(backend, output_text="Hello " + self.original)
            with self.assertRaisesRegex(ValueError, "ordered ASR"):
                self.run_worker(backend, input_word_times=[])
        self.native.assert_not_called()
        self.clone.assert_not_called()
        self.clone.return_value = self.tone(1.2)
        with self.assertRaisesRegex(ValueError, "1.20 s for a 0.50 s slot"):
            self.run_worker("qwen-tts")

    def test_python_dispatch_and_diagnostics_use_fixed_duration_without_playdiffusion_models(self):
        self.clone.return_value = self.tone(.6)
        with patch.dict(os.environ, PLAYDIFFUSION_DIAGNOSTICS_DIR=str(self.root)), \
                patch.object(PlayDiffusion, "_inpaint_full", side_effect=AssertionError):
            engine = PlayDiffusion.__new__(PlayDiffusion)
            engine.device = "cpu"
            request = self.request.model_copy(update={"inpaint_backend": "cosyvoice-rl", "audio_diagnostics": True})
            (rate, samples), spans = engine.inpaint_with_spans(request)
        self.assertEqual((rate, samples.shape, len(spans)), (self.rate, self.source.shape, 1))
        report = json.loads(next(self.root.rglob("*.json")).read_text())
        self.assertEqual(report["native_vocoder_sample_rate_hz"], 24000)
        self.assertEqual(report["generation_settings"]["inpaint_backend"], "cosyvoice-rl")
        self.assertAlmostEqual(report["splices"][0]["mix"]["tempo_ratio"], 1.2)
