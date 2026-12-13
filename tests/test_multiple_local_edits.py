import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
import torch

from playdiffusion import InpaintInput, PlayDiffusion
from playdiffusion.utils.audio_utils import Timer


class MultipleLocalEditsTests(unittest.TestCase):
    rate = 16000

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = self.root / "source.wav"
        self.words = [f"word{i}" for i in range(46)]
        for i in (6, 7, 9, 10, 39):
            self.words[i] = "again"
        self.times = [dict(word=w, start=i * .5 + .1, end=i * .5 + .4) for i, w in enumerate(self.words)]
        text = " ".join(self.words)
        self.request = InpaintInput(audio=str(path), input_text=text, output_text=text,
                                    input_word_times=self.times, audio_token_syllable_ratio=10,
                                    regenerate_word_ranges=[(10, 12), (39, 40), (7, 8)])
        self.original = self.tone(200, len(self.words) * self.rate // 2, self.rate)
        sf.write(path, self.original, self.rate)

        # Retain both planners, the timing and splice code, and the diagnostic writer.
        engine = self.engine = PlayDiffusion.__new__(PlayDiffusion)
        engine.frame_rate = 50
        engine.static_word_buffer = 5
        engine.dynamic_word_buffer = 1
        engine.break_spacing_time = .5
        engine.max_audio_frames = 750
        engine.device = torch.device("cpu")
        engine.timer = Timer()
        engine.mm = Mock()
        engine.mm.speech_tokenizer_sample_rate = self.rate
        engine.mm.speech_tokenizer.waveform_to_units.side_effect = (
            lambda audio: torch.arange(audio.numel() // 320).unsqueeze(0))
        engine.mm.tokenizer.encode_normalized_to_tensor.return_value = torch.tensor([1])
        engine.mm.inpainter.generate.side_effect = lambda **kw: kw["code"].masked_fill(kw["code"] == 8857, -1)
        engine.mm.vocoder.output_frequency = self.rate
        engine.mm.vocoder.side_effect = self.vocode
        self.enterContext(patch("playdiffusion.inference.get_vocoder_embedding", return_value=torch.zeros(1)))
        self.enterContext(patch("playdiffusion.f5_inpainter.render_f5", side_effect=self.render_f5))
        self.local_render = self.enterContext(patch.object(engine, "_inpaint_full", wraps=engine._inpaint_full))

    @staticmethod
    def tone(hz, length, rate):
        return np.rint(3000 * np.sin(2 * np.pi * hz * np.arange(length) / rate)).astype(np.int16)

    def vocode(self, tokens, embedding):
        hz = np.where(tokens.numpy().reshape(-1, 1) == -1, 700, 200)
        return torch.from_numpy(self.tone(hz, 320, self.rate).reshape(1, -1).astype(np.float32) / 32768)

    def render_f5(self, path, text, spans, *, device, steps):
        return 24000, self.tone(700, round(sf.info(path).duration * 24000), 24000), spans

    def check_audio(self, request, expected):
        (rate, output), marks = self.engine.inpaint_with_spans(request)
        self.assertEqual(len(marks), len(expected))
        source_tail = output_tail = 0
        for mark, (first, stop) in zip(marks, expected):
            self.assertLessEqual(mark.input_start, self.times[first]["start"] + .02)
            self.assertGreaterEqual(mark.input_end, self.times[stop - 1]["end"] - .02)
            a, b = round(rate * mark.input_start), round(rate * mark.input_end)
            c, d = round(rate * mark.output_start), round(rate * mark.output_end)
            if request.keep_video_sync:
                self.assertEqual((a, b), (c, d))
            np.testing.assert_array_equal(output[output_tail:c], self.original[source_tail:a])
            self.assertFalse(np.array_equal(output[c:d], self.original[a:b]))
            source_tail, output_tail = b, d
        np.testing.assert_array_equal(output[output_tail:], self.original[source_tail:])

    def test_selected_occurrences_and_text_change_in_separate_crops(self):
        target = self.words.copy()
        target[25:26] = ["two", "words"]
        for backend in ("playdiffusion", "f5-tts"):
            directory = self.root / backend
            with self.subTest(backend=backend), patch.dict(os.environ, PLAYDIFFUSION_DIAGNOSTICS_DIR=str(directory)):
                request = self.request.model_copy(update={
                    "inpaint_backend": backend, "output_text": " ".join(target),
                    "audio_diagnostics": True, "keep_video_sync": True,
                })
                self.check_audio(request, [(7, 8), (10, 12), (25, 26), (39, 40)])
                reports = sorted(directory.glob("*/edit-*/levels.json"))
                first, middle, last = (json.loads(p.read_text()) for p in reports)
                self.assertEqual(first["requested_word_ranges_in_recording"], [
                    {"start_index": 7, "end_index_exclusive": 8},
                    {"start_index": 10, "end_index_exclusive": 12},
                ])
                self.assertNotIn("requested_words_in_recording", first)
                self.assertIn("two words", middle["output_text"])
                self.assertNotIn("requested_word_ranges_in_recording", middle)
                self.assertNotIn("requested_words_in_recording", middle)
                self.assertEqual(last["requested_words_in_recording"], {"start_index": 39, "end_index_exclusive": 40})
                self.assertEqual(last["input_text"], last["output_text"])
        crops = [call.args[0] for call in self.local_render.call_args_list]
        self.assertEqual([crop.regenerate_word_ranges for crop in crops], [[(6, 7), (9, 11)], [], [(6, 7)]])

    def test_phrase_replacement_between_two_requested_ranges(self):
        target = self.words.copy()
        target[11:12] = ["more", "words"]
        for backend in ("playdiffusion", "f5-tts"):
            with self.subTest(backend=backend):
                request = self.request.model_copy(update={
                    "inpaint_backend": backend, "output_text": " ".join(target),
                    "regenerate_word_ranges": [(7, 8), (15, 17)], "keep_video_sync": True,
                })
                self.check_audio(request, [(7, 8), (11, 12), (15, 17)])
        self.local_render.assert_called_once()
        edits = self.local_render.call_args.kwargs["planned_edits"]
        self.assertEqual([(e.ref_start_idx, e.hyp_start_idx) for e in edits], [(6, 6), (10, 10), (14, 15)])

    def test_same_text_variable_duration_and_directional_context(self):
        request = self.request.model_copy(update={"reference_context": "before", "regenerate_word_range": (7, 8)})
        self.check_audio(request, [(7, 8), (10, 12), (39, 40)])
        first, second, last = [call.args[0] for call in self.local_render.call_args_list]
        self.assertEqual(first.regenerate_word_ranges, [(6, 7)])
        self.assertEqual(second.regenerate_word_ranges, [(2, 4)])
        self.assertEqual(last.regenerate_word_ranges, [(6, 7)])
        self.assertTrue(all(crop.regenerate_word_range is None for crop in (first, second, last)))

    def test_missing_times_never_fall_back_to_full_recording(self):
        with self.assertRaisesRegex(ValueError, "timestamps"):
            self.engine.inpaint_with_spans(self.request.model_copy(update={"input_word_times": []}))
        self.local_render.assert_not_called()
