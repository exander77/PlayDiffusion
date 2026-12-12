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
from playdiffusion.edit_spans import EditSpan
from playdiffusion.utils.audio_utils import Timer


class VideoSyncTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.words = [f"word{i}" for i in range(20)]
        self.times = [dict(word=w, start=i * .5 + .1, end=i * .5 + .4) for i, w in enumerate(self.words)]
        # Rounding outward on the 50 Hz codec grid gives 11 and 17 frames.
        self.times[6].update(start=3.107, end=3.31042)
        self.times[10].update(start=5.103, end=5.43951)
        self.engine = engine = PlayDiffusion.__new__(PlayDiffusion)
        engine.frame_rate = 50
        engine.static_word_buffer = 5
        engine.dynamic_word_buffer = 1
        engine.break_spacing_time = .5
        engine.max_audio_frames = 750
        engine.device = torch.device("cpu")
        engine.timer = Timer()
        engine.mm = Mock()
        engine.mm.speech_tokenizer_sample_rate = 16000
        engine.mm.speech_tokenizer.waveform_to_units.side_effect = (
            lambda audio: torch.arange(max(0, 1 + (audio.numel() - 400) // 320)).unsqueeze(0)
        )
        engine.mm.tokenizer.encode_normalized_to_tensor.return_value = torch.tensor([1])
        self.generate = engine.mm.inpainter.generate
        self.generate.side_effect = lambda **kwargs: kwargs["code"].masked_fill(
            kwargs["code"] == 8857, -self.generate.call_count
        )
        engine.mm.vocoder.output_frequency = 24000
        engine.mm.vocoder.side_effect = self.vocode
        self.enterContext(patch("playdiffusion.inference.get_vocoder_embedding", return_value=torch.zeros(1)))

    @staticmethod
    def vocode(tokens, embedding):
        # Give each generated token a recognizable tone. Distinct source-token
        # indices on either side expose the real mask passed to the model.
        ids = tokens.numpy().reshape(-1, 1)
        freq = np.where(ids == -1, 750, np.where(ids == -2, 1200, 200))
        frames = .1 * np.sin(2 * np.pi * freq * np.arange(480) / 24000)
        return torch.from_numpy(frames.astype(np.float32).reshape(1, -1))

    def recording(self, rate, subtype):
        path = self.root / "source.wav"
        # An incomplete last codec frame belongs to the original recording.
        clock = np.arange(10 * rate + 137) / rate
        samples = .1 * np.sin(2 * np.pi * 200 * clock)
        if subtype == "PCM_24":
            samples = np.stack((samples, .08 * np.sin(2 * np.pi * 250 * clock + .07)), axis=1)
        sf.write(path, samples, rate, subtype=subtype)
        original, _ = sf.read(path, dtype="int32" if subtype == "PCM_24" else "int16")
        target = self.words.copy()
        target[6], target[10] = "banana", "cat"
        return original, InpaintInput(audio=str(path), input_text=" ".join(self.words),
                                      output_text=" ".join(target), input_word_times=self.times,
                                      audio_token_syllable_ratio=7)

    def mask_budgets(self):
        budgets = []
        for call in self.generate.call_args_list:
            kw = call.kwargs
            start, end = kw["start_frame"], kw["end_frame"]
            code = kw["code"][0]
            self.assertTrue(torch.all(code[start:end] == 8857))
            first_source = int(code[start - 1]) + 1
            source_stop = int(code[end])
            budgets.append((first_source, source_stop, end - start))
        return budgets

    def test_python_default_preserves_variable_generation_lengths(self):
        _, request = self.recording(16000, "PCM_16")
        self.assertFalse(request.keep_video_sync)
        _, (first, second) = self.engine.inpaint_with_spans(request)
        self.assertEqual(self.mask_budgets(), [(155, 166, 21), (255, 272, 7)])
        self.assertGreater(first.output_end, first.input_end)
        self.assertGreater(second.output_start, second.input_start)

    def test_model_uses_each_original_budget_and_both_splices_keep_the_source_timeline(self):
        for rate, subtype in ((44100, "PCM_24"), (16000, "PCM_16")):
            with self.subTest(rate=rate, subtype=subtype):
                self.engine.mm.reset_mock()
                original, request = self.recording(rate, subtype)
                captures = self.root / subtype
                with patch.dict(os.environ, PLAYDIFFUSION_DIAGNOSTICS_DIR=str(captures)):
                    (out_rate, output), marks = self.engine.inpaint_with_spans(request.model_copy(update={
                        "keep_video_sync": True, "audio_diagnostics": True,
                    }))
                # The free-running model also generates 28 total frames (21+7).
                # Only per-edit budgets can preserve the speech between edits.
                self.assertEqual(self.mask_budgets(), [(155, 166, 11), (255, 272, 17)])
                self.assertEqual((out_rate, output.shape, output.dtype), (rate, original.shape, original.dtype))
                self.assertEqual(len(marks), 2)
                cursor = 0
                for mark, word, freq in zip(marks, (6, 10), (750, 1200)):
                    self.assertEqual((mark.input_start, mark.input_end), (mark.output_start, mark.output_end))
                    a, b = [round(t * rate) for t in (mark.input_start, mark.input_end)]
                    self.assertLessEqual(mark.input_start, self.times[word]["start"])
                    self.assertGreaterEqual(mark.input_end, self.times[word]["end"])
                    np.testing.assert_array_equal(output[cursor:a], original[cursor:a])
                    self.assertFalse(np.array_equal(output[a:b], original[a:b]))
                    center = round((self.times[word]["start"] + self.times[word]["end"]) * rate / 2)
                    block = output[center - rate // 20:center + rate // 20].reshape(rate // 10, -1)[:, 0]
                    peak = np.argmax(abs(np.fft.rfft(block * np.hanning(len(block))))) * rate / len(block)
                    self.assertAlmostEqual(peak, freq, delta=20)
                    cursor = b
                np.testing.assert_array_equal(output[cursor:], original[cursor:])

                report_path, = captures.glob("*/edit-*/levels.json")
                report = json.loads(report_path.read_text())
                self.assertTrue(report["generation_settings"]["keep_video_sync"])
                self.assertEqual(report["input_excerpt_in_recording"], report["output_excerpt_in_recording"])
                clip = report["output_excerpt_in_recording"]
                saved, _ = sf.read(report_path.with_name("final.wav"), dtype=str(output.dtype))
                np.testing.assert_array_equal(saved, output[clip["start_frame"]:clip["end_frame_exclusive"]])
                self.assertEqual(len(report["splices"]), 2)
                for splice, mark in zip(report["splices"], marks):
                    self.assertEqual(splice["splice_in_original"], splice["splice_in_final"])
                    final = splice["splice_in_final"]
                    self.assertEqual((clip["start_frame"] + final["start_frame"],
                                      clip["start_frame"] + final["end_frame_exclusive"]),
                                     (round(mark.output_start * rate), round(mark.output_end * rate)))

    def test_insertion_can_use_the_duration_of_adjacent_spoken_words(self):
        original, request = self.recording(16000, "PCM_16")
        target = self.words.copy()
        target.insert(8, "fresh")
        (rate, output), (mark,) = self.engine.inpaint_with_spans(request.model_copy(update={
            "output_text": " ".join(target), "keep_video_sync": True,
        }))
        (first, last, budget), = self.mask_budgets()
        self.assertGreater(last, first)
        self.assertEqual(budget, last - first)
        self.assertEqual(len(output), len(original))
        self.assertEqual((mark.input_start, mark.input_end), (mark.output_start, mark.output_end))
        np.testing.assert_array_equal(output[round(mark.output_end * rate):], original[round(mark.input_end * rate):])

    def test_long_selected_phrase_shares_one_budget_across_model_calls(self):
        original, request = self.recording(16000, "PCM_16")
        self.engine.max_audio_frames = 18
        replacements = "follow every painted yellow arrow".split()
        target = self.words.copy()
        target[6:9] = replacements
        (rate, output), (mark,) = self.engine.inpaint_with_spans(request.model_copy(update={
            "output_text": " ".join(target), "regenerate_word_range": (6, 9), "keep_video_sync": True,
        }))
        chunks = [call.kwargs for call in self.generate.call_args_list]
        budgets = [chunk["end_frame"] - chunk["start_frame"] for chunk in chunks]
        self.assertGreater(len(budgets), 1)
        self.assertTrue(all(0 < frames <= self.engine.max_audio_frames for frames in budgets))
        # Source word 6 starts during token 155; word 8 ends at token 220.
        self.assertEqual(sum(budgets), 220 - 155)
        prompts = [call.args[0] for call in self.engine.mm.tokenizer.encode_normalized_to_tensor.call_args_list]
        text = " ".join(prompts).split()
        self.assertEqual([w for w in text if w in replacements], replacements)
        self.assertEqual((mark.input_start, mark.input_end), (mark.output_start, mark.output_end))
        self.assertEqual(len(output), len(original))
        a, b = [round(t * rate) for t in (mark.input_start, mark.input_end)]
        np.testing.assert_array_equal(output[:a], original[:a])
        np.testing.assert_array_equal(output[b:], original[b:])

    def test_last_word_regenerates_through_the_partial_final_frame(self):
        rate = 44100
        original, request = self.recording(rate, "PCM_24")
        target = self.words.copy()
        target[-1] = "last"
        times = [dict(word) for word in self.times]
        times[-1]["end"] = len(original) / rate
        (_, output), (mark,) = self.engine.inpaint_with_spans(request.model_copy(update={
            "input_word_times": times, "output_text": " ".join(target), "keep_video_sync": True,
        }))
        self.assertEqual((mark.input_end, mark.output_end), (len(original) / rate,) * 2)
        self.assertEqual(output.shape, original.shape)
        np.testing.assert_array_equal(output[:round(mark.input_start * rate)], original[:round(mark.input_start * rate)])
        self.assertFalse(np.array_equal(output[-137:], original[-137:]))
        self.assertGreater(np.std(output[-137:, 0].astype(float)) / 2**31, .005)

    def test_deleting_an_isolated_word_without_target_speech_is_rejected(self):
        original, request = self.recording(16000, "PCM_16")
        times = [dict(word="here", start=.1, end=.5), dict(word="erase", start=3.0, end=3.4),
                 dict(word="later", start=8.0, end=8.4)]
        sparse = np.zeros_like(original)
        for word in times:
            section = slice(round(word["start"] * 16000), round(word["end"] * 16000))
            sparse[section] = original[section]
        sf.write(request.audio, sparse, 16000)
        with self.assertRaisesRegex(ValueError, "speech|neighbor"):
            self.engine.inpaint(request.model_copy(update={
                "input_text": "here erase later", "output_text": "here later",
                "input_word_times": times, "keep_video_sync": True,
            }))
        self.generate.assert_not_called()

    def test_mismatched_individual_model_spans_are_rejected_even_when_total_length_matches(self):
        _, request = self.recording(44100, "PCM_24")

        def incorrect_render(excerpt, edit_spans, *, preserve_neighbor_words, float_output, planned_edits):
            self.assertTrue(float_output)
            edit_spans.extend([EditSpan(3.1, 3.32, 3.1, 3.52), EditSpan(5.1, 5.44, 5.3, 5.44)])
            return 44100, np.zeros(sf.info(excerpt.audio).frames, dtype=np.float32)

        self.engine._inpaint_full = incorrect_render
        with self.assertRaises(ValueError):
            self.engine.inpaint_with_spans(request.model_copy(update={"keep_video_sync": True}))
