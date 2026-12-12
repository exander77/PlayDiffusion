import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
import torch

from playdiffusion import InpaintInput, PlayDiffusion
from playdiffusion.utils.audio_utils import Timer


class SelectedTranscriptEditsTests(unittest.TestCase):
    rate = 16000
    hop = 320

    def setUp(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "recording.wav"
        self.words = [f"cue{i}" for i in range(48)]
        for i in (7, 20, 35):
            self.words[i] = "mara"
        self.times = [dict(word=w, start=i + .10, end=i + .72) for i, w in enumerate(self.words)]
        clock = np.arange(len(self.words) * self.rate) / self.rate
        self.original = np.rint(3000 * np.sin(2 * np.pi * 200 * clock)).astype(np.int16)
        sf.write(path, self.original, self.rate)
        text = " ".join(self.words)
        self.request = InpaintInput(audio=str(path), input_text=text, output_text=text,
                                    input_word_times=self.times, audio_token_syllable_ratio=10)

        self.engine = engine = PlayDiffusion.__new__(PlayDiffusion)
        engine.frame_rate = 50
        engine.static_word_buffer = 5
        engine.dynamic_word_buffer = 1
        engine.break_spacing_time = .5
        engine.max_audio_frames = 750
        engine.timer = Timer()
        engine.device = torch.device("cpu")
        engine.mm = Mock()
        engine.mm.speech_tokenizer_sample_rate = self.rate
        engine.mm.speech_tokenizer.waveform_to_units.side_effect = (
            lambda audio: torch.arange(audio.numel() // self.hop).unsqueeze(0)
        )
        engine.mm.tokenizer.encode_normalized_to_tensor.side_effect = lambda text: torch.tensor(list(map(ord, text)))
        engine.mm.inpainter.generate.side_effect = lambda **kw: kw["code"].masked_fill(kw["code"] == 8857, -1)
        engine.mm.vocoder.output_frequency = self.rate
        engine.mm.vocoder.side_effect = self.vocode
        self.enterContext(patch("playdiffusion.inference.get_vocoder_embedding", return_value=torch.zeros(1)))
        self.f5 = self.enterContext(patch("playdiffusion.f5_inpainter.render_f5", side_effect=self.render_f5))

    def vocode(self, tokens, embedding):
        hz = np.where(tokens.numpy().reshape(-1, 1) == -1, 700, 200)
        frames = .1 * np.sin(2 * np.pi * hz * np.arange(self.hop) / self.rate)
        return torch.from_numpy(frames.astype(np.float32).reshape(1, -1))

    def render_f5(self, path, text, spans, *, device, steps):
        samples = round(sf.info(path).duration * 24000)
        wave = np.rint(4000 * np.sin(2 * np.pi * 700 * np.arange(samples) / 24000))
        return 24000, wave.astype(np.int16), spans

    def run_edit(self, backend, target, selection=None, *, local=True):
        self.f5.reset_mock()
        self.engine.mm.reset_mock()
        request = self.request.model_copy(update={
            "inpaint_backend": backend, "regenerate_word_range": selection, "local_edit": local,
            "output_text": " ".join(target),
        })
        (_, output), marks = self.engine.inpaint_with_spans(request)
        if backend == "f5-tts":
            prompts = [args[1] for args, _ in self.f5.call_args_list]
        else:
            prompts = ["".join(map(chr, call.kwargs["text_tokens"].tolist()))
                       for call in self.engine.mm.inpainter.generate.call_args_list]
        if local:
            source_tail = output_tail = 0
            for mark in marks:
                a, b = [round(t * self.rate) for t in (mark.input_start, mark.input_end)]
                c, d = [round(t * self.rate) for t in (mark.output_start, mark.output_end)]
                self.assertGreaterEqual(a, source_tail)
                self.assertGreaterEqual(c, output_tail)
                np.testing.assert_array_equal(output[output_tail:c], self.original[source_tail:a])
                self.assertFalse(np.array_equal(output[c:d], self.original[a:b]))
                source_tail, output_tail = b, d
            np.testing.assert_array_equal(output[output_tail:], self.original[source_tail:])
        return prompts, marks

    def assert_covers(self, mark, start, stop):
        self.assertLessEqual(mark.input_start, self.times[start]["start"] + .02)
        self.assertGreaterEqual(mark.input_end, self.times[stop - 1]["end"] - .02)
        self.assertGreater(mark.input_start, self.times[start]["start"] - 2)
        self.assertLess(mark.input_end, self.times[stop - 1]["end"] + 2)

    def test_selected_phrase_between_word_count_changes_stays_on_its_original_occurrence(self):
        target = self.words.copy()
        target[37:39] = ["sunset"]
        target[4:5] = ["open", "the", "gate"]
        for backend in ("playdiffusion", "f5-tts"):
            with self.subTest(backend=backend):
                prompts, marks = self.run_edit(backend, target, (20, 22))
                self.assertEqual(len(prompts), 3)
                self.assertEqual(len(marks), 3)
                for prompt, expected, span, mark in zip(prompts,
                        ("open the gate", "cue19 mara cue21 cue22", "sunset"),
                        ((4, 5), (20, 22), (37, 39)), marks):
                    self.assertIn(expected, prompt)
                    self.assert_covers(mark, *span)
                self.assertNotIn("cue4", prompts[0].split())
                self.assertNotIn("cue37", prompts[2].split())
                self.assertNotIn("cue38", prompts[2].split())
                if backend == "f5-tts":
                    self.assertEqual([len(c.args[2]) for c in self.f5.call_args_list], [1, 1, 1])

    def test_overlapping_replacement_and_selection_render_once_with_the_changed_prompt(self):
        target = self.words.copy()
        target[20:21] = ["mary", "anne"]
        for backend, local in (("playdiffusion", True), ("playdiffusion", False), ("f5-tts", True)):
            with self.subTest(backend=backend, local=local):
                prompts, marks = self.run_edit(backend, target, (19, 22), local=local)
                self.assertEqual(len(prompts), 1)
                self.assertIn("cue19 mary anne cue21", prompts[0])
                self.assertNotIn("cue19 mara", prompts[0])
                mark, = marks
                self.assert_covers(mark, 19, 22)
                self.assertAlmostEqual(mark.input_start, self.times[19]["start"], delta=.09)
                self.assertAlmostEqual(mark.input_end, self.times[21]["end"], delta=.09)
                if backend == "f5-tts":
                    self.assertEqual(len(self.f5.call_args.args[2]), 1)

    def test_separate_changes_in_one_local_crop_use_the_shifted_target_indices(self):
        target = self.words.copy()
        target[17:18] = ["almost", "there"]
        for backend in ("playdiffusion", "f5-tts"):
            with self.subTest(backend=backend):
                prompts, (changed, selected) = self.run_edit(backend, target, (20, 21))
                self.assert_covers(changed, 17, 18)
                self.assert_covers(selected, 20, 21)
                self.assertLess(changed.input_end, selected.input_start)
                self.assertIn("almost there", prompts[0])
                self.assertIn("cue19 mara cue21", prompts[-1])
                if backend == "f5-tts":
                    self.f5.assert_called_once()
                    self.assertEqual(len(self.f5.call_args.args[2]), 2)
                else:
                    self.engine.mm.speech_tokenizer.waveform_to_units.assert_called_once()

    def test_native_insertion_deletion_and_an_optional_distant_selection(self):
        target = self.words.copy()
        del target[37]
        target.insert(5, "fresh")
        for selection in (None, (20, 21)):
            with self.subTest(selection=selection):
                prompts, marks = self.run_edit("playdiffusion", target, selection)
                self.assertEqual(len(marks), 2 if selection is None else 3)
                self.assertEqual(len(prompts), len(marks))
                self.assertIn("fresh", prompts[0].split())
                self.assertNotIn("cue37", prompts[-1].split())
                self.assert_covers(marks[-1], 37, 38)
                if selection:
                    self.assertIn("cue19 mara cue21", prompts[1])
                    self.assert_covers(marks[1], 20, 21)
        for selection in (None, (20, 21)):
            with self.subTest(f5_selection=selection), self.assertRaisesRegex(ValueError, "fixed-duration"):
                self.run_edit("f5-tts", target, selection)
            self.f5.assert_not_called()

    def test_selected_phrase_can_supply_the_source_interval_for_an_interior_insertion(self):
        target = self.words.copy()
        target.insert(20, "dear")
        for backend in ("playdiffusion", "f5-tts"):
            with self.subTest(backend=backend):
                (prompt,), (mark,) = self.run_edit(backend, target, (19, 21))
                self.assertIn("cue19 dear mara cue21", prompt)
                self.assert_covers(mark, 19, 21)

    def test_adjacent_selected_and_changed_words_keep_a_long_recorded_pause(self):
        gap_start = 21 * self.rate
        self.original = np.concatenate((self.original[:gap_start], np.zeros(20 * self.rate, dtype=np.int16),
                                        self.original[gap_start:]))
        sf.write(self.request.audio, self.original, self.rate)
        for word in self.times[21:]:
            word["start"] += 20
            word["end"] += 20
        self.request = self.request.model_copy(update={"input_word_times": self.times})
        for selected, changed in ((20, 21), (21, 20)):
            target = self.words.copy()
            target[changed] = "tomorrow"
            for backend, local in (("playdiffusion", True), ("f5-tts", True), ("playdiffusion", False)):
                with self.subTest(selected=selected, backend=backend, local=local):
                    _, marks = self.run_edit(backend, target, (selected, selected + 1), local=local)
                    self.assertEqual(len(marks), 2)
                    first, second = marks
                    self.assert_covers(first, 20, 21)
                    self.assert_covers(second, 21, 22)
                    self.assertLessEqual(first.input_end, 21)
                    self.assertGreaterEqual(second.input_start, 41)
                    # run_edit compares every PCM sample between local marks on
                    # the two timelines, including the full 20 seconds of silence.
                    if backend == "f5-tts":
                        self.assertEqual(sum(len(c.args[2]) for c in self.f5.call_args_list), 2)
                    elif not local:
                        calls = self.engine.mm.inpainter.generate.call_args_list
                        self.assertEqual(len(calls), 2)
                        # The mock speech tokenizer numbers the source frames.
                        # Every token of the pause must reach the vocoder intact.
                        tokens = self.engine.mm.vocoder.call_args.args[0][0]
                        gap = torch.arange(21 * self.engine.frame_rate, 41 * self.engine.frame_rate)
                        output_start, = torch.where(tokens == gap[0])[0].tolist()
                        torch.testing.assert_close(tokens[output_start:output_start + len(gap)], gap)
                        for call in calls:
                            self.assertLess(call.kwargs["code"].shape[-1], len(gap))
