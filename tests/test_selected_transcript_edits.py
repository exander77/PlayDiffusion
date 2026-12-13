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

    def test_speaker_context_limits_audio_and_text_for_each_edit(self):
        # A step at every second makes a one-word error in the actual crop
        # visible even when the underlying tone is periodic.
        self.original += np.repeat(np.arange(len(self.words), dtype=np.int16), self.rate)
        sf.write(self.request.audio, self.original, self.rate)
        crops = []

        def capture(path, *_):
            # Context files are normalized float WAVs. Compare in PCM16 units.
            crops.append(sf.read(path)[0] * 32768)
            return torch.zeros(1)

        def f5(path, *args, **kwargs):
            capture(path)
            return self.render_f5(path, *args, **kwargs)

        self.enterContext(patch("playdiffusion.inference.get_vocoder_embedding", side_effect=capture))
        self.f5.side_effect = f5
        target = self.words.copy()
        target[23] = "hello"
        for backend in ("playdiffusion", "f5-tts"):
            for side in ("before", "after"):
                with self.subTest(backend=backend, side=side):
                    crops.clear()
                    self.request = self.request.model_copy(update={"reference_context": side, "keep_video_sync": True})
                    prompts, marks = self.run_edit(backend, target, (20, 21))
                    self.assertEqual(len(crops), 2)
                    self.assertEqual(len(marks), 2)
                    for i, crop, prompt, mark in zip((20, 23), crops, prompts, marks):
                        self.assertEqual((mark.input_start, mark.input_end), (mark.output_start, mark.output_end))
                        self.assert_covers(mark, i, i + 1)
                        if side == "after":
                            start = round(self.times[i]["start"] * self.rate)
                            np.testing.assert_array_equal(crop, self.original[start:start + len(crop)])
                            self.assertNotIn(self.words[i - 1], prompt.split())
                            self.assertIn(self.words[i + 1], prompt.split())
                        else:
                            end = round(self.times[i]["end"] * self.rate)
                            np.testing.assert_array_equal(crop, self.original[end - len(crop):end])
                            self.assertIn(self.words[i - 1], prompt.split())
                            self.assertNotIn(self.words[i + 1], prompt.split())

    def test_directional_phrase_and_insertion_use_original_word_indices(self):
        for side in ("before", "after"):
            with self.subTest(side=side):
                self.request = self.request.model_copy(update={"reference_context": side})
                target = self.words.copy()
                target[20:21] = ["two", "words"]
                (prompt,), (mark,) = self.run_edit("playdiffusion", target)
                self.assertIn("two words", prompt)
                self.assert_covers(mark, 20, 21)
                target = self.words.copy()
                target.insert(0 if side == "after" else len(target), "extra")
                (prompt,), _ = self.run_edit("playdiffusion", target)
                self.assertIn("extra", prompt)

    def test_directional_edits_require_usable_reference_on_requested_side(self):
        for backend in ("playdiffusion", "f5-tts"):
            for side, index in (("after", len(self.words) - 1), ("before", 0)):
                self.request = self.request.model_copy(update={"reference_context": side})
                with self.subTest(backend=backend, side=side), self.assertRaisesRegex(ValueError, "Both sides"):
                    self.run_edit(backend, self.words, (index, index + 1))
        target = self.words.copy()
        target[20] = "another"
        with self.assertRaisesRegex(ValueError, "timestamps"):
            self.engine.inpaint(self.request.model_copy(update={"output_text": " ".join(target), "input_word_times": []}))
        with self.assertRaisesRegex(ValueError, "local editing"):
            self.engine.inpaint(self.request.model_copy(update={"output_text": " ".join(target), "local_edit": False}))
        silent = self.original.copy()
        silent[:20 * self.rate] = 0
        sf.write(self.request.audio, silent, self.rate)
        with self.assertRaisesRegex(ValueError, "audible reference"):
            self.run_edit("playdiffusion", target)
        self.engine.mm.inpainter.generate.assert_not_called()
        self.f5.assert_not_called()

    def test_insertion_does_not_reuse_the_following_edits_leading_pause(self):
        target = self.words.copy()
        target[21] = "tomorrow"
        target.insert(20, "dear")
        self.request = self.request.model_copy(update={
            "reference_context": "before", "keep_video_sync": True, "preserve_neighbor_words": False,
        })
        prompts, (first, second) = self.run_edit("playdiffusion", target)
        self.assertIn("dear", prompts[0].split())
        self.assertIn("tomorrow", prompts[1].split())
        self.assertLessEqual(first.input_end, second.input_start)

    def test_dense_native_edits_keep_crops_short_and_preserve_untouched_audio(self):
        target = self.words.copy()
        changed = list(range(3, 46, 4))
        for index in changed:
            target[index] = f"new{index}"
        for sync in (True, False):
            with self.subTest(sync=sync):
                self.request = self.request.model_copy(update={"keep_video_sync": sync})
                prompts, marks = self.run_edit("playdiffusion", target)
                crops = self.engine.mm.speech_tokenizer.waveform_to_units.call_args_list
                self.assertGreater(len(crops), 1)
                self.assertLessEqual(max(c.args[0].numel() for c in crops), 16 * self.rate)
                self.assertEqual(len(marks), len(changed))
                for index, prompt, mark in zip(changed, prompts, marks, strict=True):
                    self.assertIn(target[index], prompt.split())
                    self.assert_covers(mark, index, index + 1)
                    if sync:
                        self.assertEqual((mark.input_start, mark.input_end), (mark.output_start, mark.output_end))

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
