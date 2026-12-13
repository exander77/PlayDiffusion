import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import jiwer
import numpy as np
import soundfile as sf
import torch
from pydantic import ValidationError

from playdiffusion import InpaintInput, PlayDiffusion
from playdiffusion.edit_spans import SelectedWordEdit, preview_edits, selected_word_ranges, word_edits


class MultipleRangeTests(unittest.TestCase):
    source = "go red go blue go green go white go"

    def request(self, ranges, target=None, **options):
        return InpaintInput(audio="unused.wav", input_text=self.source, output_text=target or self.source,
                            regenerate_word_ranges=ranges, **options)

    @staticmethod
    def indices(edits):
        return [(e.ref_start_idx, e.ref_end_idx, e.hyp_start_idx, e.hyp_end_idx, isinstance(e, SelectedWordEdit))
                for e in edits]

    def test_merge_duplicates_overlaps_and_adjacent_ranges_with_legacy_selection(self):
        request = self.request([[8, 9], [3, 5], [2, 4], [8, 9], [0, 1]], regenerate_word_range=(1, 2))
        self.assertEqual(selected_word_ranges(request), [(0, 5), (8, 9)])
        self.assertEqual(request.regenerate_word_ranges[0], (8, 9))
        self.assertFalse(self.request([]).has_word_selection)

    def test_invalid_second_range_rejects_the_whole_selection(self):
        for invalid in [(0, True), ("2", 3), (2, 3.0), (1,), (1, 2, 3)]:
            with self.subTest(invalid=invalid), self.assertRaises(ValidationError):
                self.request([(0, 1), invalid])
        for invalid in [(-1, 1), (2, 2), (4, 3), (8, 10)]:
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "word range"):
                selected_word_ranges(self.request([(0, 1), invalid]))

    def test_two_occurrences_in_same_equal_chunk_and_later_phrase_follow_length_changes(self):
        request = self.request([(6, 8), (2, 3), (4, 5)], "go bright red go blue go go white go")
        alignment = jiwer.process_words(self.source, request.output_text)
        # The inserted word shifts the target indices of the first two
        # selections. The removed word is adjacent to the final two ranges.
        self.assertEqual(self.indices(preview_edits(alignment, request.regenerate_word_ranges)), [
            (1, 1, 1, 2, False), (2, 3, 3, 4, True), (4, 5, 5, 6, True),
            (5, 6, 6, 6, False), (6, 8, 6, 8, True),
        ])
        self.assertEqual(self.indices(word_edits(request, alignment, [])), [
            (1, 1, 1, 2, False), (2, 3, 3, 4, True), (4, 8, 5, 8, True),
        ])
        with self.assertRaisesRegex(ValueError, "fixed-duration"):
            word_edits(request, alignment, [], fixed_duration=True)

    def test_preview_keeps_adjacent_rows_and_combines_overlapping_selections_across_a_change(self):
        request = self.request([(4, 5), (2, 4), (0, 1), (1, 3)], "go red faster now blue go tan go white go")
        alignment = jiwer.process_words(self.source, request.output_text)
        self.assertEqual(self.indices(preview_edits(alignment, request.regenerate_word_ranges)), [
            (0, 1, 0, 1, True), (1, 4, 1, 5, True), (4, 5, 5, 6, True), (5, 6, 6, 7, False),
        ])
        self.assertEqual(self.indices(word_edits(request, alignment, [], fixed_duration=True)), [
            (0, 6, 0, 7, True),
        ])

    def test_separate_words_across_a_long_pause_stay_separate(self):
        times = [dict(word=w, start=i + .1, end=i + .8) for i, w in enumerate(self.source.split())]
        for word in times[3:]:
            word["start"] += 10
            word["end"] += 10
        request = self.request([(3, 4), (2, 3)], input_word_times=times)
        self.assertEqual(selected_word_ranges(request), [(2, 3), (3, 4)])
        alignment = jiwer.process_words(self.source, self.source)
        self.assertEqual(self.indices(word_edits(request, alignment, times)), [
            (2, 3, 2, 3, True), (3, 4, 3, 4, True),
        ])
        self.assertEqual(self.indices(word_edits(self.request([(2, 4)]), alignment, times)), [
            (2, 4, 2, 4, True),
        ])

    def test_full_recording_renders_only_requested_occurrences_and_text_change(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "recording.wav"
        sf.write(path, np.zeros(9 * 16000), 16000)
        engine = PlayDiffusion("cpu")
        mm = engine.mm = Mock()
        mm.speech_tokenizer_sample_rate = 16000
        mm.speech_tokenizer.waveform_to_units.return_value = torch.arange(450)[None]
        mm.tokenizer.encode_normalized_to_tensor.return_value = torch.tensor([1])
        mm.inpainter.generate.side_effect = lambda **kwargs: kwargs["code"]
        mm.vocoder.output_frequency = 16000
        mm.vocoder.side_effect = lambda tokens, _: torch.zeros((1, tokens.numel() * 320))
        self.enterContext(patch("playdiffusion.inference.get_vocoder_embedding", return_value=torch.zeros(1)))
        request = self.request([(8, 9), (0, 1), (2, 4)], self.source.replace("green", "gold"), local_edit=False)
        request.audio = str(path)
        with self.assertRaisesRegex(ValueError, "timestamps"):
            engine.inpaint(request)
        mm.speech_tokenizer.waveform_to_units.assert_not_called()
        request.input_word_times = [dict(word=w, start=i + .1, end=i + .8) for i, w in enumerate(self.source.split())]
        _, marks = engine.inpaint_with_spans(request)
        self.assertEqual([(m.input_start, m.input_end) for m in marks], [
            (.1, .8), (2.1, 3.8), (5.1, 5.8), (8.1, 8.8),
        ])
