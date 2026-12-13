import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
import syllables
import torch

from playdiffusion import InpaintInput, PlayDiffusion


class FullAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.engine = PlayDiffusion("cpu")

    def test_punctuation_and_missing_words_preserve_transcript_indices(self):
        words = ["Hello,", "DIDN’T", "Čech!", "Bob!"]
        timed = [dict(word=w, start=i * .5, end=(i + 1) * .5) for i, w in enumerate(words)]
        result = self.engine.handle_word_times(timed, "Hello, ... didn't Cech say Bob!")
        self.assertEqual([x.get("start") for x in result], [0, None, .5, 1, None, 1.5])
        self.assertEqual([x.get("end") for x in result], [.5, None, 1, 1.5, None, 2])
        self.assertEqual([x["word"] for x in timed], words)

    def test_invalid_times_do_not_produce_a_zero_or_nonfinite_ratio(self):
        for end in (None, 0, -.2, float("nan"), float("inf")):
            with self.subTest(end=end):
                times = [dict(word="Bob", start=0, end=end)]
                ratio = self.engine.calculate_audio_token_syllable_ratio(times)
                self.assertEqual(ratio, self.engine.default_audio_token_syllable_ratio)

    def render(self, **params):
        # Exercise the actual fallback, alignment, frame planner and assembly,
        # replacing only the learned components with deterministic stand-ins.
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        audio = root / "three_seconds.wav"
        sf.write(audio, np.zeros(48000), 16000)
        mm = self.engine.mm = Mock()
        mm.speech_tokenizer_sample_rate = 16000
        mm.speech_tokenizer.waveform_to_units.return_value = torch.arange(150)[None]
        mm.tokenizer.encode_normalized_to_tensor.return_value = torch.tensor([1])
        mm.inpainter.generate.side_effect = lambda **kwargs: kwargs["code"]
        mm.vocoder.output_frequency = 16000
        mm.vocoder.side_effect = lambda tokens, _: torch.zeros((1, tokens.numel() * 320))
        with patch("playdiffusion.inference.get_vocoder_embedding", return_value=torch.zeros(1)):
            (_, audio), (span,) = self.engine.inpaint_with_spans(InpaintInput(audio=str(audio), **params))
        return audio, span

    def test_full_render_keeps_timing_across_a_pause_with_punctuation(self):
        times = [dict(word="Hello,", start=.5, end=1), dict(word="Bob!", start=2, end=2.5)]
        _, span = self.render(input_text="Hello, Bob!", output_text="Hello, Jane!",
                              input_word_times=times, local_edit=False)
        # The leading half of the 1s pause and the preceding speech stay intact.
        self.assertEqual((span.input_start, span.input_end), (1.5, 3.0))
        self.assertGreater(span.output_end, span.output_start)

    def test_default_api_without_timestamps_generates_a_nonempty_replacement(self):
        text = "one new three"
        audio, span = self.render(input_text="one two three", output_text=text)
        budget = int(syllables.estimate(text) * self.engine.default_audio_token_syllable_ratio)
        self.assertEqual((span.input_start, span.input_end), (0, 3))
        self.assertEqual(span.output_end, budget / 50)
        self.assertEqual(len(audio), budget * 320)
