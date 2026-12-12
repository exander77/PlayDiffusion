import unittest
from unittest.mock import Mock

import torch

from playdiffusion import InpaintInput, PlayDiffusion
from playdiffusion.edit_spans import EditSpan
from playdiffusion.inference import InpainterChunk


class InpaintTokenBoundariesTest(unittest.TestCase):
    def test_insertion_and_replacement_use_half_open_source_intervals(self):
        engine = PlayDiffusion.__new__(PlayDiffusion)
        engine.device = torch.device("cpu")
        engine.frame_rate = 50
        engine.mm = Mock()
        engine.mm.tokenizer.decode_tokens_tensor.return_value = "change"
        engine.mm.inpainter.generate.side_effect = lambda **kwargs: kwargs["code"]
        request = InpaintInput(audio="unused", input_text="old", output_text="new")

        # Insert two tokens at frame 2, then replace frames [5, 7) with one.
        original = torch.arange(10, dtype=torch.int32).unsqueeze(0)
        text_tokens = torch.tensor([1])
        edits = [InpainterChunk(2, 2, 2, 1, 4, text_tokens),
                 InpainterChunk(5, 7, 1, 3, 9, text_tokens)]
        spans = []
        result = engine.do_inpaint(edits, original, request, spans)
        self.assertEqual(result.tolist(), [[0, 1, 8857, 8857, 2, 3, 4, 8857, 7, 8, 9]])
        self.assertEqual(spans, [EditSpan(2/50, 2/50, 2/50, 4/50),
                                 EditSpan(5/50, 7/50, 7/50, 8/50)])
