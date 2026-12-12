import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
import torch

from playdiffusion import f5_inpainter as f5
from playdiffusion.edit_spans import EditSpan


def fixed(start, end):
    return EditSpan(start, end, start, end)


class F5InpainterTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "crop.wav"
        sf.write(self.path, np.full((8001, 2), [.02, .04]), 16_000, subtype="FLOAT")
        self.engine = Mock()
        self.engine.ema_model.sample.side_effect = lambda **kw: (
            torch.zeros((1, kw["duration"], 100)), None
        )
        self.engine.vocoder.decode.side_effect = lambda mel: torch.full(
            (1, (mel.shape[2] - 1) * 256), .5
        )
        self.load = self.enterContext(patch.object(f5, "_load_f5", return_value=self.engine))
        self.tokenize = Mock(side_effect=lambda texts: [list(t) for t in texts])
        self.enterContext(patch.dict(sys.modules, {
            "f5_tts.model.utils": SimpleNamespace(convert_char_to_pinyin=self.tokenize),
        }))

    def test_mask_matches_reported_spans_and_output_keeps_partial_final_hop(self):
        # 8001 frames at 16 kHz gives a non-integral number of 24 kHz hops.
        source_duration = 8001 / 16000
        text = "We're keeping the same word."
        rate, pcm, actual = f5.render_f5(self.path, text, [fixed(.012, .038),
                                                        fixed(.45, source_duration)], device="cpu")
        self.assertEqual((rate, len(pcm), pcm.dtype), (24000, round(source_duration * 24000), np.int16))
        self.assertEqual(actual, [fixed(1 / f5.F5_FRAME_RATE, 4 / f5.F5_FRAME_RATE),
                                  fixed(42 / f5.F5_FRAME_RATE, source_duration)])
        self.tokenize.assert_called_once_with([text])
        self.load.assert_called_once_with("cpu")
        kw = self.engine.ema_model.sample.call_args.kwargs
        self.assertEqual(kw["steps"], 32)
        self.assertEqual(kw["text"], [list(text)])
        mask = kw["edit_mask"].cpu().numpy()[0]
        self.assertEqual(kw["duration"], len(mask))
        self.assertEqual(kw["max_duration"], len(mask))
        self.assertEqual(kw["cond"].shape, (1, (len(mask) - 1) * 256))
        self.assertEqual(kw["cond"].device.type, "cpu")
        expected = np.ones(48, dtype=bool)
        expected[1:4] = False
        expected[42:] = False
        np.testing.assert_array_equal(mask, expected)
        # The decoder's constant 0.5 signal is scaled by the original RMS / 0.1.
        self.assertTrue(np.all(np.abs(pcm.astype(float) - (.5 * .03 / .1 * 32768)) < 2))

    def test_touching_grid_intervals_stay_separate(self):
        edge = 3 / f5.F5_FRAME_RATE
        requested = [fixed(0, edge), fixed(edge, 5 / f5.F5_FRAME_RATE)]
        keep, actual = f5._edit_mask(requested, 12 / f5.F5_FRAME_RATE, 12)
        self.assertEqual(actual, requested)
        np.testing.assert_array_equal(keep, [False] * 5 + [True] * 8)

    def test_rejects_bad_intervals_before_loading_model(self):
        for spans in ([], [fixed(0, 8001 / 16000)], [fixed(-.1, .2)], [fixed(.2, .2)],
                      [fixed(.04, float("nan"))], [fixed(.4, .6)], [fixed(.09, .12), fixed(.1, .2)],
                      [fixed(.09, .12), fixed(.1201, .2)], [EditSpan(.1, .2, .1, .3)]):
            with self.subTest(spans=spans), self.assertRaises(ValueError):
                f5.render_f5(self.path, "Word", spans)
        self.load.assert_not_called()

    def test_excerpt_above_positional_embedding_limit_is_rejected(self):
        sf.write(self.path, np.zeros(44 * 8000, dtype=np.float32), 8000)
        with self.assertRaisesRegex(ValueError, "43.68 seconds"):
            f5.render_f5(self.path, "Word", [fixed(.1, .2)])
        self.load.assert_not_called()

    def test_rejects_silent_reference_and_overlong_transcript(self):
        wave = np.zeros(24000)
        wave[4000:7500] = .2
        sf.write(self.path, wave, 24000)
        with self.assertRaisesRegex(ValueError, "audible"):
            f5.render_f5(self.path, "Short.", [fixed(.15, .35)])
        with self.assertRaisesRegex(ValueError, "transcript"):
            f5.render_f5(self.path, "Long" * 100, [fixed(.1, .2)])
        self.load.assert_not_called()

    def test_failed_sampling_clears_text_cache_for_the_next_request(self):
        self.engine.ema_model.sample.side_effect = RuntimeError("sampling failed")
        with self.assertRaisesRegex(RuntimeError, "sampling failed"):
            f5.render_f5(self.path, "Word", [fixed(.1, .2)], steps=4, device="cpu")
        self.engine.ema_model.transformer.clear_cache.assert_called_once_with()
        self.engine.vocoder.decode.assert_not_called()

    def test_incomplete_or_nonfinite_decoder_audio_is_reported(self):
        for bad in (torch.zeros(1, 10), torch.full((1, 24000), float("nan"))):
            with self.subTest(bad=bad.shape), self.assertRaisesRegex(RuntimeError, "vocoder"):
                self.engine.vocoder.decode.side_effect = None
                self.engine.vocoder.decode.return_value = bad
                f5.render_f5(self.path, "Word", [fixed(.1, .2)], device="cpu")
