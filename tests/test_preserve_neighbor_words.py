import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
import torch

from playdiffusion import InpaintInput, PlayDiffusion
from playdiffusion.utils.audio_utils import Timer


class PreserveNeighborWordsTest(unittest.TestCase):
    rate = 16000
    hop = rate // 50

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "source.wav"
        # Relative ASR boundaries from the reported "thugging" -> "fawning" edit.
        words = "that I'm just going to start thugging all over you".split()
        # Subtracting the crop offset from the absolute ASR clock introduces
        # a tiny error on nominally exact 20 ms codec boundaries.
        bounds = [0, .21999999999999886, .4399999999999977, .5, .6400000000000148,
                  .7400000000000091, .960000000000008, 1.539999999999992,
                  1.6400000000000148, 1.9000000000000057, 2.1599999999999966]
        times = [dict(word=w, start=a, end=b) for w, a, b in zip(words, bounds, bounds[1:])]
        t = np.arange(round(bounds[-1] * self.rate)) / self.rate
        voice = 0.06 * np.sin(2 * np.pi * 200 * t)
        # A stereo fricative in "start" is absent from the model's mono render.
        fricative = 0.15 * np.sin(2 * np.pi * 5100 * t) * ((t >= .74) & (t < .82))
        self.source = np.rint(32768 * np.stack((voice + fricative, voice - fricative), axis=1)).astype(np.int16)
        sf.write(path, self.source, self.rate)
        self.request = InpaintInput(
            audio=str(path), input_text=" ".join(words),
            output_text=" ".join(words).replace("thugging", "fawning"),
            input_word_times=times, audio_token_syllable_ratio=10,
        )

        # Exercise both planners, token assembly and the PCM mixer through
        # the public entry point. Only the neural components are substitutes.
        engine = self.engine = PlayDiffusion.__new__(PlayDiffusion)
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
            lambda wav: torch.arange(wav.numel() // self.hop).unsqueeze(0)
        )
        engine.mm.tokenizer.encode_normalized_to_tensor.return_value = torch.tensor([1])
        engine.mm.inpainter.generate.side_effect = lambda **kwargs: kwargs["code"]
        engine.mm.vocoder.output_frequency = self.rate
        engine.mm.vocoder.side_effect = self.vocode
        engine.do_inpaint = Mock(wraps=engine.do_inpaint)
        embedding = patch("playdiffusion.inference.get_vocoder_embedding", return_value=torch.zeros(1))
        embedding.start()
        self.addCleanup(embedding.stop)

    def vocode(self, tokens, embedding):
        t = torch.arange(tokens.shape[-1] * self.hop) / self.rate
        return (0.09 * torch.sin(2 * np.pi * 200 * t)).unsqueeze(0)

    def render(self, **overrides):
        self.engine.do_inpaint.reset_mock()
        request = self.request.model_copy(update=overrides)
        (_, output), marks = self.engine.inpaint_with_spans(request)
        self.engine.do_inpaint.assert_called_once()
        chunks = self.engine.do_inpaint.call_args.args[0]
        intervals = [(c.start_frame, c.end_frame) for c in chunks]
        return intervals, output, marks

    def test_default_preserves_start_fricative_and_uses_neighbors_for_conditioning(self):
        intervals, output, (mark,) = self.render()
        self.assertEqual(intervals, [(48, 77)])
        self.engine.mm.tokenizer.encode_normalized_to_tensor.assert_called_once_with(self.request.output_text)
        call = self.engine.mm.inpainter.generate.call_args.kwargs
        self.assertEqual(call["code"][0, :call["start_frame"]].tolist(), list(range(48)))
        self.assertEqual(call["code"][0, call["end_frame"]:].tolist(), list(range(77, 108)))
        self.assertAlmostEqual(mark.input_start, .90)
        self.assertAlmostEqual(mark.input_end, 1.60)
        start = round(mark.input_start * self.rate)
        end = round(mark.input_end * self.rate)
        np.testing.assert_array_equal(output[:start], self.source[:start])
        np.testing.assert_array_equal(output[round(mark.output_end * self.rate):], self.source[end:])
        fricative = slice(round(.74 * self.rate), round(.82 * self.rate))
        self.assertGreater(self.source[fricative, 0].std(), 2000)
        np.testing.assert_array_equal(output[fricative], self.source[fricative])

    def test_two_nearby_words_share_one_render_with_original_speech_between_them(self):
        edited = self.request.output_text.replace("going", "trying")
        intervals, output, (first, second) = self.render(output_text=edited)
        self.assertEqual(intervals, [(25, 32), (48, 77)])
        self.assertLess(first.input_end, second.input_start)
        a, b = [round(x * self.rate) for x in (first.input_end, second.input_start)]
        c, d = [round(x * self.rate) for x in (first.output_end, second.output_start)]
        self.assertNotEqual(a, c)
        np.testing.assert_array_equal(output[c:d], self.source[a:b])

    def test_opt_out_full_recording_and_unreliable_timestamps_use_buffered_planner(self):
        overlapping = [dict(word) for word in self.request.input_word_times]
        overlapping[0]["end"] = .24
        for overrides in ({"preserve_neighbor_words": False}, {"local_edit": False},
                          {"input_word_times": overlapping}):
            with self.subTest(overrides=overrides):
                intervals, _, _ = self.render(**overrides)
                self.assertEqual(intervals, [(37, 82)])

    def test_insert_delete_and_multiword_substitutions_keep_their_word_buffers(self):
        for old, new, expected in (
            ("thugging", "really thugging", [(37, 76)]),
            ("thugging ", "", [(37, 82)]),
            ("thugging all", "chasing everyone", [(37, 95)]),
        ):
            with self.subTest(new=new):
                intervals, _, _ = self.render(output_text=self.request.input_text.replace(old, new))
                self.assertEqual(intervals, expected)

    def test_mask_covers_partial_tokens_at_each_word_boundary(self):
        times = [dict(word) for word in self.request.input_word_times]
        times[5]["end"] = times[6]["start"] = .969
        times[6]["end"] = times[7]["start"] = 1.545
        intervals, _, _ = self.render(input_word_times=times)
        self.assertEqual(intervals, [(48, 78)])

    def test_two_replacements_sharing_a_token_render_the_intervening_word_once(self):
        # "to" occupies only part of one 20 ms token, so both adjacent
        # replacements need that same token to cover their source words.
        times = [dict(word) for word in self.request.input_word_times]
        times[3]["end"] = times[4]["start"] = .647
        times[4]["end"] = times[5]["start"] = .653
        edited = self.request.input_text.replace("going to start", "trying to begin")
        intervals, _, (mark,) = self.render(input_word_times=times, output_text=edited)
        self.assertEqual(intervals, [(25, 48)])
        self.assertAlmostEqual(mark.input_start, .44)
        self.assertAlmostEqual(mark.input_end, 1.02)
        self.engine.mm.tokenizer.encode_normalized_to_tensor.assert_called_once_with(edited)

    def test_sub_token_word_uses_the_buffered_planner(self):
        short = [dict(word) for word in self.request.input_word_times]
        short[6]["end"] = .97
        buffered, _, _ = self.render(input_word_times=short, preserve_neighbor_words=False)
        intervals, _, _ = self.render(input_word_times=short)
        self.assertEqual(intervals, buffered)
        self.assertLess(intervals[0][0], 48)


if __name__ == "__main__":
    unittest.main()
