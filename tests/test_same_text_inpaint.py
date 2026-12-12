import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
import torch
from unidecode import unidecode

from playdiffusion import InpaintInput, PlayDiffusion
from playdiffusion.utils.audio_utils import Timer


class SameTextInpaintTests(unittest.TestCase):
    rate = 16000
    hop = 320

    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = self.directory / "recording.wav"
        self.words = "a step to the gate and back home".split() * 7
        for i in (5, 37, 40):
            self.words[i] = "café"
        self.words[36] = "I’m"
        self.words[38] = "again!"
        times = []
        for i, word in enumerate(self.words):
            at = i * .5 + (100 if i >= 30 else 0)
            times.append(dict(word=unidecode(word).rstrip("!").lower(), start=at + .081, end=at + .371))
        # A two-minute recording with the same word on both sides of a long pause
        # and a second occurrence inside the selected word's local context.
        self.original_hop = .1 * np.sin(2 * np.pi * 200 * np.arange(self.hop) / self.rate)
        self.new_hop = .1 * np.sin(2 * np.pi * 900 * np.arange(self.hop) / self.rate)
        self.original = np.tile(np.rint(self.original_hop * 32768).astype(np.int16), 6400)
        self.original[15 * self.rate:115 * self.rate] = 0
        sf.write(path, self.original, self.rate)
        self.request = InpaintInput(audio=str(path), input_text=" ".join(self.words),
                                    output_text=" ".join(self.words), input_word_times=times,
                                    audio_token_syllable_ratio=10)

        # Keep the actual local and native planners, token assembly, and mixer.
        # The stand-in codec gives each source frame a recognizable sequence number.
        self.engine = engine = PlayDiffusion.__new__(PlayDiffusion)
        engine.frame_rate = 50
        engine.dynamic_word_buffer = 1
        engine.static_word_buffer = 5
        engine.break_spacing_time = .5
        engine.max_audio_frames = 750
        engine.device = torch.device("cpu")
        engine.timer = Timer()
        engine.mm = Mock()
        engine.mm.speech_tokenizer_sample_rate = self.rate
        engine.mm.speech_tokenizer.waveform_to_units.side_effect = (
            lambda audio: torch.arange(audio.numel() // self.hop).unsqueeze(0)
        )
        engine.mm.tokenizer.encode_normalized_to_tensor.side_effect = lambda text: torch.tensor(list(map(ord, text)))
        self.generate = engine.mm.inpainter.generate
        self.generate.side_effect = lambda **kwargs: kwargs["code"].masked_fill(kwargs["code"] == 8857, -1)
        engine.mm.vocoder.output_frequency = self.rate
        engine.mm.vocoder.side_effect = self.vocode
        self.enterContext(patch("playdiffusion.inference.get_vocoder_embedding", return_value=torch.zeros(1)))
        self.enterContext(patch.dict(os.environ, PLAYDIFFUSION_DIAGNOSTICS_DIR=str(self.directory / "captures")))

    def vocode(self, tokens, embedding):
        frames = np.where(tokens.numpy().reshape(-1, 1) == -1, self.new_hop, self.original_hop)
        return torch.from_numpy(frames.astype(np.float32).reshape(1, -1))

    def source_mask_frames(self):
        # Infer which source frames were removed from the tokens *actually passed
        # to generate*. This catches a silent no-op and selection of the wrong word.
        self.generate.assert_called_once()
        args = self.generate.call_args.kwargs
        code = args["code"][0]
        start, stop = args["start_frame"], args["end_frame"]
        self.assertGreater(start, 0)
        self.assertLess(stop, len(code))
        self.assertGreater(stop, start)
        self.assertTrue(torch.all(code[start:stop] == 8857))
        prompt = "".join(map(chr, args["text_tokens"].tolist()))
        self.assertIn(prompt, unidecode(self.request.input_text))
        self.assertIn("I'm cafe again!", prompt)
        return int(code[start - 1]) + 1, int(code[stop])

    def test_local_regenerates_only_the_selected_occurrence_and_records_global_indices(self):
        request = self.request.model_copy(update={
            "regenerate_word_range": (37, 38), "audio_diagnostics": True,
            "output_text": "  ".join(self.words),
        })
        (rate, output), (mark,) = self.engine.inpaint_with_spans(request)
        self.assertEqual(rate, self.rate)
        report_path, = self.directory.glob("captures/*/edit-*/levels.json")
        report = json.loads(report_path.read_text())
        self.assertEqual(report["requested_words_in_recording"], {"start_index": 37, "end_index_exclusive": 38})
        origin = report["input_excerpt_in_recording"]["start_seconds"]
        encoded = self.engine.mm.speech_tokenizer.waveform_to_units.call_args.args[0]
        self.assertLess(encoded.numel() / rate, 10)
        self.assertGreater(origin, 100)
        target = request.input_word_times[37]
        first, stop = self.source_mask_frames()
        self.assertEqual(first, math.floor((target["start"] - origin) * 50))
        self.assertEqual(stop, math.ceil((target["end"] - origin) * 50))
        self.assertLessEqual(mark.input_start, target["start"])
        self.assertGreaterEqual(mark.input_end, target["end"])
        self.assertGreater(mark.input_start, request.input_word_times[36]["end"])
        self.assertLess(mark.input_end, request.input_word_times[38]["start"])
        a, b = [round(t * rate) for t in (mark.input_start, mark.input_end)]
        c, d = [round(t * rate) for t in (mark.output_start, mark.output_end)]
        np.testing.assert_array_equal(output[:c], self.original[:a])
        np.testing.assert_array_equal(output[d:], self.original[b:])
        self.assertFalse(np.array_equal(output[c:d][:self.hop * 4], self.original[a:b][:self.hop * 4]))

    def test_local_and_full_recording_phrase_masks_obey_neighbor_setting(self):
        for local in (True, False):
            for preserve in (True, False):
                with self.subTest(local=local, preserve=preserve):
                    self.generate.reset_mock()
                    request = self.request.model_copy(update={
                        "regenerate_word_range": (37, 39), "local_edit": local,
                        "preserve_neighbor_words": preserve, "audio_diagnostics": local,
                    })
                    _, (mark,) = self.engine.inpaint_with_spans(request)
                    start_frame, end_frame = self.source_mask_frames()
                    if local:
                        captures = sorted(self.directory.glob("captures/*/edit-*/levels.json"))
                        origin = json.loads(captures[-1].read_text())["input_excerpt_in_recording"]["start_seconds"]
                    else:
                        origin = 0
                        audio = self.engine.mm.speech_tokenizer.waveform_to_units.call_args.args[0]
                        self.assertEqual(audio.numel(), len(self.original))
                        self.assertEqual((mark.input_start, mark.input_end), (start_frame / 50, end_frame / 50))
                    a, b = (37, 38) if preserve else (36, 39)
                    start = request.input_word_times[a]["start"]
                    end = request.input_word_times[b]["end"]
                    if preserve:
                        self.assertEqual(start_frame, math.floor((start - origin) * 50))
                        self.assertEqual(end_frame, math.ceil((end - origin) * 50))
                    else:
                        self.assertAlmostEqual(origin + start_frame / 50, start, delta=.02)
                        self.assertAlmostEqual(origin + end_frame / 50, end, delta=.02)

    def test_normalized_equal_transcripts_without_selection_leave_local_pcm_untouched(self):
        request = self.request.model_copy(update={"output_text": unidecode(self.request.input_text)})
        (_, output), marks = self.engine.inpaint_with_spans(request)
        self.generate.assert_not_called()
        self.engine.mm.speech_tokenizer.waveform_to_units.assert_not_called()
        np.testing.assert_array_equal(output, self.original)
        self.assertEqual(marks, [])

    def test_explicit_ranges_reject_invalid_bounds_and_unreliable_timestamps(self):
        times = [dict(word) for word in self.request.input_word_times]
        times[37]["word"] = "other"
        for local in (True, False):
            for settings in ({"regenerate_word_range": (2, 2)}, {"regenerate_word_range": (-1, 1)},
                             {"regenerate_word_range": (37, 57)}, {"input_word_times": []},
                             {"input_word_times": times}):
                with self.subTest(local=local, settings=list(settings)), self.assertRaises(ValueError):
                    self.engine.inpaint(self.request.model_copy(update={
                        "local_edit": local, "regenerate_word_range": (37, 38), **settings,
                    }))
        self.generate.assert_not_called()
