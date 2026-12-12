import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from playdiffusion import qwen_asr_backend as backend
from playdiffusion.local_inpaint import _aligned_times


def result(text, *timings):
    return SimpleNamespace(text=text, time_stamps=[
        SimpleNamespace(text=word, start_time=start, end_time=end) for word, start, end in timings
    ])


class QwenAsrTests(unittest.TestCase):
    def test_punctuation_and_compounds_retain_editable_word_boundaries(self):
        decoded = result("Don’t drop hippo-griffs — again!", ("Dont", 0, .48), ("drop", .48, .8),
                         ("hippogriffs", .8, 1.36), ("again", 1.36, 1.68))
        text, words = backend._aligned_words(decoded, 10, 1.64)
        self.assertEqual(text, "Don’t drop hippo-griffs— again!")
        self.assertEqual([w["word"] for w in words], ["don't", "drop", "hippo-griffs--", "again"])
        self.assertTrue(_aligned_times(text.split(), words, 12))
        self.assertEqual(words[-1]["end"], 11.64)

    def test_missing_and_invalid_intervals_do_not_become_guessed_timings(self):
        for bad in [result("word"),
                    result("word", ("other", .1, .2)),
                    result("word", ("word", .3, .2)),
                    result("word", ("word", .2, float("nan"))),
                    result("word", ("word", -.1, .2)),
                    result("word", ("word", .2, 2.0)),
                    result("word two", ("word", .1, .3), ("two", .2, .6))]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                backend._aligned_words(bad, 0.0, 1.0)
        self.assertEqual(backend._aligned_words(result(""), 0.0, 1.0), ("", []))

    def test_acoustic_refinement_for_a_word_shorter_than_an_aligner_tick(self):
        primary = result("Going to start.", ("going", 1.04, 1.12), ("to", 1.12, 1.12), ("start", 1.12, 1.44))
        shifted = result(primary.text, ("going", 1.04, 1.12), ("to", 1.12, 1.20), ("start", 1.20, 1.52))
        aligner = Mock()
        aligner.align.return_value = [shifted.time_stamps]
        audio = np.ones(32000, dtype=np.float32)
        text, words = backend._aligned_words(primary, 10, 2, chunk=audio, aligner=aligner)
        kwargs = aligner.align.call_args.kwargs
        self.assertEqual(kwargs["language"], "English")
        self.assertEqual(kwargs["text"], primary.text)
        self.assertEqual(kwargs["audio"][1], 16000)
        np.testing.assert_array_equal(kwargs["audio"][0], np.pad(audio, (640, 0)))
        np.testing.assert_allclose([(w["start"], w["end"]) for w in words],
                                   [(11.04, 11.08), (11.08, 11.16), (11.16, 11.44)])
        self.assertTrue(_aligned_times(text.split(), words, 12))

    def test_unresolved_ties_use_only_half_a_tick_and_keep_neighbors_positive(self):
        for label, measured, expected in [
                ("two words at the beginning", [(0, 0), (0, 0), (0, .24)],
                 [(0, .02), (.02, .04), (.04, .24)]),
                ("a word at the end", [(0, .24), (.24, .24)], [(0, .20), (.20, .24)]),
                ("two words in an available gap", [(0, .08), (.16, .16), (.16, .16), (.24, .48)],
                 [(0, .08), (.12, .16), (.16, .20), (.24, .48)])]:
            with self.subTest(label=label):
                surfaces = [f"word{i}" for i in range(len(measured))]
                primary = result(" ".join(surfaces), *[(word, *t) for word, t in zip(surfaces, measured)])
                text, words = backend._aligned_words(primary, 0, measured[-1][1])
                np.testing.assert_allclose([(w["start"], w["end"]) for w in words], expected)
                self.assertTrue(_aligned_times(text.split(), words, measured[-1][1]))
        unsupported = result("one two three four five", *[(w, .16, .16) for w in "one two three four five".split()])
        with self.assertRaisesRegex(ValueError, "could not resolve"):
            backend._aligned_words(unsupported, 0, 1)

    def test_silence_requires_no_model_load(self):
        loader = Mock(return_value=np.zeros(16000, dtype=np.float32))
        with patch.dict(sys.modules, {"whisper": SimpleNamespace(load_audio=loader)}), \
                patch.object(backend, "_load_model") as load:
            self.assertEqual(backend.transcribe_qwen("silent.wav"), ("", []))
            load.assert_not_called()

    def test_multiple_chunks_and_long_silence_preserve_original_times(self):
        rate = 16000
        audio = np.ones(12 * rate, dtype=np.float32)
        model = Mock()
        model.transcribe.side_effect = [
            [result("Just", ("Just", .08, .5))],
            [result("wait.", ("wait", 0, .64))],
            [result("Potter?", ("Potter", .16, .64))],
        ]
        split = Mock(side_effect=[
            [(audio[:rate], 0), (audio[:rate], 1)],
            [(audio[:rate], 0)],
        ])
        modules = {"whisper": SimpleNamespace(load_audio=Mock(return_value=audio)),
                   "qwen_asr.inference.utils": SimpleNamespace(split_audio_into_chunks=split)}
        with patch.dict(sys.modules, modules), \
                patch.object(backend, "_recovery_speech_intervals", return_value=[(.5, 2.5), (10, 11)]), \
                patch.object(backend, "_load_model", return_value=model) as load:
            text, words = backend.transcribe_qwen("dialogue.wav")
        self.assertEqual(text, "Just wait. Potter?")
        self.assertEqual([(round(w["start"], 2), round(w["end"], 2)) for w in words],
                         [(.58, 1.0), (1.5, 2.14), (10.16, 10.64)])
        self.assertTrue(_aligned_times(text.split(), words, 12))
        load.assert_called_once_with()
        model.forced_aligner.align.assert_not_called()
        self.assertEqual(model.transcribe.call_count, 3)
        for call in model.transcribe.call_args_list:
            self.assertEqual(call.kwargs["audio"][1], rate)
            self.assertEqual(call.kwargs["language"], "English")
            self.assertIs(call.kwargs["return_time_stamps"], True)


if __name__ == "__main__":
    unittest.main()
