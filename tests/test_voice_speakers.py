import unittest
from unittest.mock import patch

import numpy as np

from playdiffusion.voice_speakers import UNCERTAIN, detect_speakers, speaker_selection


def recording(*durations):
    return {"source": "conversation.wav", "sentences": {
        f"line-{i}": (f"Line {i}", (i * 3, i * 3 + duration))
        for i, duration in enumerate(durations)
    }}


class SpeakerDetectionTests(unittest.TestCase):
    def setUp(self):
        self.embed = self.enterContext(patch("playdiffusion.speaker_embeddings.embed_sentences"))

    def test_returning_speakers_and_unusable_lines_keep_original_order(self):
        index = recording(2, 1, 2, 2, 2, .8, 2)
        self.embed.return_value = [[0, 0, 1], [0, 0, 0], [1, 0, 0], [0, .1, .9],
                                   [np.nan, 0, 0], [.8, -.1, .1], [0, 1, 0]]
        labels = detect_speakers(index)
        self.embed.assert_called_once_with("conversation.wav", [
            (0, 2), (3, 4), (6, 8), (9, 11), (12, 14), (15, 15.8), (18, 20),
        ])
        self.assertEqual(list(labels), list(index["sentences"]))
        self.assertEqual(list(labels.values()), ["Speaker 1", UNCERTAIN, "Speaker 2", "Speaker 1",
                                                 UNCERTAIN, "Speaker 2", "Speaker 3"])

    def test_short_isolated_line_is_uncertain_but_repeated_voice_can_match(self):
        index = recording(.7, .9, .8, .9)
        self.embed.return_value = [[0, 0, 1], [1, 0, 0], [0, 1, 0], [0, .95, .04]]
        self.assertEqual(list(detect_speakers(index).values()),
                         [UNCERTAIN, UNCERTAIN, "Speaker 1", "Speaker 1"])

    def test_short_reply_requires_a_clear_match_to_longer_lines(self):
        index = recording(.8, 2, 2, .8, .9)
        self.embed.return_value = [[0, 1, 0], [1, 0, 0], [0, 1, 0], [.7, .72, 0], [0, 0, 1]]
        for count in (0, 2):
            with self.subTest(count=count):
                self.assertEqual(list(detect_speakers(index, count).values()),
                                 ["Speaker 1", "Speaker 2", "Speaker 1", UNCERTAIN, UNCERTAIN])

    def test_expected_speaker_count_and_unusable_sentences(self):
        index = recording(2, 2, 2, 2)
        self.embed.return_value = [[1, 0], [0, 0], [.5, .86], [1, .1]]
        self.assertEqual(list(detect_speakers(index, 2.0).values()),
                         ["Speaker 1", UNCERTAIN, "Speaker 2", "Speaker 1"])
        self.assertEqual(list(detect_speakers(index, 1).values()), ["Speaker 1", UNCERTAIN, "Speaker 1", "Speaker 1"])
        with self.assertRaisesRegex(ValueError, "usable speech"):
            detect_speakers(index, 4)

    def test_no_valid_embeddings_and_single_sentence(self):
        self.embed.return_value = np.zeros((2, 256))
        self.assertEqual(set(detect_speakers(recording(2, 2)).values()), {UNCERTAIN})
        self.embed.return_value = [[1, 0]]
        self.assertEqual(detect_speakers(recording(2)), {"line-0": "Speaker 1"})

    def test_bad_request_does_not_load_model(self):
        for count in [-1, 1.5, True, None, "two", float("nan"), float("inf"), 4, 10**1000]:
            with self.subTest(count=count), self.assertRaises(ValueError):
                detect_speakers(recording(2, 2, 2), count)
        with self.assertRaises(ValueError):
            detect_speakers(None)
        self.embed.assert_not_called()

    def test_wrong_number_of_sentence_vectors_cannot_shift_labels(self):
        self.embed.return_value = np.ones((1, 256))
        with self.assertRaisesRegex(ValueError, "incomplete sentence"):
            detect_speakers(recording(2, 2))


class SpeakerSelectionTests(unittest.TestCase):
    def setUp(self):
        self.index = recording(2, 2, 2, 2, 1)
        names = ["Speaker 1", "Speaker 2", "Speaker 1", "Speaker 2", UNCERTAIN]
        self.labels = dict(zip(self.index["sentences"], names, strict=True))

    def test_convert_and_keep_preserve_individually_chosen_lines(self):
        before = ["line-4", "line-1"]
        added = speaker_selection(self.index, self.labels, before, ["Speaker 1"], True)
        self.assertEqual(before, ["line-4", "line-1"])
        self.assertEqual(added, ["line-0", "line-1", "line-2", "line-4"])
        self.assertEqual(speaker_selection(self.index, self.labels, added, "Speaker 2", False),
                         ["line-0", "line-2", "line-4"])
        self.assertEqual(speaker_selection(self.index, self.labels, added, ["Speaker 1", "Speaker 2"], False),
                         ["line-4"])
        self.assertEqual(speaker_selection(self.index, self.labels, None, ["Speaker 1", "Speaker 2"], True),
                         ["line-0", "line-1", "line-2", "line-3"])

    def test_unavailable_or_stale_groups_do_not_modify_the_selection(self):
        for labels, selected, groups in [
                ({}, [], ["Speaker 1"]), ({"old": "Speaker 1"}, [], ["Speaker 1"]),
                (self.labels, ["old"], ["Speaker 2"]), (self.labels, [], ["Speaker 3"]),
                (self.labels, [], [UNCERTAIN]), (self.labels, ["line-1"], [])]:
            with self.subTest(labels=labels, selected=selected, groups=groups), self.assertRaises(ValueError):
                speaker_selection(self.index, labels, selected, groups, True)
