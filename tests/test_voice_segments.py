import unittest

from playdiffusion.voice_segments import sentence_choices


def timed(tokens):
    return [dict(word=word, start=float(i), end=i + 0.9) for i, word in enumerate(tokens)]


class SentenceChoiceTests(unittest.TestCase):
    def test_punctuation_quotes_and_normalized_words(self):
        source = '“It’s Mr. Potter!” ‘Why?’ (Let’s fly.) Wait… Yes.'
        words = timed(["its", "mr", "potter", "why", "let's", "fly", "wait", "yes"])
        choices = sentence_choices(source, words, 8)
        self.assertEqual(choices[0], ("0:00.00–0:02.90 · “It’s Mr. Potter!”", (0.0, 2.9)))
        self.assertEqual([label.split(" · ")[1] for label, _ in choices],
                         ["“It’s Mr. Potter!”", "‘Why?’", "(Let’s fly.)", "Wait…", "Yes."])

    def test_punctuation_tokens_initials_and_decimal(self):
        source = "Dr. J. Ruiz said 3.14 . Ready ?"
        choices = sentence_choices(source, timed(["dr", "J.", "ruiz", "said", "3.14", "ready"]), 6)
        self.assertEqual([span for _, span in choices], [(0.0, 4.9), (5.0, 5.9)])
        self.assertTrue(choices[0][0].endswith("Dr. J. Ruiz said 3.14."))

    def test_long_silence_without_punctuation(self):
        words = [dict(word="listen", start=59.9951, end=60.3), dict(word="now", start=60.4, end=60.7),
                 dict(word="where", start=93.0, end=93.3), dict(word="next", start=93.5, end=94.01)]
        choices = sentence_choices("Listen now where next", words, 94.0)
        self.assertEqual(choices, [("1:00.00–1:00.70 · Listen now", (59.9951, 60.7)),
                                   ("1:33.00–1:34.00 · where next", (93.0, 94.0))])

    def test_long_sentence_prefers_nearby_clause_or_pause(self):
        tokens = [f"word{i}" for i in range(25)]
        words = timed(tokens)
        for punctuation, gap in ((",", 0.1), (";", 0.1), ("", 0.4)):
            with self.subTest(punctuation=punctuation, gap=gap):
                surfaces = tokens.copy()
                surfaces[10] += punctuation
                words[10]["end"] = 11.0 - gap
                choices = sentence_choices(" ".join(surfaces), words, 25.0)
                self.assertEqual([span for _, span in choices], [(0.0, words[10]["end"]), (11.0, 24.9)])

    def test_continuous_speech_covers_every_word_once(self):
        tokens = [f"word{i}" for i in range(75)]
        choices = sentence_choices(" ".join(tokens), timed(tokens), 75)
        self.assertEqual(" ".join(label.split(" · ")[1] for label, _ in choices).split(), tokens)
        for _, (start, end) in choices:
            self.assertLessEqual(end - start, 15)
            self.assertGreaterEqual(end - start, 12)

    def test_exceptionally_long_single_word_stays_selectable(self):
        words = [dict(word="well", start=1.0, end=1.3), dict(word="wow", start=1.4, end=19.0),
                 dict(word="ok", start=19.2, end=19.5)]
        choices = sentence_choices("well wow ok", words, 20)
        self.assertEqual([span for _, span in choices], [(1.0, 1.3), (1.4, 19.0), (19.2, 19.5)])

    def test_invalid_or_mismatched_alignment_yields_no_choices(self):
        words = timed(["new", "line"])
        for source, entries, duration in [
            ("", [], 2), ("new line", words, float("nan")), ("new line", words, True),
            ("new line", words[:1], 2), ("different line", words, 2), ("new line", [None, words[1]], 2),
            ("new line", [words[0], dict(words[1], start=0.8)], 2),
            ("new line", [words[0], dict(words[1], end=1.0)], 2),
            ("new line", [words[0], dict(words[1], end=2.2)], 2),
            ("new line", [words[0], dict(words[1], end=10**1000)], 2),
            ("new line", [dict(words[0], start=False), words[1]], 2),
        ]:
            with self.subTest(source=source, entries=entries, duration=duration):
                self.assertEqual(sentence_choices(source, entries, duration), [])
