import unittest

import jiwer

from playdiffusion.word_markup import escape_brackets, parse_brackets, source_ranges


class BracketSelectionTests(unittest.TestCase):
    def test_selects_multiple_whole_words_with_surrounding_punctuation(self):
        marked = 'The “[hippogriffs],” she said,\n[flew\tpast] [O’Brien’s] [hrad].'
        clean, ranges = parse_brackets(marked)
        self.assertEqual(clean, 'The “hippogriffs,” she said,\nflew\tpast O’Brien’s hrad.')
        self.assertEqual(ranges, [(1, 2), (4, 6), (6, 7), (7, 8)])

    def test_whitespace_is_preserved(self):
        self.assertEqual(parse_brackets("  [  one \n two ]   three  "),
                         ("    one \n two    three  ", [(0, 2)]))
        self.assertEqual(parse_brackets(""), ("", []))

    def test_prefilled_asr_markers_and_backslashes_round_trip(self):
        for original in ("music", "[Music] hello [laughs]", r"a\[b] c\\d", "] end [", "last\\"):
            with self.subTest(original=original):
                self.assertEqual(parse_brackets(escape_brackets(original)), (original, []))
        self.assertEqual(parse_brackets(r"\[Music\] [hello] C:\path"),
                         (r"[Music] hello C:\path", [(1, 2)]))

    def test_rejects_malformed_or_partial_selections(self):
        for marked, message in (
                ("[word", "Unclosed"), ("word]", "Unexpected"), ("[two [words]]", "Nested"),
                ("[]", "at least one word"), ("[ \t ]", "at least one word"),
                ("[...]", "at least one word"), ("hippo[griffs]", "whole words"),
                ("[hippo]griffs", "whole words"), ("[a][b]", "whole words"),
                ("[don't]s", "whole words"), ("č[as]", "whole words")):
            with self.subTest(marked=marked), self.assertRaisesRegex(ValueError, message):
                parse_brackets(marked)

    def mapped(self, source, marked):
        clean, ranges = parse_brackets(marked)
        alignment = jiwer.process_words(" ".join(source.split()), " ".join(clean.split()))
        return source_ranges(alignment, ranges)

    def test_repeated_words_and_separate_adjacent_marks_keep_their_occurrences(self):
        self.assertEqual(self.mapped("once more once more once", "once more [once] [more] once"),
                         [(2, 3), (3, 4)])

    def test_tracks_recorded_occurrences_after_word_count_changes(self):
        self.assertEqual(self.mapped("hello Jo sees Jo from the old tower",
                                     "good morning [Jo] sees [Jo] from [tower]"),
                         [(1, 2), (3, 4), (7, 8)])

    def test_single_phrase_may_contain_insertions_substitutions_and_deletions(self):
        self.assertEqual(self.mapped("one two three four five six",
                                     "one [two new three other five] six"), [(1, 5)])
        self.assertEqual(self.mapped("one two three four five", "one [two four] five"), [(1, 4)])
        self.assertEqual(self.mapped("one two three", "one [new] three"), [(1, 2)])

    def test_pure_insertion_has_no_source_interval(self):
        self.assertEqual(self.mapped("one two three", "[zero] one [new] two [three] [four]"), [(2, 3)])
