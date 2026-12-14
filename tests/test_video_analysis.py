import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from playdiffusion import video_analysis as analysis
from playdiffusion.asr_cache import lookup_asr, store_asr
from playdiffusion.qwen_asr_backend import QWEN_BACKEND
from playdiffusion.voice_speakers import detect_speakers


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, PLAYDIFFUSION_ASR_CACHE_DIR=str(root / "asr")))
        self.enterContext(patch.dict(sys.modules, whisper_timestamped=Mock()))
        self.track = root / "soundtrack.wav"
        sf.write(self.track, np.zeros(16000 * 20), 16000)
        self.entries = [
            {"word": "Out", "start": 2, "end": 2.4},
            {"word": "again", "start": 2.42, "end": 3.2},
            {"word": "Yes", "start": 4.5, "end": 5.2},
            {"word": "Hmm", "start": 7.5, "end": 7.74},
        ]
        self.asr = self.enterContext(patch.object(analysis, "transcribe_local",
                                                  return_value=("Out again ? Yes. Hmm!", self.entries)))
        self.qwen = self.enterContext(patch.object(analysis, "transcribe_qwen",
                                                   return_value=self.asr.return_value))
        self.speakers = self.enterContext(patch.object(
            analysis, "detect_speakers",
            side_effect=lambda index, count: dict(zip(index["sentences"], ["Speaker 1", "Speaker 2", "Uncertain"]))))

    def analyze(self, **kw):
        return analysis.analyze_track(self.track, "Local Whisper", "small", **kw)

    def test_asr_progress_precedes_speaker_detection_and_cache_skips_recognition(self):
        def transcribe(*args, progress, **kwargs):
            progress(.2, "Loading model")
            progress(1., "Timing words")
            return self.asr.return_value

        for backend, recognizer in (("Local Whisper", self.asr), (QWEN_BACKEND, self.qwen)):
            recognizer.side_effect = transcribe
            for cached in (False, True):
                with self.subTest(backend=backend, cached=cached):
                    events = []
                    analysis.analyze_track(self.track, backend, "small", detect=not cached,
                                           progress=lambda x, desc: events.append((x, desc)))
                    values, stages = zip(*events)
                    self.assertEqual(list(values), sorted(values))
                    self.assertEqual("Timing words" in stages, not cached)
                    self.assertEqual(any("cached" in s for s in stages), cached)
                    self.assertEqual(any("Grouping speakers" in s for s in stages), not cached)
                    self.assertIn("review", stages[-1])
                    recognizer.assert_called_once()

    def test_timeline_and_assignments_are_for_whole_video(self):
        progress = Mock()
        rows, names, status = self.analyze(count=2, progress=progress)
        self.assertIn("Uncertain 1", status)
        self.assertEqual(names, ["Speaker 1", "Speaker 2"])
        self.assertEqual([(r["speaker"], r["start"], r["end"], r["original"]) for r in rows], [
            ("Speaker 1", 2., 3.2, "Out again?"), ("Speaker 2", 4.5, 5.2, "Yes."), ("Uncertain", 7.5, 7.74, "Hmm!")])
        self.assertEqual(rows[0]["words"][-1], dict(word="again?", start=2.42, end=3.2))
        self.assertEqual([r["selected"] for r in rows], [True, True, False])
        self.assertTrue(all(r["text"] == r["original"] for r in rows))
        self.assertEqual(list(self.speakers.call_args.args[0]["sentences"]), [r["id"] for r in rows])
        self.assertEqual(self.speakers.call_args.args[1], 2)
        self.assertGreaterEqual(progress.call_count, 2)

    def test_cache_is_independent_of_edits_and_speaker_options(self):
        rows, _, _ = self.analyze()
        rows[0]["text"] = "Edited"
        rows[0]["words"][0]["word"] = "Edited"
        again, names, status = self.analyze(detect=False)
        self.assertIn("cached", status)
        self.assertEqual(names, [])
        self.assertTrue(all(r["speaker"] == "Uncertain" for r in again))
        self.assertFalse(any(r["selected"] for r in again))
        self.assertEqual(again[0]["text"], "Out again?")
        self.assertEqual(again[0]["words"][0]["word"], "Out")
        self.assertNotEqual(rows[0]["id"], again[0]["id"])
        self.asr.assert_called_once()
        self.speakers.assert_called_once()
        self.assertIsNone(self.asr.call_args.kwargs["language"])
        self.analyze(language="en", reuse=True)
        self.assertEqual(self.asr.call_args.kwargs["language"], "en")
        self.analyze(reuse=False)
        self.assertEqual(self.asr.call_count, 3)

    def test_reanalysis_selects_current_assignments_even_with_cached_asr(self):
        rows, _, _ = self.analyze()
        rows[0]["selected"] = False
        self.speakers.side_effect = lambda index, count: dict(zip(index["sentences"], ["Speaker 1", "Unassigned"]))
        for reuse in (True, False):
            again, names, status = self.analyze(reuse=reuse)
            self.assertEqual("cached" in status, reuse)
            self.assertEqual(names, ["Speaker 1"])
            self.assertEqual([r["selected"] for r in again], [True, False, False])
        self.assertEqual(self.asr.call_count, 2)

    def test_qwen_uses_timed_cache_across_whisper_settings(self):
        analysis.analyze_track(self.track, QWEN_BACKEND, "tiny")
        _, _, status = analysis.analyze_track(self.track, QWEN_BACKEND, "large", "en")
        self.assertIn("cached", status)
        self.qwen.assert_called_once_with(str(self.track))
        self.asr.assert_not_called()

    def test_text_only_cache_is_ignored_and_failed_retry_keeps_old_timings(self):
        self.assertTrue(store_asr(self.track, "Local Whisper", "small", "No times", [],
                                  language=None, allow_text_only=True))
        self.analyze()
        self.asr.assert_called_once()
        before = lookup_asr(self.track, "Local Whisper", "small", language=None)
        self.asr.return_value = ("Again! " * 25, [dict(word="Again", start=i / 4, end=i / 4 + .2)
                                                 for i in range(25)])
        with self.assertRaisesRegex(ValueError, "repeated"):
            self.analyze(reuse=False)
        self.assertEqual(lookup_asr(self.track, "Local Whisper", "small", language=None), before)

    def test_bad_asr_never_reaches_speaker_detection(self):
        for result in (("", []), ("Yes!", []), ("Yes!", self.entries),
                       ("Yes!", [dict(word="Yes", start=19., end=21.)])):
            self.asr.return_value = result
            with self.assertRaises(ValueError):
                self.analyze()
        self.speakers.assert_not_called()
        self.assertIsNone(lookup_asr(self.track, "Local Whisper", "small", language=None))

    def test_failed_detection_preserves_manual_review(self):
        self.enterContext(patch.object(analysis, "_LOG"))
        for failure in (ValueError("Invalid count"), RuntimeError("no model")):
            self.speakers.side_effect = failure
            rows, names, status = self.analyze()
            self.assertIn("manually", status)
            self.assertEqual(names, [])
            self.assertTrue(all(r["speaker"] == "Uncertain" for r in rows))
            self.assertFalse(any(r["selected"] for r in rows))

    def test_leading_silence_adjusts_both_sentence_and_word_without_rewriting_cache(self):
        self.entries[0]["start"] = 0.
        with patch.object(analysis, "_speech_onset", side_effect=[2.05, 2.45, None]):
            rows, _, status = self.analyze()
            self.assertIn("opening silence", status)
            self.assertEqual(rows[0]["start"], 2.05)
            self.assertEqual(rows[0]["words"][0]["start"], 2.05)
            self.assertEqual(rows[0]["end"], 3.2)
            self.assertEqual(self.analyze()[0][0]["start"], 0.)
            self.assertEqual(self.analyze()[0][0]["start"], 0.)
        self.asr.assert_called_once()

    def test_contiguous_words_partition_once_with_eof_rounding(self):
        words = [dict(word="Go", start=19.5, end=19.8), dict(word="Why", start=19.8, end=20.01)]
        self.asr.return_value = ("Go! Why?", words)
        rows, _, _ = self.analyze(detect=False)
        self.assertEqual([r["words"] for r in rows],
                         [[dict(word="Go!", start=19.5, end=19.8)], [dict(word="Why?", start=19.8, end=20.)]])
        self.assertEqual(rows[-1]["end"], 20.)

    def test_punctuation_does_not_remove_a_speakers_only_long_enough_example(self):
        self.qwen.return_value = ("You could. You know. Yes!", [
            dict(word="You", start=1., end=1.3), dict(word="could", start=1.3, end=1.7),
            dict(word="You", start=1.7, end=1.9), dict(word="know", start=1.9, end=2.1),
            dict(word="Yes", start=3.0, end=4.2)])
        self.speakers.side_effect = detect_speakers
        with patch("playdiffusion.speaker_embeddings.embed_sentences", return_value=[[1, 0], [0, 1]]) as embed:
            rows, _, _ = analysis.analyze_track(self.track, QWEN_BACKEND, "tiny")
        self.assertEqual(embed.call_args.args[1], [(1., 2.1), (3., 4.2)])
        self.assertEqual([r["speaker"] for r in rows], ["Speaker 1", "Speaker 1", "Speaker 2"])
        self.assertEqual(rows[1]["start"], 1.7)
        self.assertEqual(rows[1]["text"], "You know.")
