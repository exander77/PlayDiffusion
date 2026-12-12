import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from playdiffusion.asr_cache import lookup_asr, store_asr
from playdiffusion.local_asr import _recovery_speech_intervals, has_repetition_loop, transcribe_local


def whisper_result(timed_words):
    """Return the segment/word structure produced by whisper_timestamped."""
    words = [{"text": word, "start": start, "end": end} for word, start, end in timed_words]
    return {
        "text": " ".join(word["text"] for word in words),
        "segments": [{"words": words[:2]}, {"words": words[2:]}],
    }


def expected_transcript(result):
    return result["text"], [
        {"word": word["text"], "start": word["start"], "end": word["end"]}
        for segment in result["segments"] for word in segment["words"]
    ]


def large_sentence_loop():
    words = ["Listen."] + "You, however, have to leave.".split() * 154
    return whisper_result([(word, i * .3, (i + 1) * .3) for i, word in enumerate(words)])


class RecoverySpeechIntervalsTests(unittest.TestCase):
    def setUp(self):
        self.rate = 16000
        self.audio = np.zeros(12 * self.rate, dtype=np.float32)
        self.detector = Mock()
        self.enterContext(patch.dict("sys.modules", silero_vad=self.detector))

    def intervals(self, *spans):
        self.detector.get_speech_timestamps.return_value = [
            {"start": round(start * self.rate), "end": round(end * self.rate)} for start, end in spans
        ]
        return _recovery_speech_intervals(self.audio)

    def test_long_interior_gap_keeps_both_sides_in_original_seconds(self):
        self.assertEqual(self.intervals((.5, 2.5), (10, 11.5)), [(0, 2.5), (10, 12)])
        self.assertEqual(self.detector.get_speech_timestamps.call_args.kwargs["sampling_rate"], self.rate)

    def test_only_long_outer_gaps_are_removed(self):
        self.assertEqual(self.intervals((4, 7)), [(4, 7)])
        self.assertEqual(self.intervals((4, 11.5)), [(4, 12)])
        self.assertEqual(self.intervals((.5, 7)), [(0, 7)])

    def test_no_speech_continuous_speech_or_short_clip_keep_whole_recording(self):
        self.assertIsNone(self.intervals())
        self.assertIsNone(self.intervals((.5, 11.5)))
        self.detector.reset_mock()
        self.assertIsNone(_recovery_speech_intervals(self.audio[:3 * self.rate]))
        self.detector.load_silero_vad.assert_not_called()


class LocalAsrRepetitionTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.speech_intervals = self.enterContext(patch(
            "playdiffusion.local_asr._recovery_speech_intervals", return_value=None,
        ))
        self.loop = whisper_result([
            ("Ready?", 1.0, 1.4),
            *(("What?", 73 + i, 73.5 + i) for i in range(149)),
            ("Listen.", 222.0, 222.4),
        ])

    def test_normal_dialogue_keeps_legitimate_repetition_and_decodes_once(self):
        words = ["Go!", "Go!", "Wait.", "What?", "What?", "Did", "you", "see", "that?"]
        result = whisper_result([(word, i, i + 0.3) for i, word in enumerate(words)])
        self.client.transcribe.return_value = result
        self.assertEqual(transcribe_local(self.client, "dialogue.wav", "tiny"), expected_transcript(result))
        self.assertEqual(self.client.transcribe.call_count, 1)
        self.speech_intervals.assert_not_called()
        self.assertFalse(self.client.transcribe.call_args.kwargs.get("vad"))

    def test_long_repetitions_detected_in_text_or_word_times_across_segments(self):
        for phrase in (["What?"], ["all", "right"], ["here", "we", "go"]):
            with self.subTest(phrase=phrase):
                words = phrase * 25
                result = whisper_result([(word, i, i + 0.2) for i, word in enumerate(words)])
                text, times = expected_transcript(result)
                self.assertTrue(has_repetition_loop("Start. " + text + " End.", []))
                self.assertTrue(has_repetition_loop("Start and end.", times))
        self.assertFalse(has_repetition_loop("What? " * 15 + "Listen. " + "What? " * 15, []))

    def test_sentence_loops_in_either_representation_preserve_normal_refrains(self):
        phrase = "You'll have to stay here overnight until the roads are clear. "
        for copies in (2, 3):
            self.assertFalse(has_repetition_loop(phrase * copies, []))
        self.assertFalse(has_repetition_loop(phrase * 3 + "Another person spoke. " + phrase * 3, []))
        self.assertTrue(has_repetition_loop(phrase * 5, []))

        text, words = expected_transcript(large_sentence_loop())
        self.assertTrue(has_repetition_loop(text, []))
        self.assertTrue(has_repetition_loop("Listen.", words))

    def test_large_model_retries_repeated_sentence_and_recovers_later_words(self):
        self.speech_intervals.return_value = [(0.0, 2.5), (10.0, 12.0)]
        recovered = whisper_result([("Listen.", 0, .3), ("Potter?", 10.1, 10.8)])
        self.client.transcribe.side_effect = [large_sentence_loop(), recovered]
        self.assertEqual(transcribe_local(self.client, "dialogue.wav", "large"), expected_transcript(recovered))
        self.client.load_model.assert_called_once_with("large")
        self.assertEqual(self.client.transcribe.call_count, 2)
        self.speech_intervals.assert_called_once()
        first, retry = self.client.transcribe.call_args_list
        self.assertFalse(first.kwargs.get("vad"))
        self.assertEqual(retry.kwargs["vad"], [(0.0, 2.5), (10.0, 12.0)])
        self.assertFalse(retry.kwargs["condition_on_previous_text"])

    def test_retry_uses_the_same_recording_and_keeps_recovered_tail_timestamps(self):
        recovered = whisper_result([
            ("Ready?", 1.0, 1.4), ("What?", 73, 73.45), ("Keep", 80.1, 80.4),
            ("going.", 80.4, 80.7), ("Listen.", 222.0, 222.4),
        ])
        self.client.transcribe.side_effect = [self.loop, recovered]
        self.assertEqual(transcribe_local(self.client, "dialogue.wav", "turbo"), expected_transcript(recovered))
        self.client.load_audio.assert_called_once_with("dialogue.wav")
        self.client.load_model.assert_called_once_with("turbo")
        first, retry = self.client.transcribe.call_args_list
        self.assertEqual(first.args, (self.client.load_model.return_value, self.client.load_audio.return_value))
        self.assertEqual(first.args, retry.args)
        self.speech_intervals.assert_called_once()
        self.assertFalse(retry.kwargs.get("vad"))
        self.assertTrue(first.kwargs.get("condition_on_previous_text", True))
        self.assertIs(retry.kwargs["condition_on_previous_text"], False)
        schedule = retry.kwargs["temperature"]
        self.assertEqual(schedule[0], 0)
        self.assertGreater(schedule[-1], 0)

    def test_unusable_retry_preserves_first_pass_for_review(self):
        different_loop = whisper_result([("No.", i, i + 0.4) for i in range(32)])
        for retry in (different_loop, whisper_result([]), {"text": "Recovered", "segments": []}):
            with self.subTest(retry_text=retry["text"][:12]):
                client = Mock()
                client.transcribe.side_effect = [self.loop, retry]
                self.assertEqual(transcribe_local(client, "dialogue.wav", "turbo"), expected_transcript(self.loop))
                self.assertEqual(client.transcribe.call_count, 2)

    def test_detector_failure_still_retries_entire_recording(self):
        recovered = whisper_result([("Potter?", 10.1, 10.8)])
        self.speech_intervals.side_effect = RuntimeError("detector unavailable")
        self.client.transcribe.side_effect = [self.loop, recovered]
        with self.assertLogs("playdiffusion.local_asr", level="WARNING"):
            self.assertEqual(transcribe_local(self.client, "dialogue.wav", "large"), expected_transcript(recovered))
        first, retry = self.client.transcribe.call_args_list
        self.assertEqual(first.args, retry.args)
        self.assertFalse(retry.kwargs.get("vad"))
        self.assertFalse(retry.kwargs["condition_on_previous_text"])

    def test_decode_errors_only_preserve_an_existing_result(self):
        self.client.transcribe.side_effect = RuntimeError("decoder failed on first pass")
        with self.assertRaisesRegex(RuntimeError, "first pass"):
            transcribe_local(self.client, "dialogue.wav", "turbo")
        self.assertEqual(self.client.transcribe.call_count, 1)

        self.client.transcribe.reset_mock()
        self.client.transcribe.side_effect = [self.loop, RuntimeError("decoder failed on retry")]
        with self.assertLogs("playdiffusion.local_asr", level="WARNING"):
            self.assertEqual(transcribe_local(self.client, "dialogue.wav", "turbo"), expected_transcript(self.loop))
        self.assertEqual(self.client.transcribe.call_count, 2)

    def test_only_suspect_local_cache_entries_are_bypassed(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        audio = root / "dialogue.wav"
        audio.write_bytes(b"recorded audio")
        self.enterContext(patch.dict(os.environ, PLAYDIFFUSION_ASR_CACHE_DIR=str(root)))
        digest = hashlib.sha256(audio.read_bytes()).hexdigest()

        def write_old_entry(model, transcript):
            request = {"version": 1, "audio_sha256": digest, "backend": "Local Whisper",
                       "model": model, "language": "en"}
            key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
            text, times = transcript
            (root / f"{key}.json").write_text(json.dumps({"request": request, "text": text, "word_times": times}))

        loop = expected_transcript(self.loop)
        clean = expected_transcript(whisper_result([("Listen.", 222.0, 222.4)]))
        write_old_entry("large", clean)
        write_old_entry("turbo", loop)
        self.assertIsNone(lookup_asr(audio, "Local Whisper", "turbo"))
        self.assertEqual(lookup_asr(audio, "Local Whisper", "large"), clean)
        self.assertFalse(store_asr(audio, "Local Whisper", "large", *loop))
        self.assertEqual(lookup_asr(audio, "Local Whisper", "large"), clean)
        self.assertTrue(store_asr(audio, "Local Whisper", "turbo", *clean))
        self.assertEqual(lookup_asr(audio, "Local Whisper", "turbo"), clean)
        self.assertTrue(store_asr(audio, "OpenAI Whisper API", "turbo", *loop))
        self.assertEqual(lookup_asr(audio, "OpenAI Whisper API", "large"), loop)

        sentence_loop = expected_transcript(large_sentence_loop())
        write_old_entry("large", sentence_loop)
        self.assertIsNone(lookup_asr(audio, "Local Whisper", "large"))
        self.assertTrue(store_asr(audio, "Local Whisper", "large", *clean))
        self.assertFalse(store_asr(audio, "Local Whisper", "large", *sentence_loop))
        self.assertEqual(lookup_asr(audio, "Local Whisper", "large"), clean)
