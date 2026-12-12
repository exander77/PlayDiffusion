import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from playdiffusion.asr_cache import lookup_asr, store_asr
from playdiffusion.local_asr import has_repetition_loop, transcribe_local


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


class LocalAsrRepetitionTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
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

    def test_long_repetitions_detected_in_text_or_word_times_across_segments(self):
        for phrase in (["What?"], ["all", "right"], ["here", "we", "go"]):
            with self.subTest(phrase=phrase):
                words = phrase * 25
                result = whisper_result([(word, i, i + 0.2) for i, word in enumerate(words)])
                text, times = expected_transcript(result)
                self.assertTrue(has_repetition_loop("Start. " + text + " End.", []))
                self.assertTrue(has_repetition_loop("Start and end.", times))
        self.assertFalse(has_repetition_loop("What? " * 15 + "Listen. " + "What? " * 15, []))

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
