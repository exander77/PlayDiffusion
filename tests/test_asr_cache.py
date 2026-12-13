import json
import os
import tempfile
import unittest
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from playdiffusion.asr_cache import is_cacheable_transcript, lookup_asr, store_asr
from playdiffusion.qwen_asr_backend import QWEN_ALIGNER, QWEN_BACKEND, QWEN_MODEL


class AsrCacheTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cache = root / "cache"
        self.enterContext(patch.dict(os.environ, PLAYDIFFUSION_ASR_CACHE_DIR=str(self.cache)))
        self.audio = root / "recording.wav"
        self.audio.write_bytes(b"recorded audio")
        self.words = [{"word": "Hi", "start": 0.0, "end": 0.36}]
        self.local = ("Local Whisper", "tiny")

    def test_same_bytes_under_different_name_and_model_separation(self):
        self.assertIsNone(lookup_asr(self.audio, *self.local))
        self.assertTrue(store_asr(self.audio, *self.local, "Hi", self.words))
        same = self.audio.with_name("re-upload.wav")
        same.write_bytes(self.audio.read_bytes())
        self.assertEqual(lookup_asr(same, *self.local), ("Hi", self.words))
        self.assertIsNone(lookup_asr(same, "Local Whisper", "base"))
        self.assertIsNone(lookup_asr(same, "OpenAI Whisper API", "tiny"))
        same.write_bytes(b"different audio")
        self.assertIsNone(lookup_asr(same, *self.local))

    def test_remote_ignores_local_model_setting(self):
        self.assertTrue(store_asr(self.audio, "OpenAI Whisper API", "tiny", "Hi", self.words))
        self.assertEqual(lookup_asr(self.audio, "OpenAI Whisper API", "large"), ("Hi", self.words))
        record = json.loads(next(self.cache.glob("*.json")).read_text())
        self.assertEqual(record["request"]["model"], "whisper-1")

    def test_reference_language_does_not_replace_english_edits(self):
        store_asr(self.audio, *self.local, "Hi", self.words)
        self.assertEqual(lookup_asr(self.audio, *self.local, language="en"), ("Hi", self.words))
        for language in ("cs", None):
            self.assertIsNone(lookup_asr(self.audio, *self.local, language=language))
            self.assertTrue(store_asr(self.audio, *self.local, "Ahoj", [dict(self.words[0], word="Ahoj")],
                                      language=language))
        self.assertEqual(lookup_asr(self.audio, *self.local), ("Hi", self.words))

    def test_reference_without_timings_never_appears_in_timed_editors(self):
        key = (self.audio, *self.local)
        self.assertTrue(store_asr(*key, "Hi there", self.words, allow_text_only=True))
        self.assertIsNone(lookup_asr(*key))
        self.assertEqual(lookup_asr(*key, allow_text_only=True), ("Hi there", []))
        self.assertFalse(store_asr(*key, "Hi " * 40, [], allow_text_only=True))
        self.assertTrue(store_asr(*key, "Hi", self.words))
        self.assertEqual(lookup_asr(*key, allow_text_only=True), ("Hi", self.words))
        self.assertEqual(lookup_asr(*key), ("Hi", self.words))

    def test_whisper_requires_editable_word_timings_on_cache_write_and_reuse(self):
        with wave.open(str(self.audio), "wb") as file:
            file.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            file.writeframes(b"\0\0" * 16000)
        text = "I’m here."
        first = {"word": "i'm", "start": 0.0, "end": 0.25}
        last = {"word": "here", "start": 0.25, "end": 1.0}
        good = [first, last]
        for backend in ("Local Whisper", "OpenAI Whisper API"):
            key = (self.audio, backend, "tiny")
            self.assertTrue(store_asr(*key, text, good))
            path, = [p for p in self.cache.glob("*.json") if json.loads(p.read_text())["request"]["backend"] == backend]
            record = json.loads(path.read_text())
            for invalid in ([], [first], [first, None], [first, {"word": "here", "start": .5}],
                            [first, dict(last, word="there")], [first, dict(last, start=.2)],
                            [first, dict(last, start=1.0)], [first, dict(last, end=.1)],
                            [first, dict(last, start=float("nan"))], [first, dict(last, end=True)],
                            [first, dict(last, end=1.5)]):
                with self.subTest(backend=backend, invalid=invalid):
                    self.assertFalse(is_cacheable_transcript(backend, text, invalid, audio_path=self.audio))
                    self.assertFalse(store_asr(*key, text, invalid))
                    self.assertEqual(lookup_asr(*key), (text, good))
                    # Previously accepted entries must also disappear from cache offers.
                    path.write_text(json.dumps({**record, "word_times": invalid}))
                    self.assertIsNone(lookup_asr(*key))
                    path.write_text(json.dumps(record))

    def test_qwen_uses_both_model_ids_and_ignores_whisper_dropdown(self):
        self.assertTrue(store_asr(self.audio, QWEN_BACKEND, "tiny", "Hi!", self.words))
        record = json.loads(next(self.cache.glob("*.json")).read_text())
        self.assertEqual(record["request"]["model"], QWEN_MODEL)
        self.assertEqual(record["request"]["aligner"], QWEN_ALIGNER)
        self.assertEqual(record["request"]["language"], "English")
        self.assertEqual(lookup_asr(self.audio, QWEN_BACKEND, "large"), ("Hi!", self.words))
        self.assertIsNone(lookup_asr(self.audio, *self.local))
        self.assertIsNone(lookup_asr(self.audio, "OpenAI Whisper API", "large"))
        with patch("playdiffusion.asr_cache.QWEN_ALIGNER", "changed-aligner"):
            self.assertIsNone(lookup_asr(self.audio, QWEN_BACKEND, "tiny"))

    def test_qwen_rejects_empty_looped_and_unaligned_edits_on_write_and_read(self):
        key = (self.audio, QWEN_BACKEND, "tiny")
        self.assertTrue(store_asr(*key, "Hi", self.words))
        path = next(self.cache.glob("*.json"))
        healthy = path.read_text()
        repeated = [{"word": "Hi", "start": i, "end": i + .5} for i in range(25)]
        for text, words in [
            ("", []), ("Hi", []), ("Different", self.words),
            ("Hi", [{"word": "Hi", "start": 1.0, "end": 1.0}]),
            ("Hi Hi", self.words * 2), ("Hi " * 25, repeated),
        ]:
            with self.subTest(text=text):
                self.assertFalse(store_asr(*key, text, words))
                self.assertEqual(lookup_asr(*key), ("Hi", self.words))
                path.write_text(json.dumps({**json.loads(healthy), "text": text, "word_times": words}))
                self.assertIsNone(lookup_asr(*key))
                path.write_text(healthy)

    def test_malformed_incompatible_or_wrongly_keyed_entries_are_misses(self):
        store_asr(self.audio, *self.local, "Hi", self.words)
        path = next(self.cache.glob("*.json"))
        record = json.loads(path.read_text())
        for damaged in [
            "truncated", "[]", json.dumps(dict(record, word_times=[{}])),
            json.dumps(dict(record, request={**record["request"], "version": 999})),
            json.dumps(dict(record, request={**record["request"], "audio_sha256": "wrong"})),
        ]:
            with self.subTest(damaged=damaged):
                path.write_text(damaged)
                self.assertIsNone(lookup_asr(self.audio, *self.local))
        self.assertTrue(store_asr(self.audio, *self.local, "Hi", self.words))
        self.assertEqual(lookup_asr(self.audio, *self.local), ("Hi", self.words))

    def test_failed_or_concurrent_write_preserves_complete_entry(self):
        store_asr(self.audio, *self.local, "Hi", self.words)
        with patch("playdiffusion.asr_cache.os.replace", side_effect=OSError("interrupted")) as replace:
            self.assertFalse(store_asr(self.audio, *self.local, "Bye", [dict(self.words[0], word="Bye")]))
            replace.assert_called_once()
        self.assertEqual(lookup_asr(self.audio, *self.local), ("Hi", self.words))
        with ThreadPoolExecutor(max_workers=4) as workers:
            results = workers.map(lambda i: store_asr(self.audio, *self.local, str(i),
                                                      [dict(self.words[0], word=str(i))]), range(10))
            self.assertTrue(all(results))
        text, words = lookup_asr(self.audio, *self.local)
        self.assertIn(text, [str(i) for i in range(10)])
        self.assertEqual(words, [dict(self.words[0], word=text)])
        self.assertEqual(len(list(self.cache.iterdir())), 1)
