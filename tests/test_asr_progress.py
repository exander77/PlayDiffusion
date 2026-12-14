import importlib.util
import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from playdiffusion import local_asr, qwen_asr_backend


class RecognitionProgressTests(unittest.TestCase):
    def setUp(self):
        self.events = []

    def report(self, fraction, desc):
        self.events.append((fraction, desc))

    def test_whisper_reports_model_and_repetition_retry(self):
        client = Mock()
        client.transcribe.side_effect = [{"text": "Loop"}, {"text": "Again", "segments": [
            {"words": [dict(text="Again", start=0., end=.5)]}]}]
        with patch.object(local_asr, "has_repetition_loop", side_effect=[True, False]), \
                patch.object(local_asr, "_recovery_speech_intervals", return_value=None):
            text, _ = local_asr.transcribe_local(client, "a.wav", "small", self.report)
        self.assertEqual(text, "Again")
        self.assertEqual(self.events, sorted(self.events))
        self.assertTrue(any("Loading Whisper small" in desc for _, desc in self.events))
        self.assertTrue(any("Retrying" in desc for _, desc in self.events))

    def test_qwen_reports_chunk_positions_on_original_clock(self):
        audio = np.ones(12 * 16000, dtype=np.float32)
        model = Mock()
        model.transcribe.return_value = [Mock()]
        modules = {"whisper": SimpleNamespace(load_audio=lambda *args, **kw: audio),
                   "qwen_asr.inference.utils": SimpleNamespace(
                       split_audio_into_chunks=lambda part, *args, **kw: [(part, 0.)])}
        with patch.dict(sys.modules, modules), \
                patch.object(qwen_asr_backend, "_recovery_speech_intervals", return_value=[(.5, 2.), (10., 11.)]), \
                patch.object(qwen_asr_backend, "_load_model", return_value=model), \
                patch.object(qwen_asr_backend, "_aligned_words", return_value=("Hi.", [])):
            qwen_asr_backend.transcribe_qwen("a.wav", self.report)
        self.assertEqual(self.events, sorted(self.events))
        self.assertIn("0.5–2.0 s", self.events[-2][1])
        self.assertIn("10.0–11.0 s", self.events[-1][1])


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("gradio", "openai", "whisper_timestamped")),
                     "requires the demo dependencies")
class AsrPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = runpy.run_path(str(Path(__file__).parents[1] / "demo" / "gradio-demo.py"))

    def test_voice_progress_distinguishes_cached_asr_and_optional_speakers(self):
        callback = self.app["load_voice_transcript"]
        transcript = ("Good.", "Good.", [dict(word="Good.", start=.1, end=1.)])
        for reuse, automatic in ((True, True), (False, False)):
            events = []
            index = {"sentences": {"id": ("Good.", (.1, 1.))}}
            with patch.dict(callback.__globals__, lookup_asr=Mock(return_value=(transcript[0], transcript[2])),
                            transcribe_local=Mock(return_value=(transcript[0], transcript[2])),
                            is_cacheable_transcript=Mock(return_value=True), store_asr=Mock(),
                            sentence_index=Mock(return_value=index)), \
                    patch.object(self.app["voice_editor"], "transcript_controls", return_value="ready"):
                result = callback("a.wav", "Local Whisper", "tiny", "", reuse, automatic, 0,
                                  progress=lambda x, desc: events.append((x, desc)))
            self.assertEqual(result, "ready")
            self.assertEqual(events, sorted(events))
            self.assertEqual(any("Reading cached" in desc for _, desc in events), reuse)
            self.assertEqual(any("Detecting speakers" in desc for _, desc in events), automatic)

    def test_one_visible_progress_output_and_stale_result_rejection(self):
        gr = self.app["gr"]
        with gr.Blocks(analytics_enabled=False) as blocks:
            self.app["build_modes"](blocks)
        jobs = [event for event in blocks.fns.values()
                if getattr(event.fn, "__qualname__", "") == "bind_asr.<locals>.stage"]
        self.assertEqual(len(jobs), 4)
        self.assertCountEqual([event.outputs[1].elem_id for event in jobs],
                              ["edit-asr-progress", "voice-asr-progress"] * 2)
        for job in jobs:
            self.assertEqual(len(job.outputs), 2)
            self.assertIsInstance(job.outputs[0], gr.State)
        publish = self.app["publish_asr"]
        run = next(job.fn for job in jobs if len(job.inputs) == 4)
        callback = Mock()
        with patch.dict(run.__globals__, transcribe_local=Mock(return_value=("Good.", [dict(
                word="Good.", start=.1, end=1.)])), is_cacheable_transcript=Mock(return_value=True), store_asr=Mock()):
            staged, _ = run(callback, "a.wav", "Local Whisper", "tiny", "do-not-store")
        self.assertEqual(callback.call_args.args[0], 1.)
        self.assertNotIn("do-not-store", repr(staged))
        self.assertEqual(publish(staged, "a.wav", "Local Whisper", "tiny"), staged[1])
        self.assertEqual(publish(staged, None, "Local Whisper", "tiny"), gr.skip())
        self.assertEqual(publish(staged, "a.wav", "Local Whisper", "large"), gr.skip())
