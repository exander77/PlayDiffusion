import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from playdiffusion.voice_replace import _mix_turn, replace_voice
from playdiffusion.voice_workflow import convert_selection


@unittest.skipUnless(importlib.util.find_spec("httpx"), "requires the demo HTTP client")
class VoiceCleanupTests(unittest.TestCase):
    def setUp(self):
        from playdiffusion import voice_cleanup

        self.module = voice_cleanup
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = str(self.root / "source.wav")
        self.rate = 24000
        self.wave = .1 * np.sin(2 * np.pi * 202 * np.arange(self.rate * 4) / self.rate)
        sf.write(self.path, np.column_stack((self.wave, self.wave * .6)), self.rate)

    def response(self, samples, rate):
        return self.module.httpx.Response(200, content=self.module._wav(samples, rate))

    def test_native_rate_mono_requests_and_exact_original_clock(self):
        for model, native in [("deepfilter", 48000), ("resemble-enhance", 44100)]:
            def post(url, *, files, trust_env, timeout):
                self.assertFalse(trust_env)
                self.assertTrue(url.endswith("/enhance"))
                self.assertEqual(list(files), ["audio"])
                samples, rate = sf.read(io.BytesIO(files["audio"][1]))
                self.assertEqual((samples.ndim, rate), (1, native))
                return self.response(-samples, rate)

            with self.subTest(model=model), patch("httpx.post", side_effect=post):
                signal = self.wave[:32001]
                result = self.module.VoiceCleaner(model)(signal, self.rate)
                self.assertEqual(result.shape, signal.shape)
                self.assertLess(np.corrcoef(result, signal)[0, 1], -.999)

    def test_invalid_audio_and_missing_worker_do_not_silently_change_the_take(self):
        cleaner = self.module.VoiceCleaner("deepfilter")
        x = self.wave[:750]
        for response in (self.response(x, 44100), self.response(x[:-1], 48000),
                         self.response(np.column_stack((x, x)), 48000), self.response(x * np.nan, 48000),
                         self.module.httpx.Response(200, content=b"invalid"),
                         self.module.httpx.Response(500, json={"detail": "failed"})):
            with patch("httpx.post", return_value=response), self.assertRaisesRegex(RuntimeError, "DeepFilterNet3"):
                cleaner(x, 48000)
        with patch("httpx.post", side_effect=self.module.httpx.ConnectError("unavailable")), \
                self.assertRaisesRegex(RuntimeError, "docker compose up -d --build deepfilter"):
            cleaner(x, 48000)
        with self.assertRaisesRegex(ValueError, "cleanup"):
            convert_selection(self.path, [(1, 2)], "playdiffusion", None, self.path, cleanup="unknown")
        load = Mock()
        with patch("httpx.get", side_effect=self.module.httpx.ConnectError("unavailable")), \
                self.assertRaisesRegex(RuntimeError, "docker compose up -d --build resemble-enhance"):
            convert_selection(self.path, [(1, 2)], "playdiffusion", load, self.path, cleanup="resemble-enhance")
        load.assert_not_called()

    def test_before_mix_diagnostics_preview_reuse_and_untouched_neighbors(self):
        from playdiffusion.audio_diagnostics import save_voice_capture

        def capture(n, **details):
            self.assertTrue(save_voice_capture(self.root, n, **details))

        interval = (1, 2)
        args = (self.path, [interval], "miocodec", None, self.path)
        events = []
        with patch("playdiffusion.voice_service.ServiceVoiceConverter") as service, \
                patch("playdiffusion.speaker_embeddings.reference_comparison", return_value=Mock(return_value=None)), \
                patch("httpx.get", return_value=self.module.httpx.Response(200)) as check, \
                patch("playdiffusion.voice_cleanup.VoiceCleaner.__call__", side_effect=lambda x, rate: -x / 8) as clean:
            service.return_value.side_effect = lambda samples, rate: samples
            (_, untouched), _ = convert_selection(*args)
            clean.assert_not_called()
            (_, preview), _ = convert_selection(*args, preview=True, capture=capture, cleanup="deepfilter",
                                                 progress=lambda fraction, desc: events.append(desc))
            self.assertTrue(any("Cleaning" in desc and "DeepFilterNet3" in desc for desc in events))
            preview_file = self.root / "preview.wav"
            sf.write(preview_file, preview, self.rate)
            (_, result), _ = convert_selection(*args, cleanup="deepfilter", preview_files={interval: preview_file})
            clean.assert_called_once()
            check.assert_called_once()
            self.assertEqual(len(clean.call_args.args[0]), self.rate)
        np.testing.assert_array_equal(result, preview)
        np.testing.assert_array_equal(result[:self.rate], untouched[:self.rate])
        np.testing.assert_array_equal(result[2*self.rate:], untouched[2*self.rate:])
        middle = slice(self.rate + 3000, self.rate * 2 - 3000)
        np.testing.assert_allclose(result[middle], -untouched[middle], atol=2)
        directory = self.root / "voice-001"
        report = json.loads((directory / "levels.json").read_text())
        self.assertEqual(report["generation_settings"]["cleanup"], "deepfilter")
        self.assertIn("cleaned_vs_original", report)
        raw, _ = sf.read(directory / "raw-render.wav")
        cleaned, _ = sf.read(directory / "cleaned-render.wav")
        np.testing.assert_allclose(cleaned, -raw / 8)

    def test_grouped_renders_are_cleaned_per_line_and_per_candidate_before_ranking(self):
        converter = Mock(backend="playdiffusion")
        converter.convert_lines.side_effect = lambda lines, rate: [(x, 0) for x in lines]
        candidate = Mock(backend="playdiffusion")
        candidate.convert_lines.side_effect = lambda lines, rate: [(-x, 0) for x in lines]
        plan = Mock(variants=[(converter, "one", {}), (candidate, "two", {})], word_check=None)
        plan.select.return_value = (1, {})
        cleaner = Mock(side_effect=lambda samples, rate: -samples)
        intervals = [(0, 1), (2, 3)]
        events = []
        replace_voice(self.path, intervals, converter, cleaner=cleaner, take_plans=dict.fromkeys(intervals, plan),
                      progress=lambda fraction, desc: events.append(fraction))
        self.assertEqual(events, sorted(events))
        self.assertEqual(cleaner.call_count, 4)
        self.assertEqual(plan.select.call_count, 2)
        self.assertEqual(converter.convert_lines.call_count, 1)
        for call in plan.select.call_args_list:
            source, (first, second), _ = call.args
            self.assertLess(np.sum(first * source), 0)
            self.assertGreater(np.sum(second * source), 0)

    def test_long_turns_use_bounded_calls_and_silence_is_handled(self):
        signal = np.tile(self.wave, 5)[:, None]
        cleaner = Mock(side_effect=lambda x, rate: x)
        convert = lambda x, rate: -x
        expected = _mix_turn(signal, self.rate, convert)
        result = _mix_turn(signal, self.rate, convert, cleaner=cleaner)
        self.assertEqual(cleaner.call_count, 2)
        self.assertTrue(all(len(call.args[0]) <= 15 * self.rate for call in cleaner.call_args_list))
        np.testing.assert_allclose(result, expected, atol=1e-10)
        _mix_turn(signal * 0, self.rate, convert, cleaner=cleaner)
        self.assertEqual(cleaner.call_count, 2)
        with self.assertRaisesRegex(ValueError, "cleanup returned only silence"):
            _mix_turn(signal, self.rate, convert, cleaner=lambda x, rate: x * 0)
