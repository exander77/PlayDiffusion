import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
import torch

from playdiffusion import speaker_embeddings as embeddings


@unittest.skipUnless(importlib.util.find_spec("silero_vad"), "requires demo voice activity detection")
class SpeakerEmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "dialogue.wav"
        self.rate = 44100
        x = np.arange(self.rate) / self.rate
        self.tone = .2 * np.sin(2 * np.pi * 220 * x)
        self.detector = self.enterContext(patch("silero_vad.load_silero_vad"))
        self.speech = self.enterContext(patch("silero_vad.get_speech_timestamps",
                                              side_effect=lambda x, *_args, **_kwargs: [dict(start=0, end=len(x))]))

    def test_selects_only_usable_intervals_in_requested_order(self):
        mono = np.concatenate((self.tone, self.tone * 0, np.sin(2 * np.pi * 997 * np.arange(self.rate) / self.rate)))
        sf.write(self.path, np.column_stack((mono, mono * .5)), self.rate, subtype="FLOAT")
        encoder = Mock(return_value=torch.tensor([[3., 4.] + [0.] * 254]))
        with patch.object(embeddings, "_encoder", return_value=encoder) as load:
            result = embeddings.embed_sentences(self.path, [(2, 3), (0, .59), (1, 2), (0, .60)])
        load.assert_called_once()
        self.detector.assert_called_once()
        self.assertEqual(result.shape, (4, 256))
        np.testing.assert_array_equal(result[1:3], 0)
        np.testing.assert_allclose(result[[0, 3], :2], [[.6, .8], [.6, .8]])
        for call, count, peak in zip(self.speech.call_args_list, (16000, 9600), (997, 220), strict=True):
            samples = call.args[0]
            self.assertEqual(samples.shape, (count,))
            frequency = np.abs(np.fft.rfft(samples)).argmax() * 16000 / count
            self.assertAlmostEqual(frequency, peak)
            self.assertEqual(call.kwargs["sampling_rate"], 16000)
        for call, length in zip(encoder.call_args_list, (98, 58), strict=True):
            frames, = call.args
            self.assertEqual(frames.shape, (1, length, 80))
            self.assertLess(float(frames.mean(1).abs().max()), 1e-5)
            self.assertEqual(frames.device.type, "cpu")

    def test_rejects_bad_audio_and_bounds_without_loading_weights(self):
        mono = np.concatenate((self.tone, self.tone * 0, np.full(self.rate, np.nan)))
        sf.write(self.path, mono, self.rate, subtype="FLOAT")
        bad = [(1, 2), (2, 3), (0, .1), (False, 1), (-1, 1), (1, 4), (1, 0), (0, np.inf), (np.nan, 1)]
        with patch.object(embeddings, "_encoder") as load:
            np.testing.assert_array_equal(embeddings.embed_sentences(self.path, bad), 0)
            self.assertEqual(embeddings.embed_sentences(self.path, []).shape, (0, 256))
        self.detector.assert_not_called()
        load.assert_not_called()

    def test_silence_detection_skips_non_speech_and_trims_outer_pauses(self):
        sf.write(self.path, self.tone, self.rate)
        self.speech.side_effect = [[], [dict(start=100, end=6500)],
                                   [dict(start=1600, end=6400), dict(start=8000, end=14400)]]
        with patch.object(embeddings, "_encoder") as load:
            load.return_value.return_value = torch.ones(1, 256)
            result = embeddings.embed_sentences(self.path, [(0, 1)] * 3)
            load.return_value.assert_called_once()
            self.assertEqual(load.return_value.call_args.args[0].shape, (1, 78, 80))
        np.testing.assert_array_equal(result[:2], 0)
        self.assertAlmostEqual(np.linalg.norm(result[2]), 1.)

    def test_long_word_is_bounded_and_invalid_model_outputs_stay_unassigned(self):
        sf.write(self.path, np.tile(self.tone, 18), self.rate)
        with patch.object(embeddings, "_encoder") as load:
            load.return_value.side_effect = [torch.zeros(1, 256), torch.full((1, 256), float("nan"))]
            result = embeddings.embed_sentences(self.path, [(0, 18), (2, 3)])
        self.assertEqual(len(self.speech.call_args_list[0].args[0]), 15 * 16000)
        np.testing.assert_array_equal(result, 0)

    def test_first_download_failure_retries_then_reuses_only_the_encoder(self):
        embeddings._encoder.cache_clear()
        self.addCleanup(embeddings._encoder.cache_clear)
        embeddings._load_encoder.cache_clear()
        self.addCleanup(embeddings._load_encoder.cache_clear)
        sf.write(self.path, self.tone, self.rate)
        state = embeddings._SentenceEncoder().state_dict()
        state["projection.weight"] = torch.empty(1, 256)
        with patch("huggingface_hub.hf_hub_download", side_effect=[OSError("offline"), "checkpoint"]) as download, \
                patch("torch.load", return_value=state) as load:
            with self.assertRaisesRegex(RuntimeError, "WeSpeaker"):
                embeddings.embed_sentences(self.path, [(0, 1)])
            first = embeddings.embed_sentences(self.path, [(0, 1)])
            second = embeddings.embed_sentences(self.path, [(0, 1)])
        self.assertEqual(download.call_count, 2)
        self.assertEqual(len(download.call_args.kwargs["revision"]), 40)
        load.assert_called_once_with("checkpoint", map_location="cpu", weights_only=True)
        self.assertEqual(self.detector.call_count, 3)
        self.assertAlmostEqual(np.linalg.norm(first), 1., places=5)
        np.testing.assert_array_equal(first, second)


class ReferenceComparisonTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "target.wav"
        self.rate = 48000
        self.tone = .2 * np.sin(2 * np.pi * 220 * np.arange(self.rate) / self.rate)
        sf.write(self.path, np.tile(self.tone, 12), self.rate)

    def test_short_turn_and_reused_preview_report_only_scalar_metrics(self):
        mono = self.tone[:30720]
        stereo = np.column_stack((mono, mono * .5))
        model = Mock(side_effect=[torch.tensor([[x, y]], dtype=torch.float32)
                                  for x, y in [(3, 4), (1, 0), (0, 1), (-1, 0), (1, 0), (0, 1)]])
        with patch.object(embeddings, "_encoder", return_value=model) as load:
            compare = embeddings.reference_comparison(self.path)
            report = compare(stereo, mono, stereo, self.rate)
            preview = compare(np.tile(mono, 18), None, np.tile(mono, 18), self.rate)
        load.assert_called_once_with(local_files_only=True)
        self.assertEqual(model.call_count, 6)
        self.assertEqual([call.args[0].shape[1] for call in model.call_args_list], [998, 62, 62, 62, 998, 998])
        expected = dict(analyzed_seconds=.64, short_clip=True, original_vs_target=.6, raw_vs_target=.8,
                        final_vs_target=-.6, original_vs_raw=0, original_vs_final=-1, raw_vs_final=0)
        self.assertEqual(report.keys(), expected.keys())
        for key, value in expected.items():
            self.assertAlmostEqual(report[key], value)
        self.assertEqual(preview.keys(), {"analyzed_seconds", "short_clip", "original_vs_target",
                                          "final_vs_target", "original_vs_final"})
        self.assertFalse(preview["short_clip"])
        self.assertEqual(preview["analyzed_seconds"], 10)
        json.dumps([report, preview], allow_nan=False)

    def test_cache_miss_never_fetches_weights(self):
        embeddings._encoder.cache_clear()
        self.addCleanup(embeddings._encoder.cache_clear)
        with patch("huggingface_hub.hf_hub_download", side_effect=OSError("cache miss")) as download:
            compare = embeddings.reference_comparison(self.path)
            self.assertEqual(compare(self.tone, self.tone, self.tone, self.rate), {})
        download.assert_called_once_with(embeddings._REPO, "avg_model.pt", revision=embeddings._REVISION,
                                         local_files_only=True)

    def test_requested_measurements_share_weights_and_skip_unusable_lines(self):
        embeddings._encoder.cache_clear()
        self.addCleanup(embeddings._encoder.cache_clear)
        model = Mock(return_value=torch.tensor([[3., 4.]]))
        with patch("huggingface_hub.hf_hub_download", return_value="checkpoint") as download, \
                patch.object(embeddings, "_load_encoder", return_value=model) as load:
            compare = embeddings.reference_comparison(self.path, local_files_only=False)
            for samples in (self.tone * 0, self.tone[:28799]):
                self.assertEqual(compare(samples, None, samples, self.rate), {})
            model.assert_called_once()  # Only the target has been embedded.
            samples = self.tone[:28800]
            report = compare(samples, None, samples, self.rate)
            self.assertEqual(report["analyzed_seconds"], .6)
            self.assertTrue(report["short_clip"])
            self.assertNotIn("raw_vs_target", report)
            self.assertAlmostEqual(report["final_vs_target"], 1.)
            self.assertEqual(model.call_count, 3)
            embeddings.reference_comparison(self.path, local_files_only=False)
        download.assert_called_once_with(embeddings._REPO, "avg_model.pt", revision=embeddings._REVISION,
                                         local_files_only=False)
        load.assert_called_once_with("checkpoint")

    def test_requested_measurement_reports_file_and_model_errors(self):
        with self.assertRaisesRegex(RuntimeError, "read the target voice"):
            embeddings.reference_comparison(self.path.with_name("missing.wav"), local_files_only=False)
        with patch.object(embeddings, "_encoder", side_effect=OSError("offline")), \
                self.assertRaisesRegex(RuntimeError, "WeSpeaker.*cache"):
            embeddings.reference_comparison(self.path, local_files_only=False)
        model = Mock(side_effect=[torch.ones(1, 256), RuntimeError("model failure")])
        with patch.object(embeddings, "_encoder", return_value=model):
            compare = embeddings.reference_comparison(self.path, local_files_only=False)
        with self.assertRaisesRegex(RuntimeError, "WeSpeaker.*compare"):
            compare(self.tone, None, self.tone, self.rate)

    def test_invalid_audio_and_model_failures_are_nonfatal(self):
        model = Mock(side_effect=[torch.ones(1, 256), RuntimeError("model unavailable"), torch.zeros(1, 256)])
        with patch.object(embeddings, "_encoder", return_value=model):
            compare = embeddings.reference_comparison(self.path)
        for bad in (self.tone * 0, self.tone[:5000], np.full_like(self.tone, np.nan)):
            self.assertEqual(compare(bad, None, bad, self.rate), {})
        self.assertEqual(model.call_count, 1)
        for _ in range(2):
            self.assertEqual(compare(self.tone, self.tone, self.tone, self.rate), {})
        sf.write(self.path, self.tone * 0, self.rate)
        with patch.object(embeddings, "_encoder") as load:
            self.assertEqual(embeddings.reference_comparison(self.path)(self.tone, None, self.tone, self.rate), {})
            load.assert_not_called()
