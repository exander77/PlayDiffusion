"""Run with python -m unittest discover -s tests inside the Humaneness image."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
import torch

import runtime


class HumanenessTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.source = self.root / "source.wav"
        self.ref = self.root / "reference.wav"
        sf.write(self.ref, np.full(runtime.RATE, .25), runtime.RATE, subtype="FLOAT")
        sf.write(self.source, np.full(12001, .125), runtime.RATE, subtype="FLOAT")

    def mock_runtime(self):
        model = Mock()
        ears = (Mock(), Mock(), {})
        self.enterContext(patch.object(runtime, "_load_model",
                                      return_value=(model, ears, [3, 5], torch.device("cpu"))))
        scores = np.stack((np.zeros(99), np.ones(99))).astype("float32")
        self.scores = self.enterContext(patch.object(runtime.infer, "ears_scores",
                                                      side_effect=lambda *args: scores.copy()))
        self.enterContext(patch.object(runtime.infer, "make_reference", return_value={"voice": "target"}))
        self.tokens = self.enterContext(patch.object(runtime.infer, "tokenize_waveform", return_value=np.arange(25)))
        return model

    def test_padding_conditioning_and_seed_reach_decoder(self):
        model = self.mock_runtime()
        projection = model.flow.spk_embed_affine_layer
        states = []

        def observe(**kwargs):
            states.append((projection.condition.clone(), projection.present.clone(), torch.initial_seed()))
            return "mel"

        model.flow_inference.side_effect = observe
        for length, padded, seed in ((12001, 24000, 0), (24001, 24960, 911)):
            sf.write(self.source, np.full(length, .125), runtime.RATE, subtype="FLOAT")
            self.tokens.return_value = np.arange(padded // runtime.FRAME)
            wave = torch.linspace(-.9, .9, padded).unsqueeze(0)
            model.hift_inference.return_value = wave, None
            rate, result = runtime.convert(self.source, self.ref, humaneness_seed=seed)
            self.assertEqual(rate, 24000)
            self.assertEqual(result.dtype, np.float32)
            np.testing.assert_array_equal(result, wave[0, :length].numpy())
            src, target = self.scores.call_args.args[0]
            self.assertEqual(len(src), padded)
            self.assertTrue(np.all(src[:length] == .125) and not src[length:].any())
            self.assertTrue(np.all(target == .25))
            condition, present, observed_seed = states[-1]
            self.assertEqual(observed_seed, seed)
            self.assertEqual(condition.shape, (1, 99))
            self.assertEqual(condition.nonzero().tolist(), [[0, 3], [0, 5]])
            self.assertTrue(torch.all(present == 1))
            self.assertIsNone(projection.condition)
            self.assertIsNone(projection.present)
            options = model.flow_inference.call_args.kwargs
            self.assertEqual(options["ref_dict"], {"voice": "target"})
            self.assertEqual(options["n_cfm_timesteps"], 10)
            self.assertTrue(options["finalize"])
            self.assertEqual(options["speech_tokens"].shape, (1, padded // runtime.FRAME))

    def test_input_validation_and_cleanup_after_failure(self):
        model = self.mock_runtime()
        for seed in (-1, 2**31, True, 1.5):
            with self.assertRaisesRegex(ValueError, "seed"):
                runtime.convert(self.source, self.ref, humaneness_seed=seed)
        self.scores.assert_not_called()
        model.flow_inference.side_effect = RuntimeError("decoder failure")
        with self.assertRaisesRegex(RuntimeError, "decoder failure"):
            runtime.convert(self.source, self.ref)
        self.assertIsNone(model.flow.spk_embed_affine_layer.condition)
        self.assertIsNone(model.flow.spk_embed_affine_layer.present)

    def test_reject_invalid_waveform_and_incomplete_tokens(self):
        model = self.mock_runtime()
        for bad in (torch.zeros(12000), torch.zeros(26000), torch.full((24000,), torch.nan), torch.zeros(2, 12000)):
            model.hift_inference.return_value = bad, None
            with self.assertRaisesRegex(RuntimeError, "waveform"):
                runtime.convert(self.source, self.ref)
        self.tokens.return_value = np.arange(24)
        with self.assertRaisesRegex(RuntimeError, "token count"):
            runtime.convert(self.source, self.ref)

    def test_loads_only_pinned_data_and_checks_score_order(self):
        runtime._load_model.cache_clear()
        self.addCleanup(runtime._load_model.cache_clear)
        names = sorted(runtime.infer.TARGET_STATIC)
        names.extend(str(n) for n in range(99 - len(names)))
        order = self.root / "conditioning/score_order.json"
        order.parent.mkdir()
        order.write_text(json.dumps({"score_order": names}))
        with (patch("huggingface_hub.hf_hub_download", side_effect=lambda repo, path, **kw: self.root / path) as fetch,
              patch.object(runtime.infer, "load_converter") as converter,
              patch.object(runtime.infer, "load_ears", return_value=(None, None, {"score_names": names}))):
            self.assertIs(runtime._load_model(), runtime._load_model())
            converter.assert_called_once()
            self.assertEqual(fetch.call_count, 7)
            for request in fetch.call_args_list:
                self.assertEqual(request.args[0], "laion/Humaneness-Voice-Converter")
                self.assertIn(Path(request.args[1]).suffix, {".json", ".safetensors"})
                self.assertRegex(request.kwargs["revision"], r"^[a-f0-9]{40}$")
            order.write_text(json.dumps({"score_order": names[::-1]}))
            runtime._load_model.cache_clear()
            with self.assertRaisesRegex(RuntimeError, "out of order"):
                runtime._load_model()
