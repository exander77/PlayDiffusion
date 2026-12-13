import unittest
from unittest.mock import patch

import numpy as np
import torch

import runtime


class QwenRuntimeTests(unittest.TestCase):
    def setUp(self):
        runtime._load_model.cache_clear()
        self.addCleanup(runtime._load_model.cache_clear)

    def test_reference_transcript_controls_cloning_mode_on_each_request(self):
        samples = np.array([-.125, .5])
        with patch.object(runtime, "_load_model") as load:
            generate = load.return_value.generate_voice_clone
            generate.return_value = [samples], 24000
            rate, audio = runtime.synthesize("Hello!", "a.wav", " An example. ", "English")
            generate.assert_called_once_with(
                text="Hello!", ref_audio="a.wav", ref_text="An example.",
                language="English", x_vector_only_mode=False,
            )
            self.assertEqual(rate, 24000)
            self.assertEqual(audio.dtype, np.float32)
            np.testing.assert_array_equal(audio, samples)

            runtime.synthesize("Bonjour!", "b.wav", " ", "Auto")
            generate.assert_called_with(
                text="Bonjour!", ref_audio="b.wav", ref_text=None,
                language="Auto", x_vector_only_mode=True,
            )

    def test_load_once_with_pinned_tokenizer_and_sdpa(self):
        with (patch("huggingface_hub.snapshot_download", return_value="/model") as download,
              patch("qwen_tts.Qwen3TTSModel.from_pretrained") as factory,
              patch.object(torch.cuda, "is_available", return_value=True),
              patch.object(torch.cuda, "is_bf16_supported", return_value=True)):
            self.assertIs(runtime._load_model(), runtime._load_model())
            download.assert_called_once()
            self.assertEqual(download.call_args.args[0], "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
            self.assertRegex(download.call_args.kwargs["revision"], r"^[0-9a-f]{40}$")
            factory.assert_called_once_with(
                "/model", device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa",
            )
