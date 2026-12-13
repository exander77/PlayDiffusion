import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

import runtime


class FireRedTests(unittest.TestCase):
    def test_validate_reference_and_language_before_downloading(self):
        with patch.object(runtime, "_load_model") as load:
            for transcript, language in (("", "English"), ("hello", "Auto"), ("hello", "Unknown")):
                with self.assertRaises(ValueError):
                    runtime.synthesize("Good morning", "reference.wav", transcript, language)
            load.assert_not_called()

    def test_reuse_base_and_pass_reference_transcript_and_language(self):
        audio = np.sin(np.arange(32000, dtype=np.float32)) * .2
        runtime._load_model.cache_clear()
        self.addCleanup(runtime._load_model.cache_clear)
        with tempfile.TemporaryDirectory() as tmp, patch("fireredtts3.core.FireRedTTS3") as model, \
                patch("huggingface_hub.hf_hub_download") as download:
            download.side_effect = lambda repo, filename, revision: str(Path(tmp) / filename)
            path = Path(tmp) / "reference.wav"
            sf.write(path, audio, 16000, subtype="FLOAT")
            model.return_value.generate.return_value = (torch.tensor([[0.5, 0.125]]), 24000)
            for language, phrase, prompt in (("English", "Hello.", "How are you"), ("Czech", "Štěpán.", "Dobrý den.")):
                rate, samples = runtime.synthesize(phrase, path, prompt, language)
                self.assertEqual(rate, 24000)
                np.testing.assert_array_equal(samples, np.array([.5, .125], dtype=np.float32))
                kwargs = model.return_value.generate.call_args.kwargs
                self.assertEqual(kwargs["language"], language)
                self.assertEqual(kwargs["text"], phrase)
                self.assertEqual(kwargs["prompt_text"], "How are you " if language == "English" else prompt)
                self.assertIsNone(kwargs["seed"])
                self.assertEqual(kwargs["prompt_audio_sr"], 16000)
                np.testing.assert_array_equal(kwargs["prompt_audio"], audio[None])
            model.assert_called_once_with(tmp, use_fasttext=False, use_wetext=False, use_llm_tn=False)
            files = [call.args[1] for call in download.call_args_list]
            self.assertEqual(len(files), len(set(files)))
            self.assertIn("fireredtts3_base/model.safetensors", files)
            self.assertNotIn("fireredtts3_instruct/model.safetensors", files)

    @torch.inference_mode()
    def test_small_offline_cpu_generation_with_patched_attention(self):
        from fireredtts3.llm.fireredtts3_base import (
            FireRedTTS3BaseCore, FireRedTTS3BaseCoreConfig, Qwen3_1_7B_ConfigDict,
        )
        from fireredtts3.redae.redae import RedAE, RedAEConfig

        # Exercise the actual pinned encoder, autoregressive model and decoder
        # on tiny, randomly initialized checkpoints without network access.
        codec = RedAE(RedAEConfig(
            enc_hidden_size=32, enc_intermediate_size=64, enc_num_attention_heads=2,
            enc_num_hidden_layers=1, enc_downsample_num_hidden_layers=1, dec_hidden_size=32,
            dec_intermediate_size=64, dec_num_attention_heads=2, dec_num_hidden_layers=1,
        )).eval()
        with patch.dict(Qwen3_1_7B_ConfigDict, hidden_size=32, intermediate_size=64, head_dim=16,
                        num_attention_heads=2, num_key_value_heads=2, num_hidden_layers=1,
                        vocab_size=256, bos_token_id=1, eos_token_id=2):
            core = FireRedTTS3BaseCore(FireRedTTS3BaseCoreConfig(
                patch_encoder_depth=1, patch_encoder_hidden_size=32, patch_encoder_num_heads=2,
                dit_depth=1, dit_hidden_size=32, dit_num_heads=2,
            ))
            with tempfile.TemporaryDirectory() as tmp:
                core.save_pretrained(tmp)
                core = FireRedTTS3BaseCore.from_pretrained(tmp, dtype=torch.bfloat16)
        self.assertEqual(core.backbone_llm.config._attn_implementation, "sdpa")
        prompt = codec.encode(torch.randn(1, 7680), 24000)
        result = core.generate(torch.randn(1, 512), torch.tensor([[2, 3, 4]]), prompt,
                               max_gen_steps=2, n_timesteps=2)
        wave, rate = codec.decode(result)
        self.assertEqual((rate, wave.shape), (24000, (1, 15360)))
        self.assertTrue(torch.isfinite(wave).all())
