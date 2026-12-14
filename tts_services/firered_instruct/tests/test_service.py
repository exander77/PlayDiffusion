import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch
from fastapi.testclient import TestClient

import service


def wav(samples, rate=16000):
    buffer = io.BytesIO()
    sf.write(buffer, samples, rate, format="WAV", subtype="FLOAT")
    return buffer.getvalue()


class InstructTests(unittest.TestCase):
    def setUp(self):
        service._load_model.cache_clear()
        self.addCleanup(service._load_model.cache_clear)
        self.client = self.enterContext(TestClient(service.app))
        self.samples = .3 * np.sin(np.arange(32000, dtype=np.float32))
        self.request = dict(source_text="I like cats.", target_text="I like dogs.",
                            original="cats", replacement="dogs", start=.9, end=1.6)

    def post(self, clip=None, **changes):
        clip = wav(self.samples) if clip is None else clip
        return self.client.post("/edit", data={**self.request, **changes},
                                files={"audio": ("input.wav", clip, "audio/wav")})

    def test_instruct_checkpoint_and_full_clip_response(self):
        with patch("fireredtts3.core.FireRedTTS3Instruct") as model, \
                patch("huggingface_hub.hf_hub_download") as download:
            download.side_effect = lambda repo, filename, revision: f"/cache/{filename}"
            generate = model.return_value.generate_semantic_edit
            generate.return_value = (torch.from_numpy(self.samples[None]), 24000, "I like DOGS!")
            for _ in range(2):
                result = self.post()
                self.assertEqual(result.status_code, 200)
                self.assertEqual(result.headers["x-edit-scope"], "full")
                rendered, rate = sf.read(io.BytesIO(result.content), dtype="float32")
                self.assertEqual(rate, 24000)
                np.testing.assert_array_equal(rendered, self.samples)
            settings = generate.call_args.kwargs
            self.assertEqual(settings["instruction"], "Replace 'cats' with 'dogs'.")
            self.assertEqual(settings["audio_in_sr"], 16000)
            np.testing.assert_array_equal(settings["audio_in"], self.samples[None])
            self.assertIsNone(settings["seed"])
            model.assert_called_once_with("/cache", use_fasttext=False, use_wetext=False, use_llm_tn=False)
            files = [call.args[1] for call in download.call_args_list]
            self.assertIn("fireredtts3_instruct/model.safetensors", files)
            self.assertNotIn("fireredtts3_base/model.safetensors", files)

    def test_insertion_deletion_repeated_word_and_new_take(self):
        with patch.object(service, "_load_model") as model:
            generate = model.return_value.generate_semantic_edit
            for source, target, old, new, prompt in (
                ("I like cats", "I like big cats", "", "big", "Replace 'I like cats' with 'I like big cats'."),
                ("I like big cats", "I like cats", "big", "", "Delete 'big'."),
                ("go go", "go now", "go", "now", "Replace 'go go' with 'go now'."),
                ("go go", "go go", "go", "go", "Pronounce 'go' clearly without changing the words."),
            ):
                with self.subTest(target=target):
                    generate.return_value = (torch.from_numpy(self.samples[None]), 24000, target)
                    result = self.post(source_text=source, target_text=target, original=old, replacement=new)
                    self.assertEqual(result.status_code, 200)
                    self.assertEqual(generate.call_args.kwargs["instruction"], prompt)

    def test_bad_requests_rejected_before_weights_are_loaded(self):
        with patch.object(service, "_load_model") as model:
            self.assertEqual(self.client.get("/health").json(), {"status": "ok"})
            for clip in (b"bad audio", wav(np.zeros(32000)), wav(np.full(32000, np.nan)),
                         wav(np.zeros((32000, 2))), wav(np.tile(self.samples, 11))):
                self.assertEqual(self.post(clip).status_code, 422)
            for overrides in (dict(start=1.8), dict(end=3.0), dict(target_text=" "),
                              dict(replacement="a" * 455), dict(original="", replacement="")):
                self.assertEqual(self.post(**overrides).status_code, 422)
            model.assert_not_called()

    def test_incorrect_edited_transcript_is_never_returned_for_alignment(self):
        with patch.object(service, "_load_model") as model:
            model.return_value.generate_semantic_edit.return_value = (
                torch.from_numpy(self.samples[None]), 24000, "I like cats."
            )
            result = self.post()
            self.assertEqual(result.status_code, 422)
            self.assertIn("different transcript", result.json()["detail"])

    @torch.inference_mode()
    def test_offline_tiny_instruct_core_and_codec(self):
        # Exercise the actual upstream text and audio generation paths on
        # tiny random weights without downloading any production checkpoints.
        from fireredtts3.llm import fireredtts3_instruct as backend
        from fireredtts3.redae.redae import RedAE, RedAEConfig

        with tempfile.TemporaryDirectory() as tmp, \
                patch.dict(backend.Qwen3_1_7B_ConfigDict, hidden_size=32, intermediate_size=64,
                           num_attention_heads=2, num_key_value_heads=2, num_hidden_layers=1,
                           head_dim=16, vocab_size=256, bos_token_id=1, eos_token_id=2), \
                patch.multiple(backend, CHATML_LATENT_IN_PAD_ID=3, TEXT_EOT_ID=4, AUDIO_SOS_ID=5), \
                patch.object(backend, "load_text_tokenizer") as tokenizer:
            root = Path(tmp)
            (root / "text_tokenizer").mkdir()
            tokenizer.return_value.return_value = {"input_ids": [1, 3, 2]}
            tokenizer.return_value.decode.return_value = "I like dogs."
            RedAE(RedAEConfig(
                enc_hidden_size=32, enc_intermediate_size=64, enc_num_attention_heads=2,
                enc_num_hidden_layers=1, enc_downsample_num_hidden_layers=1, dec_hidden_size=32,
                dec_intermediate_size=64, dec_num_attention_heads=2, dec_num_hidden_layers=1,
            )).save_pretrained(root / "redae")
            backend.FireRedTTS3InstructCore(backend.FireRedTTS3InstructCoreConfig(
                patch_encoder_depth=1, patch_encoder_hidden_size=32, patch_encoder_num_heads=2,
                dit_depth=1, dit_hidden_size=32, dit_num_heads=2,
            )).save_pretrained(root / "fireredtts3_instruct")
            model = backend.FireRedTTS3Instruct(tmp)
            self.assertEqual(model.tts_core.backbone_llm.config._attn_implementation, "sdpa")
            model.tts_core.stop_head.weight.zero_()
            model.tts_core.stop_head.bias.fill_(1)
            scores = torch.zeros(1, 256, device=model.device)
            scores[:, 4] = 1  # stop at the first text token
            with patch.object(model.tts_core.backbone_llm.lm_head, "forward", return_value=scores):
                audio, rate, text = model.generate_semantic_edit(
                    "Replace 'cats' with 'dogs'.", torch.randn(1, 7680), 24000, n_timesteps=2)
            self.assertEqual((rate, text), (24000, "I like dogs."))
            self.assertTrue(audio.numel() and torch.isfinite(audio).all())
