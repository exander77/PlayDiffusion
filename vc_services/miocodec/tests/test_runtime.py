import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

import runtime


class MioCodecTests(unittest.TestCase):
    def test_context_decodes_separate_tokens_then_returns_only_the_source(self):
        source = torch.linspace(-1, 1, 2 * runtime.FRAME - 17)
        for tokens in (25, 82):
            with self.subTest(reference_tokens=tokens):
                target = torch.full((tokens * runtime.FRAME,), .5)
                ref = torch.arange(tokens)[:, None]
                src = torch.tensor([[-2], [-1]])
                identity = torch.tensor([.7])
                model = Mock()
                model.encode.side_effect = [Mock(content_embedding=src),
                                            Mock(content_embedding=ref, global_embedding=identity)]
                model.decode.side_effect = lambda **kwargs: kwargs["content_embedding"].flatten().repeat_interleave(
                    runtime.FRAME)
                with patch.object(runtime, "_load_model", return_value=(model, "cpu")), \
                        patch.object(runtime, "load_audio", side_effect=[source, target]):
                    rate, output = runtime.convert("speech.wav", "target.wav", reference_context=True)
                self.assertEqual(rate, 44100)
                self.assertEqual(len(output), len(source))
                np.testing.assert_array_equal(output, src.flatten().repeat_interleave(runtime.FRAME)[:len(source)])
                count = min(tokens, 50)
                kwargs = model.decode.call_args.kwargs
                self.assertIs(kwargs["global_embedding"], identity)
                self.assertEqual(kwargs["target_audio_length"], (2 * count + 2) * runtime.FRAME)
                self.assertTrue(torch.equal(kwargs["content_embedding"], torch.cat([ref[-count:], src, ref[:count]])))
                model.voice_conversion.assert_not_called()

    def test_voice_conversion_pads_only_end_and_crops_to_input_samples(self):
        target = torch.full((44101,), .5)
        for length, expected in ((1764, 1764), (1771, 3528), (44100, 44100)):
            with self.subTest(length=length):
                source = torch.linspace(-1, 1, length)
                model = Mock()
                model.voice_conversion.side_effect = lambda speech, ref: speech * ref[0]
                with (patch.object(runtime, "_load_model", return_value=(model, "cpu")),
                      patch.object(runtime, "load_audio", side_effect=[source, target])):
                    rate, output = runtime.convert("speech.wav", "target.wav")
                speech, ref = model.voice_conversion.call_args.args
                self.assertEqual(len(speech), expected)
                self.assertTrue(torch.equal(ref, target))
                self.assertFalse(speech[length:].any())
                self.assertEqual(rate, 44100)
                self.assertEqual(output.dtype, np.float32)
                np.testing.assert_array_equal(output, source.numpy() * .5)

    def test_reject_short_decoder_output_even_with_partial_last_token(self):
        model = Mock()
        model.voice_conversion.return_value = torch.ones(1764)
        with (patch.object(runtime, "_load_model", return_value=(model, "cpu")),
              patch.object(runtime, "load_audio", side_effect=[torch.ones(1765), torch.ones(44100)]),
              self.assertRaisesRegex(RuntimeError, "number of samples")):
            runtime.convert("speech.wav", "target.wav")

    def test_load_once_with_pinned_wave_decoder_and_cpu_fallback(self):
        runtime._load_model.cache_clear()
        self.addCleanup(runtime._load_model.cache_clear)
        with (patch.object(torch.cuda, "is_available", return_value=False),
              patch.object(runtime.MioCodecModel, "from_pretrained") as factory):
            factory.return_value.config.sample_rate = 44100
            factory.return_value.config.use_wave_decoder = True
            self.assertIs(runtime._load_model(), runtime._load_model())
            factory.assert_called_once()
            self.assertEqual(factory.call_args.args, ("Aratako/MioCodec-25Hz-44.1kHz-v2",))
            self.assertRegex(factory.call_args.kwargs["revision"], r"^[a-f0-9]{40}$")
            factory.return_value.eval.return_value.to.assert_called_once_with(torch.device("cpu"))
