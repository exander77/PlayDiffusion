import io
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
import torch
from fastapi import HTTPException, UploadFile

import runtime
import service


def clip(rate=48000, seconds=1, channels=1):
    samples = .1 * np.sin(np.arange(rate * seconds) * 2 * np.pi * 220 / rate)
    if channels > 1:
        samples = np.stack([samples] * channels, axis=-1)
    stream = io.BytesIO()
    sf.write(stream, samples, rate, format="WAV", subtype="FLOAT")
    stream.seek(0)
    return UploadFile(stream, filename="film.wav")


class VoiceCraftTests(unittest.TestCase):
    def test_bad_audio_and_intervals_fail_before_model_download(self):
        with patch.object(runtime, "_load") as load:
            for audio, start, end in [(clip(), -.1, .2), (clip(), .2, .2), (clip(), .1, 1.2),
                                      (clip(seconds=17), .1, .9), (clip(channels=2), .1, .9),
                                      (UploadFile(io.BytesIO(b"bad")), .1, .2)]:
                with self.subTest(start=start, end=end), self.assertRaises(HTTPException) as error:
                    service.edit(audio, "Good morning.", start, end)
                self.assertEqual(error.exception.status_code, 422)
            load.assert_not_called()

    def test_same_word_uses_the_mask_and_decodes_with_context_before_cropping(self):
        model = Mock(args=SimpleNamespace(phn2num={"ɑ": 0, "ɹ": 5}, text_max_length=400))
        tokenizer = Mock(return_value=[["ɑ", "ɹ"]])
        codec = Mock()
        source = torch.zeros(1, 4, 50, dtype=torch.long)
        codec.quantizer.encode.return_value = source
        # 20 prefix frames, 17 generated frames replacing 10, 20 suffix frames.
        edited = torch.zeros(1, 4, 57, dtype=torch.long)
        model.inference.return_value = edited
        wave = torch.arange(57 * runtime.HOP, dtype=torch.float32) / 20000
        codec.decoder.return_value = wave[None, None, :]
        with patch.object(runtime, "_load", return_value=(tokenizer, model, codec, "cpu")):
            response = service.edit(clip(), "Are we there?", .4, .6, "Are we there?", "we", "we")
        self.assertEqual(response.headers["X-Edit-Scope"], "replacement")
        self.assertEqual(response.media_type, "audio/wav")
        tokenizer.assert_called_once_with("Are we there?")
        self.assertEqual(codec.encoder.call_args.args[0].shape, (1, 1, 16000))
        args, kwargs = model.inference.call_args
        self.assertEqual(args[0].tolist(), [[0, 5]])
        self.assertEqual(args[2].shape, (1, 50, 4))
        self.assertEqual(kwargs["mask_interval"].tolist(), [[[20, 30]]])
        codec.quantizer.decode.assert_called_once_with(edited)
        samples, rate = sf.read(io.BytesIO(response.body), dtype="float32")
        self.assertEqual(rate, 16000)
        np.testing.assert_array_equal(samples, wave[20 * runtime.HOP:37 * runtime.HOP].numpy())

    @torch.no_grad()
    def test_offline_generation_at_both_clip_edges(self):
        # Exercise the actual pinned phonemizer, VoiceCraft editing path
        # and EnCodec modules without downloading either checkpoint.
        from data.tokenizer import TextTokenizer
        from models.voicecraft import VoiceCraft

        torch.manual_seed(9)
        tokenizer = TextTokenizer()
        phrase = "Hello world."
        config = dict(n_codebooks=4, n_special=4, audio_vocab_size=2048, empty_token=2048,
                      eog=2049, audio_pad_token=2050, eos=2051, reduced_eog=1,
                      text_vocab_size=100, text_pad_token=100, d_model=32, audio_embedding_dim=32,
                      audio_embedding_dropout=0, text_embedding_dropout=0, text_positional_embedding_dropout=0,
                      audio_positional_embedding_dropout=0, max_n_spans=3, shuffle_mask_embedding=0,
                      nhead=4, num_decoder_layers=1, trm_dropout=.1, text_max_length=400,
                      phn2num={p: i for i, p in enumerate(tokenizer(phrase)[0])})
        tiny = VoiceCraft(config=config)
        for layer in tiny.predict_layer:
            # Keep sampling deterministic and let the upstream length limit end the span.
            layer[-1].bias.fill_(-100)
            layer[-1].bias[10] = 100
        model = runtime._voicecraft(config, tiny.state_dict())
        codec = runtime._codec_network()
        for layer in codec.quantizer.vq.layers:
            layer._codebook.embed.normal_()
            layer._codebook.inited.fill_(1)
        with patch.object(runtime, "_load", return_value=(tokenizer, model, codec, "cpu")):
            for start, end in ((0., .2), (.8, 1.)):
                response = service.edit(clip(16000), phrase, start, end)
                samples, rate = sf.read(io.BytesIO(response.body), dtype="float32")
                self.assertEqual(rate, runtime.RATE)
                self.assertGreater(samples.std(), 1e-6)
                self.assertEqual(len(samples) % runtime.HOP, 0)
