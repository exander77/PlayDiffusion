import unittest
from unittest.mock import Mock

import torch

from playdiffusion.utils.voice_emb import get_voice_embedding


class VoiceEmbeddingTests(unittest.TestCase):
    sample_rate = 10
    clip_size = 30 * sample_rate

    def setUp(self):
        self.mel = Mock()
        self.mel.encode.side_effect = lambda clip: clip
        self.encoder = Mock(dtype=torch.float32, device=torch.device("cpu"))
        self.encoder.side_effect = lambda clip: clip.mean(dim=-1, keepdim=True)

    def embed(self, audio, normalize=True):
        return get_voice_embedding(audio, normalize_audio=normalize, mel_sample_rate=self.sample_rate,
                                   mel=self.mel, voice_encoder=self.encoder)

    def test_chunks_cover_every_sample_at_thirty_and_sixty_second_boundaries(self):
        for boundary in (self.clip_size, 2 * self.clip_size):
            for offset in (-1, 0, 1):
                samples = boundary + offset
                with self.subTest(samples=samples):
                    self.mel.reset_mock()
                    left = torch.arange(1, samples + 1, dtype=torch.float32)
                    audio = torch.stack((left, left + 4))
                    embedding = self.embed(audio, normalize=False)
                    mono = left + 2
                    chunks = [call.args[0] for call in self.mel.encode.call_args_list]
                    expected_count = (samples + self.clip_size - 1) // self.clip_size
                    self.assertEqual(len(chunks), expected_count)
                    self.assertTrue(all(chunk.shape == (1, self.clip_size) for chunk in chunks))
                    combined = torch.cat(chunks, dim=-1)[0]
                    torch.testing.assert_close(combined[:samples], mono)
                    self.assertEqual(combined[samples:].count_nonzero().item(), 0)
                    self.assertEqual(embedding.shape, (1, 1, 1))
                    self.assertAlmostEqual(embedding.item(), mono.sum().item() / len(combined), places=4)

    def test_speech_only_in_last_eleven_seconds_of_long_reference(self):
        silence = torch.zeros(1, self.clip_size)
        speech = torch.full((1, 11 * self.sample_rate), .25)
        embedding = self.embed([silence, speech])
        self.mel.encode.assert_called_once()
        encoded = self.mel.encode.call_args.args[0]
        torch.testing.assert_close(encoded[:, :speech.shape[-1]], torch.ones_like(speech))
        self.assertEqual(encoded[:, speech.shape[-1]:].count_nonzero().item(), 0)
        self.assertAlmostEqual(embedding.item(), 11 / 30)

    def test_silent_partial_chunk_does_not_dilute_valid_embedding(self):
        clip = torch.ones(1, self.clip_size)
        embedding = self.embed([clip, torch.zeros(1, 1)])
        self.mel.encode.assert_called_once()
        self.assertEqual(embedding.item(), 1)
