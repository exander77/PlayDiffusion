import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Union, List

from playdiffusion.models.mel_spectrogram.mel import MelSpectrogram
from playdiffusion.utils.voice_resource import VoiceResource
from playdiffusion.models.model_manager import PlayDiffusionModelManager

@torch.inference_mode()
def get_voice_embeddings(
    mm: PlayDiffusionModelManager,
    voice_resource: VoiceResource,
):
    # Load and use the encoder on the caller's stream. The vocoder consumes
    # its result on that same stream, including on the first lazy load.
    encoder = mm.voice_encoder
    audio = voice_resource.get_audio(sample_rate=encoder.mel_sample_rate)
    voice_emb = encoder.get_voice_embedding(audio)
    if not torch.isfinite(voice_emb).all():
        raise ValueError("Non-finite voice embedding")
    vocoder = mm.vocoder
    assert vocoder.cond_emb_type == "ar_emb_no_gain"
    return voice_emb, voice_emb.to(vocoder.dtype)

@torch.no_grad()
def get_voice_embedding(
    audio: Optional[Union[torch.Tensor, List[torch.Tensor]]],
    normalize_audio: bool = True,
    clip_duration: float = 30.0,
    uncond_speech: Optional[torch.Tensor] = None,
    mel_sample_rate: int = 24000,
    voice_encoder: nn.Module = None,
    mel: MelSpectrogram = None,
):
    """Compute voice embedding for given speech, or return the unconditional voice embedding if no speech is given.

    Args:
        audio: The speech audio tensor(s) in mel_sample_rate, 30s recommended.
        normalize_audio (bool, optional): Whether to normalize the audio. Defaults to True.
        clip_duration (float, optional): The duration of the audio clip in seconds. Defaults to 30.0.
        uncond_speech: The unconditional voice embedding. (1, 1024)
        mel_sample_rate (int, optional): The sample rate of the mel spectrogram. Defaults to 24000.
        voice_encoder (nn.Module, optional): The voice encoder model. Defaults to None.
        mel (MelSpectrogram, optional): The mel spectrogram model. Defaults to None.

    Returns:
        torch.Tensor: The voice embedding. (B, 1, 1024)
    """
    if audio is None and uncond_speech is not None:
        return uncond_speech.squeeze(0)

    if isinstance(audio, list):
        audio = torch.cat(audio, dim=1)

    # make sure audio is floating point
    assert torch.is_floating_point(audio), f"Audio must be floating point, got {audio.dtype}"

    if audio.ndim == 2:
        audio = audio[None]

    if audio.shape[1] != 1:
        audio = audio.mean(1, keepdim=True)

    clip_size = int(mel_sample_rate * clip_duration)
    if clip_size < 1:
        raise ValueError("A voice-embedding clip must contain at least one sample")
    padding = (-audio.shape[-1]) % clip_size
    if padding:
        audio = F.pad(audio, (0, padding))
    audio = audio.reshape(-1, 1, clip_size)
    audio = audio.to(voice_encoder.dtype).to(voice_encoder.device)

    embs = []
    for i, clip in enumerate(audio):
        peak = clip.abs().max()
        if peak == 0:
            print(f"Zero audio in chunk {i}. Skipping.")
            continue

        if normalize_audio:
            clip = clip / peak

        if clip.isnan().any():
            print(f"NaN in audio in chunk {i}. Skipping.")
            continue

        mel_spectogram = mel.encode(clip)

        emb = voice_encoder(mel_spectogram)
        if emb.isnan().any():
            print(f"NaN in voice embedding in chunk {i}. Skipping.")
            continue
        embs.append(emb)

    if len(embs) == 0:
        raise ValueError("No valid voice embeddings were computed")

    emb = torch.cat(embs, dim=0)

    if audio.shape[0] > 1:
        emb = torch.mean(emb, dim=0, keepdim=True)

    # (B, 1024) -> (B, 1, 1024)
    emb = emb.unsqueeze(1)

    return emb
