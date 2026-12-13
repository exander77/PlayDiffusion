"""Coqui XTTS-v2 voice cloning using the maintained coqui-tts runtime."""

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf


LANGUAGES = {
    "English": "en", "Spanish": "es", "French": "fr", "German": "de", "Italian": "it",
    "Portuguese": "pt", "Polish": "pl", "Turkish": "tr", "Russian": "ru", "Dutch": "nl",
    "Czech": "cs", "Arabic": "ar", "Chinese": "zh-cn", "Japanese": "ja", "Hungarian": "hu",
    "Korean": "ko", "Hindi": "hi",
}


@lru_cache(maxsize=1)
def _load_model():
    # Use the same explicit opt-in as Coqui's interactive model manager.
    if os.getenv("COQUI_TOS_AGREED") != "1":
        raise ValueError("XTTS-v2 requires acceptance of its license. Review https://tts-hub.github.io/cpml "
                         "and only if you agree, set COQUI_TOS_AGREED=1 in .env and recreate the xtts service.")

    from huggingface_hub import snapshot_download

    directory = Path(snapshot_download(
        "tts-hub/XTTS-v2",
        revision="345b56f6fbe25cca7103f7f34e471b8fe8e4945f",
        allow_patterns=["LICENSE.txt", "config.json", "model.pth", "vocab.json"],
    ))
    return _restore_model(directory)


def _restore_model(directory):
    import torch
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts

    config = XttsConfig()
    config.load_json(str(directory / "config.json"))
    model = Xtts(config)
    model.load_checkpoint(config, checkpoint_dir=directory, eval=True)
    return model.to("cuda" if torch.cuda.is_available() else "cpu")


def synthesize(text, reference, reference_text, language):
    if language not in LANGUAGES:
        raise ValueError("Choose a supported output language for XTTS-v2.")
    model = _load_model()
    import torch
    from scipy.signal import resample_poly

    # The binary TorchCodec wheel cannot load with ROCm's PyTorch ABI.
    # Use the tensor API and a polyphase resampler for unusual input rates.
    config = model.config
    samples, sr = sf.read(reference, dtype="float32", always_2d=True)
    rate = config.audio.sample_rate
    audio = resample_poly(samples.mean(axis=1), rate, sr)[:int(rate * config.max_ref_len)]
    clip = torch.from_numpy(audio).clamp_(-1, 1).unsqueeze(0).to(model.device)
    if config.sound_norm_refs:
        clip = clip * (.75 / clip.abs().max().clamp_min(1e-8))
    speaker = model.get_speaker_embedding(clip, rate)
    prompt = model.get_gpt_cond_latents(clip, rate, length=config.gpt_cond_len, chunk_length=config.gpt_cond_chunk_len)
    try:
        result = model.inference(
            text, LANGUAGES[language], prompt, speaker, enable_text_splitting=True,
            temperature=config.temperature, length_penalty=config.length_penalty,
            repetition_penalty=config.repetition_penalty, top_k=config.top_k, top_p=config.top_p,
        )
    finally:
        # Coqui stores conditioning and text in the GPT decoder during generation.
        model.gpt.gpt_inference.store_prefix_emb(None)
    return config.audio.output_sample_rate, np.asarray(result["wav"], dtype=np.float32)
