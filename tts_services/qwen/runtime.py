"""Reference-conditioned Qwen3-TTS Base synthesis for the local TTS service."""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=1)
def _load_model():
    import torch
    from huggingface_hub import snapshot_download
    from qwen_tts import Qwen3TTSModel

    # Pin the complete snapshot so the text processor and nested speech
    # tokenizer always come from the same revision as the main weights.
    directory = snapshot_download(
        "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        revision="fd4b254389122332181a7c3db7f27e918eec64e3",
        allow_patterns=["*.json", "*.txt", "*.safetensors"],
    )
    gpu = torch.cuda.is_available()
    return Qwen3TTSModel.from_pretrained(
        directory,
        device_map="cuda:0" if gpu else "cpu",
        dtype=torch.float16 if gpu and not torch.cuda.is_bf16_supported() else torch.bfloat16,
        attn_implementation="sdpa",
    )


def synthesize(text, reference, reference_text, language):
    """Use in-context cloning with a transcript, speaker embedding alone otherwise."""
    transcript = (reference_text or "").strip()
    waves, rate = _load_model().generate_voice_clone(
        text=text,
        language=language or "Auto",
        ref_audio=reference,
        ref_text=transcript or None,
        x_vector_only_mode=not transcript,
    )
    (wave,) = waves
    return rate, np.asarray(wave, dtype=np.float32)
