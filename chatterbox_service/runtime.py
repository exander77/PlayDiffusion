"""Local, watermarked Chatterbox voice conversion."""

import threading
from functools import lru_cache
from pathlib import Path

import numpy as np


_inference_lock = threading.Lock()


@lru_cache(maxsize=1)
def _load_model():
    import torch
    from chatterbox.vc import ChatterboxVC
    from huggingface_hub import hf_hub_download

    # Each request supplies its own reference. S3Gen contains the tokenizer,
    # speaker encoder and vocoder, so this is the only checkpoint we need.
    checkpoint = hf_hub_download(
        "ResembleAI/chatterbox",
        filename="s3gen.safetensors",
        revision="5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18",
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return ChatterboxVC.from_local(Path(checkpoint).parent, device=device)


def convert(source, reference):
    import torch

    # generate() sets the model's target voice before tokenizing the source.
    with _inference_lock, torch.inference_mode():
        model = _load_model()
        try:
            wav = model.generate(str(source), target_voice_path=str(reference))
        finally:
            model.ref_dict = None
    samples = wav.squeeze(0).detach().cpu().numpy().astype(np.float32, copy=False)
    if model.sr != 24000 or samples.ndim != 1 or not samples.size or not np.isfinite(samples).all():
        raise ValueError("ChatterboxVC returned an invalid waveform")
    return model.sr, samples
