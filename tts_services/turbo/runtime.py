"""English Chatterbox Turbo synthesis with the official Perth watermark."""

import re
from functools import lru_cache

import numpy as np
import soundfile as sf


@lru_cache(maxsize=1)
def _load_model():
    import torch
    from chatterbox.tts_turbo import ChatterboxTurboTTS
    from huggingface_hub import snapshot_download

    directory = snapshot_download(
        "ResembleAI/chatterbox-turbo",
        revision="749d1c1a46eb10492095d68fbcf55691ccf137cd",
        allow_patterns=["*.json", "merges.txt", "ve.safetensors", "s3gen_meanflow.safetensors",
                        "t3_turbo_v1.safetensors"],
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return ChatterboxTurboTTS.from_local(directory, device=device)


def _phrases(text):
    # Turbo can emit up to 1000 speech tokens (~40 seconds) per call.
    # Prefer sentence boundaries, allowing room for slow delivery and vocal tags.
    text = " ".join(text.split())
    limit = 240
    while len(text) > limit:
        window = text[:limit + 1]
        boundaries = list(re.finditer(r"""[.!?]["'’”]?\s""", window))
        end = boundaries[-1].end() if boundaries else window.rfind(" ")
        if end <= 0:
            raise ValueError("Chatterbox Turbo needs a space between words in long passages.")
        yield text[:end].strip()
        text = text[end:].lstrip()
    if text:
        yield text


def synthesize(text, reference, reference_text, language):
    if language not in {"Auto", "English"}:
        raise ValueError("Chatterbox Turbo supports English only.")
    if sf.info(reference).duration <= 5:
        raise ValueError("Chatterbox Turbo requires more than five seconds of reference speech.")
    phrases = list(_phrases(text))
    if not phrases:
        raise ValueError("Enter text to synthesize.")

    import torch

    model = _load_model()
    parts = []
    with torch.inference_mode():
        try:
            # The shared service serializes requests. Reuse this speaker only
            # within the request, even if a later phrase fails.
            model.prepare_conditionals(reference, exaggeration=0.0)
            for phrase in phrases:
                wave = model.generate(phrase)
                parts.append(wave.squeeze(0).detach().cpu().numpy())
        finally:
            model.conds = None
    return model.sr, np.concatenate(parts).astype(np.float32, copy=False)
