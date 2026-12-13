"""Reference-conditioned Chatterbox Multilingual with the official Perth watermark."""

import re
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=1)
def _load_model():
    import torch
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    from huggingface_hub import snapshot_download

    directory = snapshot_download(
        "ResembleAI/chatterbox",
        revision="5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18",
        allow_patterns=["ve.pt", "s3gen.pt", "t3_mtl23ls_v2.safetensors",
                        "grapheme_mtl_merged_expanded_v1.json", "Cangjie5_TC.json"],
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return ChatterboxMultilingualTTS.from_local(directory, device=device)


def _phrases(text, code):
    # Upstream caps speech at 1000 tokens (~40 seconds). Allow for the
    # additional pronunciation tokens of Chinese, Korean and Japanese.
    text = " ".join(text.split())
    limit = 80 if code in {"zh", "ja", "ko"} else 240
    while len(text) > limit:
        ends = re.finditer(r"""[。！？]|[.!?؟।]["'’”]?(?=\s)""", text[:limit + 1])
        ends = [match.end() for match in ends if match.end() <= limit]
        end = ends[-1] if ends else text.rfind(" ", 0, limit + 1)
        if end <= 0:
            if code not in {"zh", "ja", "ko"}:
                raise ValueError("Chatterbox Multilingual needs a space between words in long passages.")
            end = limit
        yield text[:end].strip()
        text = text[end:].lstrip()
    if text:
        yield text


def synthesize(text, reference, reference_text, language):
    import torch
    from chatterbox.mtl_tts import SUPPORTED_LANGUAGES

    code = next((key for key, name in SUPPORTED_LANGUAGES.items() if name == language), None)
    if not code:
        raise ValueError("Choose a supported Chatterbox Multilingual output language.")
    phrases = list(_phrases(text, code))
    if not phrases:
        raise ValueError("Enter text to synthesize.")
    model = _load_model()
    parts = []
    with torch.inference_mode():
        try:
            # The shared server serializes calls. Only retain speaker state
            # across phrases of this request.
            model.prepare_conditionals(reference)
            for phrase in phrases:
                wave = model.generate(phrase, language_id=code)
                parts.append(wave.squeeze(0).detach().cpu().numpy())
        finally:
            model.conds = None
    return model.sr, np.concatenate(parts).astype(np.float32, copy=False)
