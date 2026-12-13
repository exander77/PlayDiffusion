"""Zero-shot voice cloning with the multilingual FireRedTTS3 Base checkpoint."""

from functools import lru_cache
from pathlib import Path

import soundfile as sf


@lru_cache(maxsize=1)
def _load_model():
    from fireredtts3.core import FireRedTTS3
    from huggingface_hub import hf_hub_download

    # Explicit file IDs allow an offline restart without requesting a tree
    # listing or downloading the separate Instruct checkpoint.
    filenames = (
        "campp/campplus_voxceleb.bin",
        "text_tokenizer/tokenizer.json", "text_tokenizer/tokenizer_config.json", "text_tokenizer/vocab.json",
        "redae/config.json", "redae/model.safetensors",
        "fireredtts3_base/config.json", "fireredtts3_base/model.safetensors",
    )
    for filename in filenames:
        path = hf_hub_download("FireRedTeam/FireRedTTS3", filename, revision="dcf1bdcd1b8b25b382fa84c3e34eb82e3054a610")
    return FireRedTTS3(str(Path(path).parents[1]), use_fasttext=False, use_wetext=False, use_llm_tn=False)


def synthesize(text, reference, reference_text, language):
    import torch
    from fireredtts3.utils.text_tokenizer import MULTI_LANG_TAGS

    if not reference_text or not reference_text.strip():
        raise ValueError("Provide the transcript of the reference voice for FireRedTTS3.")
    if f"<|{language}|>" not in MULTI_LANG_TAGS:
        raise ValueError("Select a supported output language for FireRedTTS3.")

    audio, rate = sf.read(reference, dtype="float32", always_2d=True)
    # Upstream directly concatenates the two strings before tokenization.
    # Keep the final prompt word distinct from the first synthesized word.
    if reference_text[-1].isalnum() and language not in {"Chinese", "Cantonese", "Japanese", "Thai"}:
        reference_text += " "
    samples, output_rate = _load_model().generate(
        text=text,
        language=language,
        prompt_text=reference_text,
        prompt_audio=torch.from_numpy(audio.mean(axis=1)).unsqueeze(0),
        prompt_audio_sr=rate,
        do_tn=False,
        seed=None,
    )
    return output_rate, samples.squeeze(0).float().cpu().numpy()
