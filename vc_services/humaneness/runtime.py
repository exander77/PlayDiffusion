"""Single-take LAION Humaneness conversion. See NOTICE.md for attribution."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

import infer


RATE = 24000
FRAME = RATE // 25
SUPPORTS_HUMANENESS = True
_REPO = "laion/Humaneness-Voice-Converter"
_REVISION = "735e5e5f9fad9ed444ff953ad73f9719f8079588"


@lru_cache(maxsize=1)
def _load_model():
    from huggingface_hub import hf_hub_download

    # Only load data from the cache. Both Python modules are pinned in the image.
    root = Path(hf_hub_download(_REPO, "model.safetensors", revision=_REVISION)).parent
    for filename in (
        "conditioning/score_order.json",
        "conditioning/ears-medium/classes.json",
        "conditioning/ears-medium/training_normalization.json",
        "conditioning/ears-medium/medium/config.json",
        "conditioning/ears-medium/medium/preprocessor_config.json",
        "conditioning/ears-medium/medium/model.safetensors",
    ):
        hf_hub_download(_REPO, filename, revision=_REVISION)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = infer.load_converter(root, device)
    ears = infer.load_ears(root / "conditioning/ears-medium", device)
    names = json.loads((root / "conditioning/score_order.json").read_text())["score_order"]
    predicted = [name.removeprefix("emo_").removeprefix("vn_").removesuffix("_reg")
                 for name in ears[2]["score_names"][:99]]
    if len(names) != 99 or names != predicted:
        raise RuntimeError("Humaneness conditioning scores are out of order.")
    return model, ears, [names.index(name) for name in infer.TARGET_STATIC], device


@torch.inference_mode()
def convert(source, reference, *, humaneness_seed=0):
    """Called under the service lock because conditioning lives on the model."""
    if type(humaneness_seed) is not int or not 0 <= humaneness_seed <= 2147483647:
        raise ValueError("Humaneness seed must be an integer between 0 and 2147483647.")
    speech, rate = sf.read(source, dtype="float32")
    target, target_rate = infer.read_audio(reference)
    if (rate != RATE or target_rate != RATE or speech.ndim != 1 or not 0 < len(speech) <= 30 * RATE
            or not np.isfinite(speech).all()):
        raise ValueError("Humaneness expects mono 24 kHz speech up to 30 seconds.")
    # S3 requires at least 25 tokens. Complete the last frame on the right so
    # the caller's onset and sample count stay fixed, including one-word edits.
    length = len(speech)
    speech = np.pad(speech, (0, max(RATE - length, -length % FRAME)))
    model, ears, static, device = _load_model()
    scores, voice = infer.ears_scores([speech, target], *ears, device)
    # Copy the target's static vocal attributes, leaving delivery on the source.
    scores[static] = voice[static]
    prompt = infer.make_reference(model, infer.resample(target, RATE, 16000), target, device)
    codes = infer.tokenize_waveform(model.tokenizer, infer.resample(speech, RATE, 16000))
    if not 25 <= len(codes) <= 750:
        raise RuntimeError("Humaneness produced an unsupported source token count.")

    projection = model.flow.spk_embed_affine_layer
    try:
        projection.condition = torch.from_numpy(scores[None]).to(device)
        projection.present = torch.ones_like(projection.condition)
        torch.manual_seed(humaneness_seed)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            mel = model.flow_inference(speech_tokens=torch.from_numpy(codes[None]).to(device),
                                       ref_dict=prompt, n_cfm_timesteps=10, finalize=True)
            generated, _ = model.hift_inference(mel)
    finally:
        projection.condition = projection.present = None
    samples = generated.float().cpu().numpy().squeeze()
    if (samples.ndim != 1 or not length <= len(samples) <= len(speech) + FRAME
            or not np.isfinite(samples).all()):
        raise RuntimeError("Humaneness returned an invalid waveform or duration.")
    return RATE, samples[:length]
