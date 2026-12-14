"""One speech-only CineDub generation using the upstream VTS conditioning path."""

import json
import os
import random
from functools import lru_cache
from pathlib import Path

import numpy as np

from download import CINEDUB, CLIP, FLAN, GEMMA, SYNC, SetupError, local_models

RATE = 16000
CONFIG = Path("stable_audio_tools/configs/model_configs/txt2audio/stable_audio_ours_vt2as_translarge_cleanemb_ap.json")


@lru_cache(maxsize=1)
def _load():
    paths = local_models()
    import torch

    if not torch.cuda.is_available():
        raise SetupError("CineDub requires a visible GPU. Check the ROCm devices on the cinedub service.")
    import inference

    # local_models verifies the exact release hash before Lightning unpickles
    # the official checkpoint. The video encoders are separate pretrained modules.
    weights = inference.load_ckpt_state_dict(str(paths[CINEDUB]), use_ema=False)
    os.environ["CINEDUB_SYNCHFORMER_CKPT"] = str(paths[SYNC])
    os.environ["CINEDUB_CLIP_DIR"] = str(paths[CLIP].parent)
    os.environ["CINEDUB_TEXT_DIRS"] = json.dumps({repo: str(paths[repo].parent) for repo in (FLAN, GEMMA)})

    # Online extraction means extracting features directly from local MP4
    # frames. No model or media network access is needed during synthesis.
    config = json.loads(CONFIG.read_text())
    for item in config["model"]["conditioning"]["configs"]:
        if item["id"] in {"clip_feature", "sync_feature"}:
            item["config"]["online_extract_type"] = {"clip_feature": "mm_clip", "sync_feature": "mm_sync"}[item["id"]]
    model = inference.create_model_from_config(config)
    mismatch = model.load_state_dict(weights, strict=False)
    # Online extraction adds these two pretrained video encoders to the state
    # dict. Require all trainable audio and conditioning weights from CineDub.
    ignored = ("conditioner.conditioners.clip_feature.clip_model.",
               "conditioner.conditioners.sync_feature.synchformer.")
    missing = [key for key in mismatch.missing_keys if not key.startswith(ignored)]
    if missing:
        raise SetupError(f"CineDub checkpoint does not match the model. Missing {missing[0]}.")
    del weights
    return inference, model.to("cuda").eval().requires_grad_(False)


def _condition(api, video, seconds, caption, references):
    row = dict(task="VTS", path=str(video), clip_feature=str(video), sync_feature=str(video),
               seconds_start=0., seconds_total=seconds, text_prompt="clean speech", trans_cap=caption)
    # The upstream CLI's batch helper logs and skips unreadable voices.
    # Load directly so an invalid file cannot silently select a generic voice.
    if len(references) == 1:
        row["audio_prompt"] = api._load_audio_prompt_tensor(str(references[0]))
    elif len(references) == 2:
        row["audio_prompt"] = api._load_multi_audio_prompt_tensor(list(map(str, references)))
    return row


def dub(video, seconds, caption, references, seed):
    api, model = _load()
    import torch

    tokenizer = model.conditioner.conditioners["trans_cap"]
    if len(tokenizer.tokenizer(caption)["input_ids"]) > tokenizer.max_length:
        raise ValueError("The script is too long for CineDub. Shorten the dialogue or acting directions.")
    random.seed(seed)
    np.random.seed(seed)
    with torch.inference_mode():
        row = _condition(api, video, seconds, caption, references)
        audio = api.generate_diffusion_cond(
            model=model, conditioning=[row], steps=100, cfg_scale=7., cfg_interval=(0., 1.),
            batch_size=1, sample_size=10 * RATE, seed=seed, device="cuda",
            sampler_type="dpmpp-2m-sde", sigma_min=.03, sigma_max=1000, callback=None, scale_phi=0.,
        )
        if audio.shape != (1, 1, 10 * RATE):
            raise RuntimeError("Unexpected output dimensions from CineDub.")
        clip = audio[0, 0, :round(seconds * RATE)].float().cpu().numpy()
    if not np.isfinite(clip).all() or clip.std() < 1e-6:
        raise RuntimeError("CineDub returned invalid or silent speech.")
    return clip * (.98 / np.max(np.abs(clip)))
