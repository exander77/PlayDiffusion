"""Resemble AI's DramaBox audio branch for ROCm, with native Perth watermarking."""

from functools import lru_cache

import numpy as np
from huggingface_hub import hf_hub_download, snapshot_download

_DRAMA = "ResembleAI/Dramabox"
_DRAMA_REVISION = "404f967f653fa1170dc15a9d1ddd3fdb9a0a842d"
_GEMMA = "unsloth/gemma-3-12b-it-bnb-4bit"
_GEMMA_REVISION = "826e729dbaeea4ecb143738eed2bcf3539ebf7bf"


@lru_cache(maxsize=1)
def _load():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("DramaBox requires a visible GPU. Check /dev/kfd and /dev/dri.")

    from perth import PerthImplicitWatermarker
    from src.inference_server import TTSServer

    # TTSServer defaults to old training filenames. Both released checkpoints
    # are required even when no reference is supplied.
    dit = hf_hub_download(_DRAMA, "dramabox-dit-v1.safetensors", revision=_DRAMA_REVISION)
    audio = hf_hub_download(_DRAMA, "dramabox-audio-components.safetensors", revision=_DRAMA_REVISION)
    gemma = snapshot_download(_GEMMA, revision=_GEMMA_REVISION,
                              allow_patterns=["*.json", "*.safetensors", "*.jinja", "tokenizer.model"])
    server = TTSServer(checkpoint=dit, full_checkpoint=audio, gemma_root=gemma,
                       device="cuda", dtype="bf16", bnb_4bit=True, compile_model=False)
    return server, PerthImplicitWatermarker()


def synthesize(text, reference, duration, seed):
    import torch
    from src.inference_server import estimate_duration

    server, marker = _load()
    # Pass a pinned local path to the model. The optional RE-USE denoiser
    # would load third-party code and requires extra CUDA dependencies.
    options = dict(voice_ref=reference, denoise_ref=False, seed=seed)
    if not duration and estimate_duration(text) > 45:
        waveform, rate = server.generate_long(text, **options)
    else:
        waveform, rate = server.generate(text, gen_duration=duration, **options)

    # Reproduce upstream's mono watermark step without torchaudio.save, which
    # requires a separate TorchCodec build on the ROCm image.
    mono = waveform.detach().to("cpu").float().mean(dim=0).numpy()
    if mono.ndim != 1 or not np.isfinite(mono).all() or not mono.any():
        raise RuntimeError("DramaBox returned invalid or silent audio.")
    # Perth resamples to 32 kHz and reconstructs whole 320-sample hops.
    # Preserve the last partial hop after any long-form crossfades.
    padded = np.pad(mono, (0, -len(mono) % (rate // 100)))
    with torch.inference_mode():
        output = np.asarray(marker.apply_watermark(padded, sample_rate=rate), dtype=np.float32)
    if output.shape != padded.shape or not np.isfinite(output).all() or not output.any():
        raise RuntimeError("DramaBox watermarking returned invalid audio.")
    return rate, output[:len(mono)]
