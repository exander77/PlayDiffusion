"""Local Seed-VC v2 timbre converter. The first conversion loads the model."""

import threading
from functools import lru_cache
from pathlib import Path

import numpy as np


_inference_lock = threading.Lock()


@lru_cache(maxsize=1)
def _load_model():
    import torch
    from huggingface_hub import hf_hub_download, snapshot_download
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    config = OmegaConf.load(Path(__file__).with_name("configs") / "v2" / "vc_wrapper.yaml")
    # These three networks participate only in upstream's optional style conversion.
    config.ar = None
    config.ar_length_regulator = None
    config.content_extractor_narrow = None
    config.content_extractor_wide.ssl_model_name = snapshot_download(
        "facebook/hubert-large-ll60k",
        revision="ff022d095678a2995f3c49bab18a96a9e553f782",
        allow_patterns=["config.json", "preprocessor_config.json", "pytorch_model.bin"],
    )
    config.content_extractor_wide.tokenizer_name = snapshot_download(
        "openai/whisper-small",
        revision="973afd24965f72e36ca33b3055d56a652f456b4d",
        allow_patterns=["*.json", "merges.txt"],
    )
    config.vocoder.pretrained_model_name_or_path = snapshot_download(
        "nvidia/bigvgan_v2_22khz_80band_256x",
        revision="633ff708ed5b74903e86ff1298cf4a98e921c513",
        allow_patterns=["config.json", "bigvgan_generator.pt"],
    )
    model = instantiate(config)

    def checkpoint(repo, revision, filename):
        path = hf_hub_download(repo, filename=filename, revision=revision)
        return torch.load(path, map_location="cpu", weights_only=True)

    cfm = checkpoint("Plachta/Seed-VC", "257283f9f41585055e8f858fba4fd044e5caed6e", "v2/cfm_small.pth")["net"]
    model.cfm.load_state_dict(model.strip_prefix(cfm["cfm"]), strict=False)
    model.cfm_length_regulator.load_state_dict(model.strip_prefix(cfm["length_regulator"]), strict=False)
    del cfm
    # The light quantizer checkpoint deliberately omits the pretrained HuBERT.
    model.content_extractor_wide.load_state_dict(checkpoint(
        "Plachta/ASTRAL-quantization", "4a2e9679f76eb03753adc8c503e3c23bb9c22f26", "bsq2048/bsq2048_light.pth",
    ), strict=False)
    model.style_encoder.load_state_dict(checkpoint(
        "funasr/campplus", "e4b6ede7ce16997aff4ae69fbca1f0175e2afede", "campplus_cn_common.bin",
    ), strict=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return model.eval().to(device), device


def convert(source, reference, steps, similarity, intelligibility=0.7, *, seed=None):
    import torch

    # The generator must finish under the lock, including the first model load.
    with _inference_lock:
        model, device = _load_model()
        # Set the diffusion noise after model loading, which itself consumes
        # random numbers. Leave the stream for ordinary random takes intact.
        gpu = torch.device(device).type == "cuda"
        with torch.random.fork_rng(devices=[device] if gpu else [], enabled=seed is not None):
            if seed is not None:
                torch.random.default_generator.manual_seed(seed)
                if gpu:
                    torch.cuda.manual_seed(seed)
            (_, (rate, samples)), = model.convert_voice_with_streaming(
                source_audio_path=str(source),
                target_audio_path=str(reference),
                diffusion_steps=steps,
                length_adjust=1.0,
                intelligebility_cfg_rate=intelligibility,
                similarity_cfg_rate=similarity,
                convert_style=False,
                anonymization_only=False,
                device=device,
                dtype=torch.float32,
                stream_output=False,
            )
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim != 1 or not samples.size or not np.isfinite(samples).all():
        raise ValueError("Seed-VC returned invalid waveform samples")
    return rate, samples
