"""English speech editing with VoiceCraft's original GigaSpeech 830M checkpoint."""

import hashlib
import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.signal import resample_poly

RATE = 16000
FRAME_RATE = 50
HOP = RATE // FRAME_RATE
MAX_SECONDS = 16
_VOICE_REVISION = "472414217688325adc0143884bc5c7ce3b6eb427"
_CONFIG_SHA256 = "1a1987bbcabe8b3566127f60da6f1bfd685f20b2ce07e7b4fd20cc071b0901e0"
_CODEC_REVISION = "52b0f909d652ea016966804767320f13ede39abd"
_CODEC_SHA256 = "caa0c595d4919527a9728d627150aa2a0b15b6d117b21855165851333dc63378"


def _voicecraft(config, weights):
    from models.voicecraft import VoiceCraft

    # Avoid allocating a second copy of the 830M parameters while loading.
    with torch.device("meta"):
        model = VoiceCraft(config=config)
    model.load_state_dict(weights, strict=True, assign=True)
    # These two cached sinusoids are plain tensors outside the state dict.
    for position in (model.text_positional_embedding, model.audio_positional_embedding):
        position.pe = None
        position.extend_pe(torch.empty(1, 4000))
    return model.eval()


def _codec_network():
    from audiocraft.modules.seanet import SEANetDecoder, SEANetEncoder
    from audiocraft.quantization import ResidualVectorQuantizer

    # Architecture from the GigaSpeech 4x2048 checkpoint's xp.cfg.
    # Its codec has no per-clip normalization or scale multiplier.
    common = dict(n_filters=64, n_residual_layers=1, lstm=2, ratios=[8, 5, 4, 2],
                  norm="weight_norm", pad_mode="constant", dimension=128)
    codec = torch.nn.Module()
    codec.encoder = SEANetEncoder(**common)
    codec.decoder = SEANetDecoder(**common)
    codec.quantizer = ResidualVectorQuantizer(dimension=128, n_q=4, bins=2048, kmeans_iters=50)
    return codec.eval()


def _codec(path):
    from omegaconf import DictConfig, ListConfig
    from omegaconf.base import ContainerMetadata, Metadata
    from omegaconf.nodes import AnyNode

    # AudioCraft saved its training configuration alongside best_state.
    # Restrict deserialization to the pinned file and its metadata types.
    with open(path, "rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != _CODEC_SHA256:
            raise RuntimeError("The cached VoiceCraft codec failed its integrity check.")
    metadata = [ContainerMetadata, Metadata, AnyNode, DictConfig, ListConfig, defaultdict, Any, list, int, dict]
    with torch.serialization.safe_globals(metadata):
        package = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    codec = _codec_network()
    codec.load_state_dict(package["best_state"]["model"], strict=True)
    return codec


@lru_cache(maxsize=1)
def _load():
    from data.tokenizer import TextTokenizer
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    tokenizer = TextTokenizer(backend="espeak", language="en-us")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    repo = "pyp1/VoiceCraft_giga830M"
    config = Path(hf_hub_download(repo, "config.json", revision=_VOICE_REVISION)).read_bytes()
    if hashlib.sha256(config).hexdigest() != _CONFIG_SHA256:
        raise RuntimeError("Expected VoiceCraft's GigaSpeech 830M configuration.")
    checkpoint = hf_hub_download(repo, "model.safetensors", revision=_VOICE_REVISION)
    codec_file = hf_hub_download("pyp1/VoiceCraft", "encodec_4cb2048_giga.th", revision=_CODEC_REVISION)
    model = _voicecraft(json.loads(config), load_file(checkpoint)).to(device)
    return tokenizer, model, _codec(codec_file).to(device), device


@torch.inference_mode()
def edit(samples, rate, target_text, start, end):
    """Return only the newly generated 16 kHz samples for the app's timing and splice pass."""
    duration = len(samples) / rate
    if not 0 <= start < end <= duration + 1 / rate or duration > MAX_SECONDS:
        raise ValueError("Choose a timed selection inside a VoiceCraft clip up to 16 seconds long.")
    if not target_text.strip():
        raise ValueError("Provide the desired English transcript for the selected clip.")
    if rate != RATE:
        divisor = math.gcd(rate, RATE)
        samples = resample_poly(samples, RATE // divisor, rate // divisor)

    # The upstream delayed codebook pattern needs a nonempty prefix.
    first, last = round(start * FRAME_RATE), round(end * FRAME_RATE)
    if first == 0:
        samples = np.pad(samples, (HOP, 0))
        first, last = 1, last + 1
    last = max(first + 1, last)
    tokenizer, model, codec, device = _load()
    vocab = model.args.phn2num
    tokens = [vocab[p] for p in tokenizer(target_text.strip())[0] if p in vocab]
    if not tokens or len(tokens) > model.args.text_max_length:
        raise ValueError("Choose a shorter English phrase with some nearby speech for VoiceCraft.")
    audio = torch.as_tensor(samples, dtype=torch.float32, device=device)[None, None]
    codes = codec.quantizer.encode(codec.encoder(audio))
    last = min(last, codes.shape[-1])
    if first >= last:
        raise ValueError("The VoiceCraft edit is shorter than one 20 ms frame.")
    edited = model.inference(
        torch.tensor([tokens], device=device),
        torch.tensor([len(tokens)], device=device),
        codes.transpose(1, 2),
        mask_interval=torch.tensor([[[first, last]]], device=device),
        top_k=40, top_p=1.0, temperature=1.0, stop_repetition=3, kvcache=1,
        silence_tokens=[1388, 1898, 131],
    )
    # VoiceCraft restores the untouched codes on both sides. Decode them
    # together for continuity, then remove the exact prefix and suffix.
    stop = edited.shape[-1] - (codes.shape[-1] - last)
    if stop <= first or (edited < 0).any() or (edited >= 2048).any():
        raise ValueError("VoiceCraft did not produce a usable edit. Include more of the phrase.")
    waveform = codec.decoder(codec.quantizer.decode(edited))
    return waveform[0, 0, first * HOP:stop * HOP].float().cpu().numpy()
