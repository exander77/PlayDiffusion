"""Use the same Whisper medium features as Amphion without loading an ASR decoder."""

from pathlib import Path
from zipfile import is_zipfile

import torch
import whisper
from whisper.model import AudioEncoder


def load_encoder(device):
    # Whisper's pinned loader checks the published SHA-256 even on cache hits.
    path = whisper._download(whisper._MODELS["medium"], str(Path.home() / ".cache/whisper"), False)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=is_zipfile(path))
    dims = checkpoint["dims"]
    encoder = AudioEncoder(dims["n_mels"], dims["n_audio_ctx"], dims["n_audio_state"],
                           dims["n_audio_head"], dims["n_audio_layer"])
    encoder.load_state_dict({
        name.removeprefix("encoder."): value
        for name, value in checkpoint["model_state_dict"].items() if name.startswith("encoder.")
    })
    return encoder.eval().to(device)
