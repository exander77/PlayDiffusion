"""Style-preserving Vevo2 voice conversion using only the flow-matching stage."""

from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf


RATE = 24000
_TOKEN = 1920  # one 12.5 Hz content-style token, or four mel frames
_FM = "acoustic_modeling/fm_emilia101k_singnet7k_repa"
_TOKENIZER = "tokenizer/contentstyle_fvq16384_12.5hz"


@lru_cache(maxsize=1)
def _load_model():
    import torch
    from huggingface_hub import snapshot_download
    from models.svc.vevo2.vevo2_utils import Vevo2InferencePipeline

    # Skip the autoregressive model, text-conditioning branch, discriminator
    # and training state. No transcript is used to generate speech here.
    root = Path(snapshot_download(
        "RMSnow/Vevo2", revision="2674843cbaa50aa89ee7ccaf5bb15d6ccf46c6c8",
        allow_patterns=[
            f"{_TOKENIZER}/model.safetensors",
            f"{_FM}/config.json", f"{_FM}/model.safetensors", f"{_FM}/whisper_stats.pt",
            "vocoder/config.json", "vocoder/model.safetensors",
        ],
    ))
    return Vevo2InferencePipeline(
        content_style_tokenizer_ckpt_path=str(root / _TOKENIZER),
        fmt_cfg_path=str(root / _FM / "config.json"),
        fmt_ckpt_path=str(root / _FM),
        vocoder_cfg_path=str(root / "vocoder/config.json"),
        vocoder_ckpt_path=str(root / "vocoder"),
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    )


def _align(path, destination):
    # Prompt mel length is subtracted from the joint token sequence. Align
    # both inputs separately, so a partial reference token cannot shift speech.
    audio, rate = sf.read(path, dtype="float32")
    if rate != RATE or audio.ndim != 1 or not 0 < len(audio) <= RATE * 30:
        raise ValueError("Vevo2 requires up to 30 seconds of mono 24 kHz audio.")
    if len(audio) % _TOKEN:
        sf.write(destination, np.pad(audio, (0, -len(audio) % _TOKEN)), RATE, subtype="FLOAT")
        path = destination
    return str(path), len(audio)


def convert(source, reference):
    import torch

    with TemporaryDirectory(prefix="vevo2-") as directory:
        source_path, count = _align(source, Path(directory) / "source.wav")
        reference_path, _ = _align(reference, Path(directory) / "reference.wav")
        model = _load_model()
        with torch.inference_mode():
            output = model.inference_fm(
                src_wav_path=source_path, timbre_ref_wav_path=reference_path,
                use_pitch_shift=False, flow_matching_steps=32,
            )
    samples = output.squeeze(0).float().cpu().numpy()
    if samples.ndim != 1 or len(samples) != count + (-count % _TOKEN) or not np.isfinite(samples).all():
        raise RuntimeError("Vevo2 returned an invalid waveform or changed the number of frames.")
    return RATE, samples[:count]
