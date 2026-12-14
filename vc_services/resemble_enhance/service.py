"""Loopback restoration of one converted voice interval with Resemble Enhance."""

import hashlib
import io
import logging
import threading
from functools import cache
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException, Response, UploadFile
from huggingface_hub import hf_hub_download
from resemble_enhance.enhancer.enhancer import Enhancer
from resemble_enhance.enhancer.hparams import HParams
from resemble_enhance.inference import inference

RATE = 44_100
REVISION = "4e3510ce4a8391159f665903544c5150bee7b2cb"
app = FastAPI(title="Resemble Enhance")
_inference_lock = threading.Lock()


def _asset(name, digest):
    path = Path(hf_hub_download("ResembleAI/resemble-enhance", f"enhancer_stage2/{name}", revision=REVISION))
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise RuntimeError(f"Checksum mismatch for Resemble Enhance {name}. Check the Hugging Face cache.")
    return path


@cache
def _load():
    config = _asset("hparams.yaml", "80c3f15bc5a5b2cacf2c698699a0f6599d62911c0d53e1d6dee895c0d7cbaeac")
    weights = _asset(
        "ds/G/default/mp_rank_00_model_states.pt",
        "f9d035f318de3e6d919bc70cf7ad7d32b4fe92ec5cbe0b30029a27f5db07d9d6",
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Enhancer(HParams.from_yaml(config))
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True, mmap=True)["module"])
    model.eval().to(device)
    # Upstream enhance() defaults, including its built-in denoiser.
    model.configurate_(nfe=32, solver="midpoint", lambd=0.5, tau=0.5)
    return model, device


def _restore(samples):
    model, device = _load()
    # Leave room for the denoiser's STFT on short interjections. Trim only
    # the added silence, keeping the original starting sample and duration.
    wav = torch.from_numpy(samples)
    if len(wav) < RATE // 2:
        wav = torch.nn.functional.pad(wav, (0, RATE // 2 - len(wav)))
    with torch.inference_mode():
        # Use the same noise for default and best-fit comparisons. This
        # service only runs one inference at a time in its own process.
        torch.manual_seed(0)
        result, rate = inference(model, wav, RATE, device)
    if rate != RATE or result.ndim != 1 or len(result) != len(wav) or not torch.isfinite(result).all():
        raise RuntimeError("Resemble Enhance returned invalid audio or changed the duration.")
    return result[:len(samples)].cpu().numpy()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/enhance", response_class=Response)
def enhance(audio: UploadFile):
    try:
        with sf.SoundFile(audio.file) as source:
            if source.format not in {"WAV", "WAVEX", "RF64"} or source.channels != 1 or source.samplerate != RATE:
                raise ValueError(f"expected a mono WAV at {RATE} Hz")
            if not 0 < len(source) <= 15 * RATE:
                raise ValueError("expected up to 15 seconds of speech")
            samples = source.read(dtype="float32")
            if len(samples) != len(source) or not np.isfinite(samples).all():
                raise ValueError("incomplete or non-finite audio")
    except (sf.LibsndfileError, ValueError) as error:
        raise HTTPException(422, f"Invalid audio. {error}") from error
    try:
        with _inference_lock:
            output = _restore(samples)
    except Exception as error:
        logging.exception("Resemble Enhance failed")
        raise HTTPException(500, f"Resemble Enhance failed. {error}") from error
    wav = io.BytesIO()
    sf.write(wav, output, RATE, format="WAV", subtype="FLOAT")
    return Response(content=wav.getvalue(), media_type="audio/wav")
