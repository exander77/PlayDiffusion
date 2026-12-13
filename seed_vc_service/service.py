"""Loopback HTTP interface to the Seed-VC v2 inference worker."""

import io
import logging
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile

from runtime import convert


app = FastAPI(title="Seed-VC v2")
logger = logging.getLogger(__name__)


@app.get("/health")
def health():
    return {"status": "ok"}


def _save_wav(upload, directory, name):
    path = Path(directory) / (name + ".wav")
    with path.open("wb") as file:
        shutil.copyfileobj(upload.file, file)
    try:
        with sf.SoundFile(path) as audio:
            if audio.format not in {"WAV", "WAVEX", "RF64"} or not audio.frames:
                raise ValueError("expected a nonempty WAV recording")
            # HuBERT needs one 25 ms window. CAMPPlus needs four overlapping
            # 25 ms filterbank windows at 10 ms intervals for its variance.
            minimum_ms = 25 if name == "source" else 55
            if audio.frames * 1000 < minimum_ms * audio.samplerate:
                raise ValueError(f"{name} must be at least {minimum_ms} ms long")
            for block in audio.blocks(blocksize=65536, dtype="float32"):
                if not np.isfinite(block).all():
                    raise ValueError("waveform contains non-finite samples")
    except (sf.LibsndfileError, ValueError) as error:
        raise HTTPException(422, f"Invalid {name} WAV: {error}") from error
    return path


@app.post("/convert", response_class=Response)
def convert_wav(
    source: Annotated[UploadFile, File()],
    reference: Annotated[UploadFile, File()],
    steps: Annotated[int, Form(ge=1, le=200)] = 30,
    similarity: Annotated[float, Form(ge=0, le=1, allow_inf_nan=False)] = 0.7,
    intelligibility: Annotated[float, Form(ge=0, le=1, allow_inf_nan=False)] = 0.7,
    seed: Annotated[int | None, Form(ge=0, le=2147483647)] = None,
):
    with TemporaryDirectory(prefix="seed-vc-") as directory:
        source_path = _save_wav(source, directory, "source")
        reference_path = _save_wav(reference, directory, "reference")
        try:
            rate, samples = convert(source_path, reference_path, steps, similarity, intelligibility, seed=seed)
        except Exception as error:
            logger.exception("Seed-VC conversion failed")
            raise HTTPException(500, f"Seed-VC conversion failed: {error}") from error
    wav = io.BytesIO()
    sf.write(wav, samples, rate, format="WAV", subtype="FLOAT")
    headers = {"X-Seed-VC-Seed": str(seed)} if seed is not None else {}
    return Response(content=wav.getvalue(), media_type="audio/wav", headers=headers)
