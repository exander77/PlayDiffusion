"""Loopback synthesis service for DramaBox's optional reference and prompt controls."""

import io
import logging
import threading
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile

import runtime

app = FastAPI(title="DramaBox synthesis")
_lock = threading.Lock()


@app.get("/health")
def health():
    return {"status": "ok"}


def _reference(upload, directory):
    if upload is None:
        return None
    path = Path(directory) / "reference.wav"
    try:
        with sf.SoundFile(upload.file) as audio:
            if audio.format not in {"WAV", "WAVEX"} or audio.channels != 1:
                raise ValueError("Expected a mono WAV file.")
            if not 8000 <= audio.samplerate <= 192000 or not 3 <= len(audio) / audio.samplerate <= 30:
                raise ValueError("Choose 3–30 seconds of reference audio.")
            # TTSServer uses the first 10 seconds, repeating shorter samples.
            count = min(len(audio), 10 * audio.samplerate)
            samples = audio.read(count, dtype="float32")
            if len(samples) != count or not np.isfinite(samples).all() or samples.std() < 1e-5:
                raise ValueError("Choose a reference with audible speech in the first 10 seconds.")
            sf.write(path, samples, audio.samplerate, subtype="FLOAT")
    except (sf.LibsndfileError, ValueError) as error:
        raise HTTPException(422, f"Invalid reference audio. {error}") from error
    return str(path)


@app.post("/synthesize", response_class=Response)
def synthesize(
    text: Annotated[str, Form(min_length=1)],
    reference: Annotated[UploadFile | None, File()] = None,
    duration: Annotated[float, Form(ge=0, le=45, allow_inf_nan=False)] = 0,
    seed: Annotated[int, Form(ge=0, le=2147483647)] = 42,
):
    if not text.strip():
        raise HTTPException(422, "Enter a DramaBox prompt.")
    if 0 < duration < 1:
        raise HTTPException(422, "Choose 1–45 seconds or 0 for automatic timing.")
    with TemporaryDirectory(prefix="dramabox-") as directory:
        path = _reference(reference, directory)
        try:
            with _lock:
                rate, samples = runtime.synthesize(text.strip(), path, duration, seed)
            stream = io.BytesIO()
            sf.write(stream, samples, rate, format="WAV", subtype="FLOAT")
        except Exception as error:
            logging.exception("DramaBox synthesis failed")
            raise HTTPException(500, "DramaBox synthesis failed. Check the dramabox service logs.") from error
    return Response(content=stream.getvalue(), media_type="audio/wav")
