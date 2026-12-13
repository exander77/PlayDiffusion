"""Loopback HTTP boundary shared by the standalone synthesis images."""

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

app = FastAPI(title="Reference voice synthesis")
_lock = threading.Lock()


@app.get("/health")
def health():
    return {"status": "ok"}


def _save_reference(upload, path):
    try:
        with sf.SoundFile(upload.file) as audio:
            if audio.format not in {"WAV", "WAVEX"} or audio.channels != 1:
                raise ValueError("Expected a mono WAV file.")
            if not 8000 <= audio.samplerate <= 192000 or not 1 <= len(audio) / audio.samplerate <= 30:
                raise ValueError("Use a reference between 1 and 30 seconds.")
            samples = audio.read(dtype="float32")
            if len(samples) != len(audio) or not np.isfinite(samples).all() or samples.std() < 1e-5:
                raise ValueError("Choose a complete reference with audible speech.")
            sf.write(path, samples, audio.samplerate, subtype="FLOAT")
    except (sf.LibsndfileError, ValueError) as error:
        raise HTTPException(422, f"Invalid reference audio. {error}") from error


@app.post("/synthesize", response_class=Response)
def synthesize(
    reference: Annotated[UploadFile, File()],
    text: Annotated[str, Form(min_length=1)],
    reference_text: Annotated[str, Form()] = "",
    language: Annotated[str, Form()] = "Auto",
):
    if not text.strip():
        raise HTTPException(422, "Enter text to synthesize.")
    with TemporaryDirectory(prefix="tts-") as directory:
        path = Path(directory) / "reference.wav"
        _save_reference(reference, path)
        try:
            # Some models keep the last speaker's conditioning on the model.
            with _lock:
                rate, samples = runtime.synthesize(text.strip(), str(path), reference_text.strip(), language)
                samples = np.asarray(samples, dtype=np.float32)
                if samples.ndim != 1 or not samples.size or not np.isfinite(samples).all() or not samples.any():
                    raise RuntimeError("The synthesizer returned invalid or silent audio.")
                stream = io.BytesIO()
                sf.write(stream, samples, rate, format="WAV", subtype="FLOAT")
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        except Exception as error:
            logging.exception("Speech synthesis failed")
            raise HTTPException(500, "Speech synthesis failed. Check this service's logs.") from error
    return Response(content=stream.getvalue(), media_type="audio/wav")
