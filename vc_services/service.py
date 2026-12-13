"""Loopback WAV transport shared by the standalone voice conversion images."""

import io
import logging
import threading
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import numpy as np
import soundfile as sf
from fastapi import FastAPI, Form, HTTPException, Response, UploadFile

import runtime
from runtime import RATE, convert


app = FastAPI(title="Voice conversion")
_inference_lock = threading.Lock()


@app.get("/health")
def health():
    return {"status": "ok"}


def _read(upload, name, path):
    try:
        with sf.SoundFile(upload.file) as audio:
            if audio.format not in {"WAV", "WAVEX", "RF64"} or audio.channels != 1:
                raise ValueError("expected a mono WAV")
            rate = audio.samplerate
            minimum = rate if name == "reference" else rate // 25
            if rate != RATE or not minimum <= len(audio) <= 30 * rate:
                raise ValueError("unsupported duration or sample rate")
            samples = audio.read(dtype="float32")
            if len(samples) != len(audio) or not np.isfinite(samples).all():
                raise ValueError("incomplete or non-finite audio")
    except (sf.LibsndfileError, ValueError) as error:
        raise HTTPException(422, f"Invalid {name} WAV. {error}") from error
    sf.write(path, samples, rate, subtype="FLOAT")


@app.post("/convert", response_class=Response)
def convert_wav(
    source: UploadFile,
    reference: UploadFile,
    reference_context: Annotated[bool, Form()] = False,
    cosy_guidance: Annotated[float | None, Form(ge=0, le=2, allow_inf_nan=False)] = None,
    cosy_steps: Annotated[int | None, Form(ge=5, le=30)] = None,
    humaneness_seed: Annotated[int | None, Form(ge=0, le=2147483647)] = None,
):
    options, headers = {}, {}
    for key, value, capability, header in (
        ("reference_context", reference_context or None, "SUPPORTS_REFERENCE_CONTEXT", "X-Reference-Context"),
        ("cosy_guidance", cosy_guidance, "SUPPORTS_COSY_OPTIONS", "X-Cosy-Guidance"),
        ("cosy_steps", cosy_steps, "SUPPORTS_COSY_OPTIONS", "X-Cosy-Steps"),
        ("humaneness_seed", humaneness_seed, "SUPPORTS_HUMANENESS", "X-Humaneness-Seed"),
    ):
        if value is None:
            continue
        if not getattr(runtime, capability, False):
            raise HTTPException(422, f"This converter does not support {key}.")
        options[key] = value
        headers[header] = "1" if key == "reference_context" else str(value)
    with TemporaryDirectory(prefix="voice-") as directory:
        src, ref = Path(directory) / "source.wav", Path(directory) / "reference.wav"
        _read(source, "source", src)
        _read(reference, "reference", ref)
        try:
            with _inference_lock:
                output_rate, samples = convert(src, ref, **options)
            samples = np.asarray(samples, dtype=np.float32)
            if output_rate != RATE or samples.ndim != 1 or not samples.size or not np.isfinite(samples).all():
                raise RuntimeError("The model returned an invalid waveform.")
        except Exception as error:
            logging.exception("Voice conversion failed")
            raise HTTPException(500, f"Voice conversion failed. {error}") from error
    wav = io.BytesIO()
    sf.write(wav, samples, RATE, format="WAV", subtype="FLOAT")
    return Response(content=wav.getvalue(), media_type="audio/wav", headers=headers)
