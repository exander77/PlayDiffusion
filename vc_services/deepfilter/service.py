"""Loopback CPU speech cleanup for converted dialogue."""

import io
import logging
import subprocess
import threading
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException, Response, UploadFile


RATE = 48_000
MAX_FRAMES = RATE * 30
HOP = 480
# DeepFilterNet3 v0.5.6 uses a 960-sample FFT and two hops of lookahead.
DELAY = (960 - HOP) + 2 * HOP
app = FastAPI(title="DeepFilterNet3")
_inference_lock = threading.Lock()


@app.get("/health")
def health():
    return {"status": "ok"}


def _prepare(upload, path):
    try:
        with sf.SoundFile(upload.file) as source:
            if source.format not in {"WAV", "WAVEX", "RF64"} or source.channels != 1 or source.samplerate != RATE:
                raise ValueError("expected a mono 48 kHz WAV")
            frames = len(source)
            if not 0 < frames <= MAX_FRAMES:
                raise ValueError("expected a nonempty clip of at most 30 seconds")
            samples = source.read(dtype="float32")
            if len(samples) != frames or not np.isfinite(samples).all():
                raise ValueError("incomplete or non-finite audio")
    except (sf.LibsndfileError, ValueError) as error:
        raise HTTPException(422, f"Invalid cleanup audio. {error}") from error

    # The CLI skips partial hops and --compensate-delay removes the first
    # DELAY samples. Reflect the tail to flush the last speech samples.
    # Padding with zeros triggers the silence gate and cuts off the ending.
    aligned = frames + (-frames % HOP)
    padded = np.pad(samples, (0, aligned - frames + DELAY), mode="reflect")
    sf.write(path, padded, RATE, subtype="FLOAT")
    return frames, aligned


def _enhance(source, frames, aligned):
    output = source.parent / "out"
    # Limit attenuation so a short consonant classified as noise survives.
    subprocess.run(
        ["deep-filter", "--atten-lim-db", "12", "--compensate-delay", "--output-dir", str(output), str(source)],
        check=True, timeout=60,
    )
    with sf.SoundFile(output / source.name) as cleaned:
        if cleaned.channels != 1 or cleaned.samplerate != RATE or len(cleaned) != aligned:
            raise RuntimeError(
                f"Expected {aligned} mono frames at 48 kHz, got "
                f"{len(cleaned)} frames, {cleaned.channels} channels at {cleaned.samplerate} Hz."
            )
        samples = cleaned.read(frames, dtype="float32")
        if len(samples) != frames or not np.isfinite(samples).all():
            raise RuntimeError("The model returned incomplete or non-finite audio.")
    wav = io.BytesIO()
    sf.write(wav, samples, RATE, format="WAV", subtype="FLOAT")
    return Response(content=wav.getvalue(), media_type="audio/wav")


@app.post("/enhance", response_class=Response)
def enhance(audio: UploadFile):
    with _inference_lock, TemporaryDirectory(prefix="cleanup-") as directory:
        source = Path(directory) / "audio.wav"
        frames, aligned = _prepare(audio, source)
        try:
            return _enhance(source, frames, aligned)
        except (OSError, RuntimeError, subprocess.SubprocessError) as error:
            logging.exception("DeepFilterNet3 failed")
            raise HTTPException(500, f"DeepFilterNet3 cleanup failed. {error}") from error
