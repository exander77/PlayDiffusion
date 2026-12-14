"""Loopback HTTP interface for a single timed VoiceCraft repair."""

import io
import logging
import threading
from typing import Annotated

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile

import runtime

app = FastAPI(title="VoiceCraft speech editing")
_lock = threading.Lock()


@app.get("/health")
def health():
    return {"status": "ok"}


def _read_clip(stream):
    with sf.SoundFile(stream) as audio:
        rate = audio.samplerate
        if audio.format not in {"WAV", "WAVEX"} or audio.channels != 1 or not 8000 <= rate <= 192000:
            raise ValueError("Provide a mono WAV between 8 and 192 kHz.")
        if not 0 < len(audio) <= rate * runtime.MAX_SECONDS:
            raise ValueError(f"VoiceCraft needs a clip up to {runtime.MAX_SECONDS} seconds long.")
        samples = audio.read(dtype="float32")
        if len(samples) != len(audio) or not np.isfinite(samples).all() or samples.std() < 1e-5:
            raise ValueError("Choose a clip with audible speech.")
        return samples, rate


@app.post("/edit", response_class=Response)
def edit(
    audio: Annotated[UploadFile, File()],
    target_text: Annotated[str, Form(min_length=1, max_length=2048)],
    start: Annotated[float, Form(allow_inf_nan=False)],
    end: Annotated[float, Form(allow_inf_nan=False)],
    source_text: Annotated[str, Form()] = "",
    original: Annotated[str, Form()] = "",
    replacement: Annotated[str, Form()] = "",
):
    # The timed mask and full target transcript also cover same-word
    # regeneration and repeated words without searching for their text.
    try:
        samples, rate = _read_clip(audio.file)
        with _lock:
            result = runtime.edit(samples, rate, target_text, start, end)
        if not result.size or not np.isfinite(result).all() or result.std() < 1e-6:
            raise ValueError("VoiceCraft returned silent or invalid audio. Try a longer phrase.")
        stream = io.BytesIO()
        sf.write(stream, result, runtime.RATE, format="WAV", subtype="FLOAT")
    except (sf.LibsndfileError, ValueError) as error:
        raise HTTPException(422, str(error)) from error
    except Exception as error:
        logging.exception("VoiceCraft editing failed")
        raise HTTPException(500, "VoiceCraft editing failed. Check the voicecraft service logs.") from error
    return Response(content=stream.getvalue(), media_type="audio/wav", headers={"X-Edit-Scope": "replacement"})
