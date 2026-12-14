"""Loopback video-to-speech API. Only the generated dialogue leaves the worker."""

import io
import json
import logging
import os
import shutil
import subprocess
import threading
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Literal

import numpy as np
import soundfile as sf
from fastapi import FastAPI, Form, HTTPException, Response, UploadFile
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

# Downloading is a separate explicit CLI step. Inference is cache-only.
os.environ["HF_HUB_OFFLINE"] = "1"
import runtime
from download import SetupError, missing

app = FastAPI(title="CineDub video dubbing")
_lock = threading.Lock()


class Turn(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    speaker: Literal["A", "B"]
    text: str = Field(min_length=1, max_length=1000)
    direction: str = Field(default="", max_length=500)


def _caption(turns):
    try:
        lines = TypeAdapter(list[Turn]).validate_json(turns)
    except ValidationError:
        raise ValueError("Provide dialogue and a speaker A or B for each turn.") from None
    if not lines or lines[0].speaker != "A":
        raise ValueError("Begin the script with speaker A.")
    dual = any(line.speaker == "B" for line in lines)
    phrases = []
    for line in lines:
        if any(tag in field for tag in ("<S>", "<E>") for field in (line.direction, line.text)):
            raise ValueError("Remove CineDub's reserved <S> and <E> markers from the script.")
        who = "The speaker"
        if dual:
            who = "The first speaker" if line.speaker == "A" else "The second speaker"
        delivery = f" ({line.direction})" if line.direction else ""
        phrases.append(f"{who}{delivery} says: <S>{line.text}<E>")
    return " ".join(phrases), dual


def _video(upload, path):
    if upload.size is None or upload.size > 64 * 1024**2:
        raise ValueError("Use an MP4 clip up to 64 MiB.")
    with path.open("wb") as target:
        shutil.copyfileobj(upload.file, target)
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-protocol_whitelist", "file", "-f", "mov",
             "-show_entries", "stream=codec_type,width,height,duration", "-of", "json", str(path)],
            capture_output=True, check=True, timeout=15,
        )
        stream, = json.loads(result.stdout)["streams"]
        seconds = float(stream["duration"])
        if stream["codec_type"] != "video" or stream["width"] * stream["height"] > 1280 * 720:
            raise ValueError
    except (ValueError, KeyError, subprocess.SubprocessError):
        raise ValueError("Use a silent MP4 with one video track up to 1280 × 720.") from None
    if not 1 <= seconds <= 10:
        raise ValueError("Use a CineDub clip between 1 and 10 seconds.")
    return seconds


def _reference(upload, path, dual):
    try:
        with sf.SoundFile(upload.file) as source:
            rate = source.samplerate
            if (source.format not in {"WAV", "WAVEX"} or source.channels != 1
                    or not 8000 <= rate <= 192000 or not 1 <= len(source) / rate <= 30):
                raise ValueError("Use 1–30 seconds of mono WAV speech.")
            samples = source.read(dtype="float32")
        audible = samples[:round(rate * (1.5 if dual else 3))]
        if not np.isfinite(samples).all() or not len(audible) or audible.std() < 1e-5:
            raise ValueError("Choose a reference with audible speech at the start.")
        sf.write(path, samples, rate, subtype="FLOAT")
    except sf.LibsndfileError:
        raise ValueError("Invalid reference WAV.") from None
    return path


@app.get("/health")
def health():
    absent = list(missing())
    return {"status": "ok", "weights_ready": not absent, "missing": absent}


@app.post("/dub", response_class=Response)
def dub(video: UploadFile, turns: Annotated[str, Form(max_length=8192)],
        reference_a: UploadFile | None = None, reference_b: UploadFile | None = None,
        seed: Annotated[int, Form(ge=0, le=2147483647)] = 42):
    try:
        caption, dual = _caption(turns)
        if dual and bool(reference_a) != bool(reference_b):
            raise ValueError("Provide both speaker references or leave both empty.")
        if not dual and reference_b:
            raise ValueError("Remove reference B for a single speaker.")
        with TemporaryDirectory(prefix="cinedub-") as directory:
            video_path = Path(directory) / "clip.mp4"
            seconds = _video(video, video_path)
            refs = [_reference(upload, Path(directory) / f"reference-{i}.wav", dual)
                    for i, upload in enumerate((reference_a, reference_b)) if upload]
            with _lock:
                samples = runtime.dub(video_path, seconds, caption, refs, seed)
            stream = io.BytesIO()
            sf.write(stream, samples, runtime.RATE, format="WAV", subtype="FLOAT")
            return Response(stream.getvalue(), media_type="audio/wav")
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except SetupError as exc:
        raise HTTPException(503, str(exc)) from exc
    except Exception as exc:
        logging.exception("CineDub synthesis failed")
        raise HTTPException(500, "CineDub synthesis failed. Check the cinedub service logs.") from exc
