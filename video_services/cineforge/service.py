"""Loopback-only endpoint for one selected Fun-CineForge turn."""

import io
import json
import logging
import shutil
import subprocess
import threading
from math import gcd
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Literal

import numpy as np
import soundfile as sf
from fastapi import FastAPI, Form, HTTPException, Response, UploadFile
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError
from scipy.signal import resample_poly

import runtime

app = FastAPI(title="Fun-CineForge dubbing")
_lock = threading.Lock()


class Turn(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    speaker: Literal["A"]
    text: str = Field(min_length=1, max_length=1000)
    direction: str = Field(default="", max_length=500)


def _line(turns):
    try:
        turn, = TypeAdapter(list[Turn]).validate_json(turns)
    except (ValidationError, ValueError):
        raise ValueError("Fun-CineForge needs one line of dialogue for speaker A.") from None
    if "<|" in turn.text or "<|" in turn.direction:
        raise ValueError("Remove reserved model tokens from the dialogue or direction.")
    return turn


def _video(upload, path):
    if not upload.size or upload.size > 64 * 1024**2:
        raise ValueError("Choose a video clip up to 64 MiB.")
    with path.open("wb") as stream:
        shutil.copyfileobj(upload.file, stream)
    try:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-protocol_whitelist", "file", "-f", "mov", "-of", "json",
             "-show_entries", "stream=codec_type,width,height,avg_frame_rate,nb_frames,duration", str(path)],
            capture_output=True, check=True, timeout=15)
        video, = json.loads(probe.stdout)["streams"]
        frames = int(video["nb_frames"])
        if (video["codec_type"] != "video" or video["avg_frame_rate"] != "25/1"
                or video["width"] * video["height"] > 1280 * 720 or not 53 <= frames <= 250
                or not abs(frames / 25 - float(video["duration"])) < .04):
            raise ValueError
        return frames
    except (ValueError, KeyError, TypeError, subprocess.SubprocessError):
        raise ValueError("Use a silent 25 fps MP4 clip from 2.1 to 10 seconds, up to 1280 × 720.") from None


def _audio(upload, path, *, source_frames=None):
    if upload is None:
        if source_frames is None:
            raise ValueError("Provide 3–10 seconds of reference speech for speaker A.")
        mono = np.zeros(640 * source_frames, dtype=np.float32)
    else:
        try:
            with sf.SoundFile(upload.file) as sound:
                rate = sound.samplerate
                if (sound.format not in {"WAV", "WAVEX"} or sound.channels != 1
                        or not 8000 <= rate <= 192000 or not 0 < len(sound) <= rate * 10):
                    raise ValueError("Use a mono WAV up to ten seconds long.")
                if source_frames is not None and abs(len(sound) / rate - source_frames / 25) > .08:
                    raise ValueError("The original audio must cover the selected video interval.")
                if source_frames is None and len(sound) < 3 * rate:
                    raise ValueError("Provide 3–10 seconds of reference speech for speaker A.")
                samples = sound.read(dtype="float32")
        except sf.LibsndfileError:
            raise ValueError("Invalid WAV input.") from None
        if not len(samples) or not np.isfinite(samples).all():
            raise ValueError("The WAV contains invalid samples.")
        common = gcd(rate, 16000)
        mono = resample_poly(samples, 16000 // common, rate // common)
        if source_frames is not None:
            target = 640 * source_frames
            mono = np.pad(mono[:target], (0, max(0, target - len(mono))))
        elif mono.std() < 1e-5:
            raise ValueError("Choose a reference with audible speech.")
    sf.write(path, mono, 16000, subtype="PCM_16")


@app.get("/health")
def health():
    missing = runtime.missing()
    return {"status": "ok", "weights_ready": not missing, "missing": missing}


@app.post("/dub", response_class=Response)
def dub(video: UploadFile, turns: Annotated[str, Form(max_length=8192)],
        reference_a: UploadFile | None = None, source_audio: UploadFile | None = None,
        reference_b: UploadFile | None = None, seed: Annotated[int, Form(ge=0, le=2147483647)] = 42):
    try:
        turn = _line(turns)
        if reference_b is not None:
            raise ValueError("Fun-CineForge supports only speaker A for each selection.")
        with TemporaryDirectory(prefix="cineforge-") as directory:
            video_path = Path(directory) / "clip.mp4"
            source = Path(directory) / "source.wav"
            reference = Path(directory) / "reference.wav"
            frames = _video(video, video_path)
            _audio(reference_a, reference)
            _audio(source_audio, source, source_frames=frames)
            with _lock:
                rate, samples, detected = runtime.dub(video_path, frames, source, reference, turn, seed)
            stream = io.BytesIO()
            sf.write(stream, samples, rate, format="WAV", subtype="FLOAT")
            return Response(stream.getvalue(), media_type="audio/wav",
                            headers={"X-CineForge-Face-Frames": str(detected)})
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except runtime.SetupError as exc:
        raise HTTPException(503, str(exc)) from exc
    except Exception as exc:
        logging.exception("Fun-CineForge generation failed")
        raise HTTPException(500, "Fun-CineForge generation failed. Check the cineforge service logs.") from exc
