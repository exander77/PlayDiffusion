"""Loopback HTTP interface to ChatterboxVC."""

import io
import logging
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, HTTPException, Response, UploadFile

from runtime import convert


app = FastAPI(title="ChatterboxVC")
logger = logging.getLogger(__name__)


def _save_wav(upload, directory, name):
    path = Path(directory) / (name + ".wav")
    try:
        with sf.SoundFile(upload.file) as audio:
            if audio.format not in {"WAV", "WAVEX", "RF64"} or not audio.frames:
                raise ValueError("expected a nonempty WAV recording")
            if name == "reference":
                # The official voice encoder takes up to ten seconds. Align its
                # 20 ms reference mels with the tokenizer's 40 ms frames so an
                # odd, trailing reference mel cannot shorten the generated word.
                data = audio.read(frames=10 * audio.samplerate, dtype="float32", always_2d=True)
                if not np.isfinite(data).all() or len(data) * 1000 < 55 * audio.samplerate:
                    raise ValueError("expected at least 55 ms of finite reference audio")
                samples = data.mean(axis=1)
                if audio.samplerate != 24000:
                    from librosa import resample

                    samples = resample(samples, orig_sr=audio.samplerate, target_sr=24000)
                samples = np.pad(samples, (0, -len(samples) % 960))
                sf.write(path, samples, 24000, format="WAV", subtype="FLOAT")
                return path
            if audio.frames * 1000 < 40 * audio.samplerate:
                raise ValueError("expected at least one 40 ms source token")
            for block in audio.blocks(blocksize=65536, dtype="float32"):
                if not np.isfinite(block).all():
                    raise ValueError("waveform contains non-finite samples")
        upload.file.seek(0)
        with path.open("wb") as file:
            shutil.copyfileobj(upload.file, file)
    except (sf.LibsndfileError, ValueError) as error:
        raise HTTPException(422, f"Invalid {name} WAV: {error}") from error
    return path


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/convert", response_class=Response)
def convert_wav(source: Annotated[UploadFile, File()], reference: Annotated[UploadFile, File()]):
    with TemporaryDirectory(prefix="chatterbox-vc-") as directory:
        source_path = _save_wav(source, directory, "source")
        reference_path = _save_wav(reference, directory, "reference")
        try:
            rate, samples = convert(source_path, reference_path)
        except Exception as error:
            logger.exception("ChatterboxVC conversion failed")
            raise HTTPException(500, f"ChatterboxVC conversion failed: {error}") from error
    wav = io.BytesIO()
    sf.write(wav, samples, rate, format="WAV", subtype="FLOAT")
    return Response(content=wav.getvalue(), media_type="audio/wav")
