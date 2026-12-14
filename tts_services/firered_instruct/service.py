"""Loopback worker for editing a short speech clip with FireRedTTS3-Instruct."""

import io
import logging
import threading
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Annotated

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile

app = FastAPI(title="FireRedTTS3-Instruct speech editing")
_lock = threading.Lock()


@lru_cache(maxsize=1)
def _load_model():
    from fireredtts3.core import FireRedTTS3Instruct
    from huggingface_hub import hf_hub_download

    # Share RedAE and the tokenizer with the Base worker. A pinned file list
    # lets a fully cached worker start offline without a repository listing.
    for filename in (
        "text_tokenizer/tokenizer.json", "text_tokenizer/tokenizer_config.json", "text_tokenizer/vocab.json",
        "redae/config.json", "redae/model.safetensors",
        "fireredtts3_instruct/config.json", "fireredtts3_instruct/model.safetensors",
    ):
        path = hf_hub_download("FireRedTeam/FireRedTTS3", filename, revision="dcf1bdcd1b8b25b382fa84c3e34eb82e3054a610")
    return FireRedTTS3Instruct(str(Path(path).parents[1]), use_fasttext=False, use_wetext=False, use_llm_tn=False)


def _spoken(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def _instruction(source_text, target_text, original, replacement):
    source, target, old, new = (" ".join(t.split()) for t in (source_text, target_text, original, replacement))
    if not _spoken(source) or not _spoken(target) or not (old or new):
        raise ValueError("Provide the original and desired speech and select a phrase to edit.")
    if _spoken(source) == _spoken(target):
        instruction = f"Pronounce '{new or old}' clearly without changing the words."
    else:
        # The model accepts instructions, not time offsets. Disambiguate a
        # repeated word or an insertion by including unchanged context.
        if not old or _spoken(source).count(_spoken(old)) != 1:
            old, new = source, target
        if new:
            instruction = f"Replace '{old}' with '{new}'."
        else:
            instruction = f"Delete '{old}'."
    if len(instruction) > 400:
        raise ValueError("Select a shorter phrase for FireRedTTS3-Instruct.")
    return instruction


def _read_clip(upload, start, end):
    with sf.SoundFile(upload.file) as wav:
        if wav.format not in {"WAV", "WAVEX"} or wav.channels != 1:
            raise ValueError("Provide a mono WAV clip.")
        rate = wav.samplerate
        if not 8000 <= rate <= 192000 or not 0 < len(wav) <= 20 * rate:
            raise ValueError("FireRedTTS3-Instruct needs a speech clip of up to 20 seconds.")
        if not 0 <= start <= end <= (len(wav) + 1) / rate:
            raise ValueError("Choose an edit inside the speech clip.")
        samples = wav.read(dtype="float32")
        if len(samples) != len(wav) or not np.isfinite(samples).all() or samples.std() < 1e-5:
            raise ValueError("Choose a clip with audible speech.")
    return samples, rate


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/edit", response_class=Response)
def edit(
    audio: Annotated[UploadFile, File()],
    source_text: Annotated[str, Form()],
    target_text: Annotated[str, Form()],
    start: Annotated[float, Form()],
    end: Annotated[float, Form()],
    original: Annotated[str, Form()] = "",
    replacement: Annotated[str, Form()] = "",
):
    try:
        instruction = _instruction(source_text, target_text, original, replacement)
        samples, rate = _read_clip(audio, start, end)
    except (sf.LibsndfileError, ValueError) as error:
        raise HTTPException(422, str(error)) from error

    try:
        import torch

        with _lock:
            clip, output_rate, transcript = _load_model().generate_semantic_edit(
                instruction=instruction, audio_in=torch.from_numpy(samples).unsqueeze(0),
                audio_in_sr=rate, n_timesteps=10, inference_cfg=1.2, seed=None,
            )
            samples = clip.squeeze(0).float().cpu().numpy()
        if samples.ndim != 1 or not samples.size or not np.isfinite(samples).all() or samples.std() < 1e-5:
            raise RuntimeError("FireRedTTS3-Instruct returned invalid or silent audio.")
        stream = io.BytesIO()
        sf.write(stream, samples, output_rate, format="WAV", subtype="FLOAT")
    except Exception as error:
        logging.exception("FireRedTTS3-Instruct editing failed")
        raise HTTPException(500, "FireRedTTS3-Instruct failed. Check the firered-instruct service logs.") from error

    # A wrong occurrence or a missed word would cause the forced aligner in
    # the editor to cut the wrong segment out of the regenerated clip.
    if _spoken(transcript or "") != _spoken(target_text):
        raise HTTPException(422, "FireRedTTS3-Instruct returned a different transcript. "
                                 "Check the original transcript or try another model.")
    return Response(content=stream.getvalue(), media_type="audio/wav", headers={"X-Edit-Scope": "full"})
