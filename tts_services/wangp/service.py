"""Loopback bridge to an operator-installed WanGP. Never load WanGP at startup."""

import io
import logging
import math
import os
import sys
import threading
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile

MODEL = "minimax_h3_tts_ref2va_pruned"
app = FastAPI(title="WanGP MiniMax H3 speech")
_lock = threading.Lock()


def _checkout():
    root = Path(os.environ.get("WANGP_ROOT", "")).expanduser()
    required = ("wgp.py", "shared/api.py", "models/minimax_h3/dialogue.py", f"defaults/{MODEL}.json")
    if not root.is_absolute() or not all((root / name).is_file() for name in required):
        raise HTTPException(503, "Set WANGP_ROOT to an absolute path to a WanGP checkout with H3 TTS.")
    return root.resolve()


@app.get("/health")
def health():
    _checkout()  # Probe only the filesystem, even if the weights are missing.
    return {"status": "ok", "model": MODEL}


def _save_reference(upload, path):
    try:
        with sf.SoundFile(upload.file) as audio:
            if audio.format not in {"WAV", "WAVEX"} or audio.channels != 1:
                raise ValueError
            if not 8000 <= audio.samplerate <= 192000 or not 2 <= len(audio) / audio.samplerate <= 15:
                raise ValueError
            samples = audio.read(dtype="float32")
            if len(samples) != len(audio) or not np.isfinite(samples).all() or samples.std() < 1e-5:
                raise ValueError
            sf.write(path, samples, audio.samplerate, subtype="FLOAT")
    except (ValueError, sf.LibsndfileError) as error:
        raise HTTPException(422, "Each reference must be a mono WAV with 2–15 seconds of speech.") from error


def _check_script(prompt, seed, duration):
    # WanGP's planner can silently shorten or drop the last turns to fit the limit.
    from models.minimax_h3.dialogue import H3_DIALOGUE_PAUSE_SECONDS, plan_dialogue

    try:
        turns = plan_dialogue(prompt, seed, None)
    except ValueError as error:
        raise HTTPException(422, "Check that every Speaker N: block includes spoken words.") from error
    if turns:
        seconds = sum(turn.duration_s for turn in turns) + (len(turns) - 1) * H3_DIALOGUE_PAUSE_SECONDS
        minimum = math.ceil(round(seconds, 2))
        if minimum > 300:
            raise HTTPException(422, "The planned dialogue exceeds 300 seconds. Split the script.")
        if minimum > duration:
            raise HTTPException(422, f"Increase maximum duration to at least {minimum} seconds to fit all turns.")


def _generate(root, directory, prompt, duration, seed, guides):
    # WanGP's process-wide runtime keeps the model warm. Each session writes its
    # gallery files inside this request's private directory, removed after use.
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    _check_script(prompt, seed, duration)
    from shared.api import init

    session = init(root=root, output_dir=directory / "outputs", console_output=False, console_isatty=False)
    settings = session.get_default_settings(MODEL)
    settings.update(
        model_type=MODEL,
        prompt=prompt,
        duration_seconds=duration,
        video_length=0,
        seed=seed,
        multi_prompts_gen_type="FG",
        repeat_generation=1,
        audio_prompt_type=("", "A", "AB", "ABD")[len(guides)],
        output_filename="speech",
        _api={"return_media": True},
    )
    for index, key in enumerate(("audio_guide", "audio_guide2", "audio_guide3")):
        settings[key] = str(guides[index]) if index < len(guides) else None
    result = session.submit_task(settings).result()
    if not result.success or len(result.artifacts) != 1:
        raise HTTPException(502, "WanGP generation failed. Check model access, disk space and GPU memory.")
    artifact = result.artifacts[0]
    samples = np.asarray(artifact.audio_tensor, dtype=np.float32)
    if samples.ndim == 2 and samples.shape[0] == 2:
        samples = samples.T
    if (artifact.audio_sampling_rate != 32000 or samples.ndim != 2 or samples.shape[1] != 2
            or not np.isfinite(samples).all() or not samples.any()):
        raise HTTPException(502, "WanGP returned invalid audio. Expected 32 kHz stereo.")
    stream = io.BytesIO()
    sf.write(stream, samples, 32000, format="WAV", subtype="FLOAT")
    return stream.getvalue()


@app.post("/synthesize", response_class=Response)
def synthesize(
    territory_confirmed: Annotated[bool, Form()] = False,
    text: Annotated[str, Form()] = "",
    duration: Annotated[int, Form()] = 15,
    seed: Annotated[int, Form(ge=0, le=2147483647)] = 42,
    reference: Annotated[UploadFile | None, File()] = None,
    reference_b: Annotated[UploadFile | None, File()] = None,
    reference_c: Annotated[UploadFile | None, File()] = None,
):
    if not territory_confirmed:
        raise HTTPException(403, "Confirm territory eligibility before downloading or running MiniMax H3.")
    if not text.strip():
        raise HTTPException(422, "Enter a WanGP prompt or dialogue script.")
    duration = duration or 15
    if not 4 <= duration <= 300:
        raise HTTPException(422, "Use a maximum duration of 4–300 seconds.")
    if (reference_b and not reference) or (reference_c and not reference_b):
        raise HTTPException(422, "Supply references in speaker order starting with Speaker 1.")
    root = _checkout()
    with _lock, TemporaryDirectory(prefix="wangp-") as tmp:
        directory = Path(tmp).resolve()
        guides = []
        for upload in (reference, reference_b, reference_c):
            if upload is not None:
                path = directory / f"reference-{len(guides) + 1}.wav"
                _save_reference(upload, path)
                guides.append(path)
        try:
            wav = _generate(root, directory, text.strip(), duration, seed, guides)
        except HTTPException:
            raise
        except (Exception, SystemExit) as error:
            # Upstream exceptions may contain prompt text or signed download URLs.
            logging.error("WanGP failed (%s)", type(error).__name__)
            raise HTTPException(502, "WanGP failed. Check its installation, network access and GPU configuration.") from None
    return Response(content=wav, media_type="audio/wav")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=7877, access_log=False)
