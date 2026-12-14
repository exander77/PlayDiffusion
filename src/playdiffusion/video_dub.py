"""Short dialogue generation on the timeline of an existing video."""

import json
import math
import os
import re
import subprocess
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from . import tts_workflow as tts
from .voice_reference import prepare_reference
from .voice_replace import _limit_peaks, _ramp, _restore_stereo, _speech_power

SERVICES = {"cineforge": ("Fun-CineForge", 7876), "cinedub": ("CineDub", 7875)}
MODELS = {key: name for key, (name, _) in SERVICES.items()}
MODELS["dramabox"] = "DramaBox · audio only"
MODELS["wangp"] = "MiniMax H3 · WanGP audio"


def script_turns(script, backend, direction_a="", direction_b=""):
    """Keep turn order, without inferring the speaker from punctuation."""
    if backend not in MODELS:
        raise ValueError("Choose a video dubbing model.")
    if not script or not script.strip():
        raise ValueError("Enter the dialogue for this selection.")
    if backend not in ("cinedub", "wangp"):
        return [{"speaker": "A", "text": script.strip(), "direction": (direction_a or "").strip()}]
    turns = []
    for line in script.splitlines():
        if not line.strip():
            continue
        match = re.match(r"^\s*([AB])\s*:\s*(.*)$", line, re.I)
        if not match and (turns or len(script.strip().splitlines()) > 1):
            raise ValueError("For multiple lines, prefix each turn with A: or B:. Start with speaker A.")
        who, words = (match[1].upper(), match[2].strip()) if match else ("A", line.strip())
        if not words or (not turns and who != "A"):
            raise ValueError("Start with speaker A and include words for each turn.")
        direction = direction_a if who == "A" else direction_b
        turns.append({"speaker": who, "text": words, "direction": (direction or "").strip()})
    return turns


def _reference(path, backend, speaker, folder, dual, skip_silence):
    if not path:
        return None
    if sf.info(path).duration > 300:
        raise ValueError("Use a short voice sample of up to five minutes.")
    maximum = (1.5 if dual else 3.) if backend == "cinedub" else 10.
    minimum = {"cinedub": maximum, "wangp": 2.}.get(backend, 3.)
    prepared = prepare_reference(path, Path(folder) / f"target-{speaker}.wav",
                                 skip_silence=skip_silence, limit=maximum)
    if sf.info(prepared).duration < minimum:
        raise ValueError(f"Provide at least {minimum:g} seconds of clean speech for {speaker}.")
    return prepared


def generate(backend, script, movie, source_wav, seconds, folder, *, reference_a=None, reference_b=None,
             direction_a="", direction_b="", seed=42, skip_silence=True, details=None, territory_confirmed=False):
    """Send only the prepared excerpt and the references used by this script."""
    if backend == "wangp" and territory_confirmed is not True:
        raise ValueError("Confirm the MiniMax H3 territory terms before downloading or generating.")
    turns = script_turns(script, backend, direction_a, direction_b)
    minimum = 2.1 if backend == "cineforge" else 1.
    if not minimum - 1e-8 <= seconds <= 10 + 1e-8:
        raise ValueError(f"Select {minimum:g}–10 seconds for {MODELS[backend]}.")
    if seed is None or not 0 <= seed <= 2147483647 or int(seed) != seed:
        raise ValueError("Use a whole seed from 0 to 2147483647.")
    dual = any(turn["speaker"] == "B" for turn in turns)
    if dual and bool(reference_a) != bool(reference_b):
        raise ValueError("For two speakers, provide both references or leave both empty.")
    if backend == "cineforge" and not reference_a:
        raise ValueError("Upload 3–10 seconds of the target voice for Fun-CineForge.")
    a = _reference(reference_a, backend, "A", folder, dual, skip_silence)
    b = _reference(reference_b, backend, "B", folder, True, skip_silence) if dual and reference_b else None
    if backend == "wangp":
        blocks = []
        for line in turns:
            who = 1 if line["speaker"] == "A" else 2
            hint = line["direction"].strip("[] ").replace("\n", " ")
            blocks.append(f"Speaker {who}:\n" + (f"[{hint}] " if hint else "") + line["text"])
        # The WanGP duration parameter caps the whole script, including pauses.
        # A short clip's duration can silently drop later turns. Fit afterwards.
        return tts.synthesize_service("wangp", "\n\n".join(blocks), a, "", "Auto",
                                      duration=60, seed=seed, reference_b=b,
                                      territory_confirmed=territory_confirmed)
    if backend == "dramabox":
        return tts.synthesize_service("dramabox", script, a, "", "English",
                                      direction=direction_a, duration=max(seconds, 1.), seed=seed)
    files = {}
    if a:
        files["reference_a"] = tts.mono_wav(a)
    if b:
        files["reference_b"] = tts.mono_wav(b)
    if backend == "cineforge" and source_wav:
        # A silent original provides no active-speaker evidence.
        source, _ = sf.read(source_wav, dtype="float32", always_2d=True)
        if source.mean(axis=1).std() > 1e-5:
            files["source_audio"] = tts.mono_wav(source_wav)
    label, port = SERVICES[backend]
    url = os.getenv(f"PLAYDIFFUSION_{backend.upper()}_URL", f"http://127.0.0.1:{port}").rstrip("/")
    try:
        with open(movie, "rb") as stream:
            files["video"] = ("clip.mp4", stream, "video/mp4")
            response = httpx.post(url + "/dub", data={"turns": json.dumps(turns), "seed": int(seed)},
                                  files=files, timeout=httpx.Timeout(1800, connect=5), trust_env=False)
    except httpx.ConnectError as error:
        raise RuntimeError(f"Cannot connect to {label}. Start it with "
                           f"'docker compose --profile {backend} up -d --build'.") from error
    except httpx.RequestError as error:
        raise RuntimeError(f"{label} did not complete the request. Check the {backend} logs.") from error
    result = tts.read_speech(response, label, backend)
    if backend == "cineforge" and details is not None:
        frames = response.headers.get("X-CineForge-Face-Frames", "")
        if frames.isdecimal():
            details["face_frames"] = int(frames)
    return result


_TEMPO_TOLERANCE_SECONDS = .04


def tempo_note(raw_seconds, target_seconds):
    """Explain audible speed changes when reviewing a successfully fitted take."""
    if abs(raw_seconds - target_seconds) <= _TEMPO_TOLERANCE_SECONDS + 1e-8:
        return ""
    ratio = raw_seconds / target_seconds
    change = "faster" if ratio > 1 else "slower"
    return f" Fitted speech plays {abs(ratio - 1):.1%} {change} than the raw take."


def _fit(samples, rate, count, *, tolerance_seconds=_TEMPO_TOLERANCE_SECONDS):
    """Fix small duration differences without shifting the following scene."""
    ratio = len(samples) / count
    if not .5 <= ratio <= 2:
        raise ValueError("The generated speech is too far from the selection length. "
                         "Adjust the script or the selection and try again.")
    if abs(len(samples) - count) > tolerance_seconds * rate:
        # FFmpeg atempo preserves pitch. Include an end guard so its analysis
        # window never discards the last syllable.
        data = np.pad(samples, (0, round(.10 * rate))).astype("<f4").tobytes()
        try:
            result = subprocess.run(
                ["ffmpeg", "-nostdin", "-v", "error", "-f", "f32le", "-ar", str(rate), "-ac", "1",
                 "-i", "pipe:0", "-af", f"atempo={ratio:.10f}", "-f", "f32le", "pipe:1"],
                input=data, capture_output=True, check=True, timeout=30)
        except (OSError, subprocess.SubprocessError) as error:
            raise RuntimeError("FFmpeg could not fit the speech to the selected duration.") from error
        samples = np.frombuffer(result.stdout, dtype="<f4")
    samples = np.pad(samples[:count], (0, max(0, count - len(samples))))
    if not np.isfinite(samples).all() or not np.any(samples):
        raise ValueError("No usable speech in the selected window.")
    return samples


def mix_selection(source_wav, start, end, rate, speech, match_levels=True, stereo_room=True):
    """Use one level adjustment across the line so a new pause never mutes a word."""
    if speech.ndim == 2:
        # Keep the native stereo version as the raw download. The dialogue
        # mixer places a centered voice into the source recording's channels.
        speech = speech.mean(axis=1)
    if source_wav:
        original, output_rate = sf.read(source_wav, dtype="float64", always_2d=True)
        if original.shape[1] > 2:
            original = original.mean(axis=1, keepdims=True)
    else:
        original, output_rate = None, rate
    count = round(end * output_rate) - round(start * output_rate)
    if output_rate != rate:
        common = math.gcd(rate, output_rate)
        speech = resample_poly(speech, output_rate // common, rate // common)
    mono = _fit(speech, output_rate, count).astype(np.float64)
    if original is None:
        original = np.zeros((count, 1))
    if len(original) != count or not np.isfinite(original).all():
        raise ValueError("The selected source audio does not match the video timeline.")
    scale = 1.
    if match_levels:
        block = max(1, round(output_rate * .04))

        def energy(x):
            frames = x[:count // block * block].reshape(-1, block, x.shape[1])
            return _speech_power(np.mean(frames ** 2, axis=1).max(axis=1))

        target, actual = energy(original), energy(mono[:, None])
        if target > 1e-6 and actual > 1e-10:
            scale = np.clip(np.sqrt(target / actual), .125, 4.)
    patch = np.repeat((mono * scale)[:, None], original.shape[1], axis=1)
    if stereo_room:
        _restore_stereo(original, patch, output_rate)
    _limit_peaks(patch, output_rate)
    fade = min(count // 2, round(.015 * output_rate))
    weights = _ramp(fade)[:, None]
    for section, ramp in ((slice(0, fade), weights), (slice(-fade, None), weights[::-1])):
        patch[section] = (1 - ramp) * original[section] + ramp * patch[section]
    return output_rate, patch.astype(np.float32)
