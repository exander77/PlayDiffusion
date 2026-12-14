"""Render a single planned speaker turn against the original video clock."""

from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import soundfile as sf

from . import video_clip, video_dub, voice_service
from .voice_reference import prepare_reference
from .voice_replace import _mix_turn, _mono_source


MODELS = {**video_dub.MODELS, "cosyvoice": voice_service.SERVICES["cosyvoice"].name}


def _convert_voice(source, reference, work, skip_silence):
    """Keep the original delivery and match the service's guard and crop handling."""
    if not source:
        raise ValueError("CosyVoice 3 requires a video with an audio track.")
    original, rate = sf.read(source, dtype="float64", always_2d=True)
    mono = _mono_source(original)
    if not np.isfinite(mono).all() or mono.std() < 1e-5:
        raise ValueError("CosyVoice 3 needs audible speech in the selected turn.")
    prepared = prepare_reference(reference, work / "target.wav", skip_silence=skip_silence,
                                 limit=voice_service.SERVICES["cosyvoice"].reference_seconds)
    convert = voice_service.ServiceVoiceConverter("cosyvoice", prepared)
    return rate, convert(mono, rate), original


def render_turn(path, turn, speaker, folder, *, seed=42, skip_silence=True, match_levels=True,
                stereo_room=True, territory_confirmed=False):
    """Return original and dubbed previews, raw speech and a sample-exact export patch.

    The caller owns the temporary folder. Separate subdirectories preserve prior
    renders during retries. A failed fit still leaves an auditionable raw take.
    """
    if turn.get("error"):
        raise ValueError(turn["error"])
    backend = turn["backend"]
    if backend not in MODELS or speaker["backend"] != backend:
        raise ValueError("The speaker's model changed. Review the selected lines and generate again.")
    if backend == "wangp" and territory_confirmed is not True:
        raise ValueError("Confirm the MiniMax H3 territory terms before downloading or generating.")
    reference = speaker.get("reference")
    if backend == "cosyvoice":
        if not reference:
            raise ValueError("Choose a target voice for CosyVoice 3.")
        if "original" in turn and turn["text"] != turn["original"]:
            raise ValueError("CosyVoice 3 keeps the original words. Choose a synthesis model for edited text.")

    start, end = turn["start"], turn["end"]
    work = Path(mkdtemp(dir=folder, prefix="turn-"))
    movie, source = video_clip.render_clip(path, start, end, work)
    name = f"dub-{backend}-{start:.3f}s-{end:.3f}s"
    original = video_clip.preview(movie, source, work / f"{name}-original.mp4")
    details = {}
    aligned_source = None
    if backend == "cosyvoice":
        rate, samples, aligned_source = _convert_voice(source, reference, work, skip_silence)
    else:
        # A project turn always uses one local voice slot, regardless of its
        # speaker's name or position in the full recording.
        text = turn["text"]
        if backend in ("cinedub", "wangp"):
            text = "A: " + " ".join(text.split())
        rate, samples = video_dub.generate(
            backend, text, movie, source, end - start, work, reference_a=reference,
            direction_a=speaker.get("direction", ""), seed=seed, skip_silence=skip_silence,
            details=details, territory_confirmed=territory_confirmed)

    raw = work / f"{name}-raw.wav"
    sf.write(raw, samples, rate, subtype="FLOAT")
    status = f"{MODELS[backend]} generated {len(samples) / rate:.3f} s for {start:.3f}–{end:.3f} s."
    if details.get("face_frames") == 0:
        status += " No face detected. Try a closer view of the speaker for better lip timing."
    elif details.get("face_frames"):
        status += f" Detected a face in {details['face_frames']} sampled frames."
    # Source audio is available only in the temporary render folder.
    result = dict(original=original, raw=raw, source=source, face_frames=details.get("face_frames"))
    try:
        if aligned_source is not None and match_levels and stereo_room and aligned_source.shape[1] <= 2:
            # Only converted speech shares the original syllable and pause
            # timings. Apply the same dynamic mix as Voice Conversion once.
            out_rate = rate
            patch = _mix_turn(aligned_source, rate, None, prepared=(samples, 0., 1))
        else:
            out_rate, patch = video_dub.mix_selection(source, start, end, rate, samples, match_levels, stereo_room)
    except (ValueError, RuntimeError) as error:
        status += f" Could not fit this take. {error} Raw speech is available for download."
        return dict(result, mixed=None, preview=None, status=status)
    status += video_dub.tempo_note(len(samples) / rate, end - start)
    mixed = work / f"{name}.wav"
    sf.write(mixed, patch, out_rate, subtype="PCM_24")
    preview = video_clip.preview(movie, mixed, work / f"{name}-preview.mp4")
    return dict(result, mixed=mixed, preview=preview, status=status)
