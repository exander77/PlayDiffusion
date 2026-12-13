"""Reference-conditioned speech synthesis using the editor's F5-TTS v1 Base."""

import math
import re

import numpy as np
import soundfile as sf

from . import f5_inpainter as f5


def _chunks(text, budget):
    """Prefer punctuation and then spaces, respecting F5's UTF-8 byte budget."""
    data = text.encode("utf-8")
    offset = 0
    while len(data) - offset > budget:
        window = data[offset:offset + budget].decode("utf-8", errors="ignore")
        cuts = [m.end() for m in re.finditer(r"[.!?,;:]\s+|[。！？；，]", window)]
        if cuts and cuts[-1] >= len(window) // 2:
            end = cuts[-1]
        else:
            end = window.rfind(" ", len(window) // 2) + 1 or len(window)
        yield window[:end].strip()
        offset += len(window[:end].encode("utf-8"))
    if tail := data[offset:].decode("utf-8").strip():
        yield tail


def _plan(text, reference_text, seconds, speed, duration):
    if duration is not None:
        yield text, round(duration * f5._SAMPLE_RATE)
        return
    # Follow the reference speech rate as in F5 inference. Bound extremes
    # for transcripts with extended pauses or unusually fast dialogue.
    byte_rate = min(24, max(6, len(reference_text.encode("utf-8")) / seconds))
    budget = int((22 - seconds) * byte_rate * speed)
    for line in _chunks(text, budget):
        length = max(.6, len(line.encode("utf-8")) / byte_rate) / speed
        yield line, round(length * f5._SAMPLE_RATE)


def synthesize_f5(text, reference, reference_text, *, steps=32, speed=1.0, duration=None):
    """Return mono float audio at 24 kHz. Explicit seconds cover only the new speech."""
    import torch

    text = " ".join((text or "").split())
    transcript = " ".join((reference_text or "").split())
    if not text or not reference or not transcript:
        raise ValueError("F5 needs input text, a voice reference and its matching transcript.")
    if not (1 <= steps <= 100 and int(steps) == steps and .5 <= speed <= 2):
        raise ValueError("F5 expects 1–100 sampling steps and a speed of 0.5–2.")
    if duration is not None and not .1 <= duration <= 30:
        raise ValueError("F5 target duration must be between 0.1 and 30 seconds.")
    with sf.SoundFile(reference) as audio:
        rate = audio.samplerate
        if not rate <= len(audio) <= 12 * rate:
            raise ValueError("Choose 1–12 seconds of reference speech and transcribe that exact clip.")
        prompt = audio.read(dtype="float32", always_2d=True).mean(axis=1)
    if not np.isfinite(prompt).all() or prompt.std() < 1e-5:
        raise ValueError("Choose a reference with audible speech for F5.")

    from f5_tts.model.utils import convert_char_to_pinyin
    from torchaudio.functional import resample

    audio = resample(torch.from_numpy(prompt), rate, f5._SAMPLE_RATE)
    gain = max(1.0, .1 / audio.square().mean().sqrt().item())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cond = (audio * gain).unsqueeze(0).to(device)
    # Centered mel windows have an extra frame at the end. Remove the full
    # prompt before decoding and allow one final Vocos frame for a partial hop.
    prefix_frames = len(audio) // f5._HOP + 1
    prefix = transcript if transcript.endswith((".", "!", "?", "。", "！", "？")) else transcript + "."
    waves = []
    for line, samples in _plan(text, transcript, len(prompt) / rate, speed, duration):
        tokens = convert_char_to_pinyin([prefix + " " + line])
        frames = math.ceil(samples / f5._HOP) + 1
        total = prefix_frames + frames
        if total > f5._MAX_FRAMES or len(tokens[0]) >= total or len(line) >= frames:
            raise ValueError("Too much text for this F5 duration. Shorten the line or increase the duration.")
        # F5's transformer caches the current text during sampling. Serialize
        # each call with the inpainting path and clear the cache on failures.
        with f5._render_lock, torch.inference_mode():
            engine = f5._load_f5(device)
            try:
                mel, trajectory = engine.ema_model.sample(
                    cond=cond, text=tokens, duration=total, max_duration=total,
                    steps=int(steps), cfg_strength=2.0, sway_sampling_coef=-1.0,
                )
            except Exception:
                engine.ema_model.transformer.clear_cache()
                raise
            del trajectory
            wave = engine.vocoder.decode(mel[:, prefix_frames:].transpose(1, 2).float())[0].cpu().numpy()
        if wave.ndim != 1 or len(wave) < samples or not np.isfinite(wave).all():
            raise RuntimeError("The F5 vocoder returned incomplete or invalid audio.")
        wave = wave[:samples].astype(np.float32) / gain
        if waves:
            # Only automatic lengths are chunked. Smooth a short join without
            # shortening any explicitly timed request.
            overlap = round(.03 * f5._SAMPLE_RATE)
            ramp = np.linspace(0, 1, overlap, dtype=np.float32)
            waves[-1][-overlap:] *= 1 - ramp
            waves[-1][-overlap:] += wave[:overlap] * ramp
            wave = wave[overlap:]
        waves.append(wave)
    samples = np.concatenate(waves)
    # Vocos can exceed full scale. Use one gain for the whole recording so
    # loud words keep their shape and adjacent phrases keep their balance.
    peak = np.max(np.abs(samples))
    if peak > .99:
        samples *= .99 / peak
    return f5._SAMPLE_RATE, samples
