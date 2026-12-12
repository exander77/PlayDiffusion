"""Fixed-duration speech editing with F5-TTS v1 Base and its Vocos decoder."""

import math
import threading
from functools import lru_cache

import numpy as np
import soundfile as sf

from .edit_spans import EditSpan


F5_BACKEND = "f5-tts"
_SAMPLE_RATE = 24_000
_HOP = 256
F5_FRAME_RATE = _SAMPLE_RATE / _HOP
_MAX_FRAMES = 4096
_render_lock = threading.Lock()


@lru_cache(maxsize=1)
def _load_f5(device):
    from f5_tts.api import F5TTS
    from huggingface_hub import hf_hub_download

    checkpoint = hf_hub_download("SWivid/F5-TTS", "F5TTS_v1_Base/model_1250000.safetensors")
    return F5TTS(model="F5TTS_v1_Base", ckpt_file=checkpoint, device=device)


def _edit_mask(spans, duration, audio_frames):
    # Vocos uses centered windows. Its last mel frame is at the padded EOF.
    keep = np.ones(audio_frames + 1, dtype=bool)
    actual = []
    previous_end = 0
    for span in spans:
        start, end = span.input_start, span.input_end
        if not (0 <= start < end <= duration + 0.5 / _SAMPLE_RATE):
            raise ValueError("F5 edit interval falls outside the excerpt or has no duration.")
        if not (start == span.output_start and end == span.output_end):
            raise ValueError("F5 edits require matching source and output timestamps.")
        first = math.floor(round(start * F5_FRAME_RATE, 8))
        stop = min(audio_frames, math.ceil(round(end * F5_FRAME_RATE, 8)))
        if first < previous_end:
            raise ValueError("F5 edit intervals overlap on its mel frame grid.")
        if first >= stop:
            raise ValueError("F5 edit interval is shorter than the source sample resolution.")
        keep[first:stop] = False
        if stop == audio_frames:
            keep[-1] = False
        t0, t1 = first / F5_FRAME_RATE, min(duration, stop / F5_FRAME_RATE)
        actual.append(EditSpan(t0, t1, t0, t1))
        previous_end = stop
    if not actual or not keep[:-1].any():
        raise ValueError("F5 needs an edit interval and some unedited reference audio in the excerpt.")
    return keep, actual


def render_f5(audio_path, target_text, spans, *, steps=32, device=None, float_output=False):
    """Return the 24 kHz mono excerpt as PCM16 or unquantized samples, plus its edit spans."""
    import torch

    if not target_text.strip() or steps < 1:
        raise ValueError("F5 needs the target excerpt transcript and at least one sampling step.")
    info = sf.info(audio_path)
    duration = info.frames / info.samplerate
    samples = round(duration * _SAMPLE_RATE)
    audio_frames = (samples + _HOP - 1) // _HOP
    if audio_frames + 1 > _MAX_FRAMES:
        raise ValueError("F5 supports excerpts of up to 43.68 seconds. Shorten the edit or its context.")
    if audio_frames < 3:
        raise ValueError("F5 needs a longer excerpt for its 1024-sample spectrogram window.")
    keep, actual = _edit_mask(spans, duration, audio_frames)

    from f5_tts.model.utils import convert_char_to_pinyin

    tokens = convert_char_to_pinyin([target_text])
    if len(tokens[0]) > audio_frames + 1:
        raise ValueError("The target transcript is too long for this fixed-duration F5 excerpt.")
    source, rate = sf.read(audio_path, dtype="float32", always_2d=True)
    audio = torch.from_numpy(source.mean(axis=1))
    if rate != _SAMPLE_RATE:
        from torchaudio.functional import resample

        audio = resample(audio, rate, _SAMPLE_RATE)[:samples]
    rms = audio.square().mean().sqrt().item()
    reference_samples = np.repeat(keep[:-1], _HOP)[:samples]
    if not math.isfinite(rms) or not audio[reference_samples].any().item():
        raise ValueError("F5 needs a finite, audible reference excerpt.")
    gain = max(1.0, 0.1 / rms)
    # Padding to a full hop lets Vocos reconstruct the final partial hop.
    audio = torch.nn.functional.pad(audio * gain, (0, audio_frames * _HOP - samples))
    device = str(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    mask = torch.from_numpy(keep).unsqueeze(0).to(device)
    with _render_lock, torch.inference_mode():
        # F5 caches text embeddings on the shared transformer during ODE integration.
        f5 = _load_f5(device)
        try:
            mel, trajectory = f5.ema_model.sample(
                cond=audio.unsqueeze(0).to(device), text=tokens,
                duration=mask.shape[1], max_duration=mask.shape[1], edit_mask=mask,
                steps=steps, cfg_strength=2.0, sway_sampling_coef=-1.0,
            )
        except Exception:
            f5.ema_model.transformer.clear_cache()
            raise
        del trajectory
        wave = f5.vocoder.decode(mel.transpose(1, 2).float())[0].cpu().numpy()
    if wave.ndim != 1 or len(wave) < samples or not np.isfinite(wave[:samples]).all():
        raise RuntimeError("The F5 vocoder returned incomplete or non-finite audio.")
    if float_output:
        return _SAMPLE_RATE, wave[:samples].astype(np.float32) / gain, actual
    pcm = np.rint(wave[:samples] * (32768.0 / gain)).clip(-32768, 32767).astype(np.int16)
    return _SAMPLE_RATE, pcm, actual
