"""Local WeSpeaker embeddings for anonymous grouping and voice comparisons.

WeSpeaker VoxCeleb ResNet34, by the WeSpeaker project.
Weights and training configuration: https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34
Model attribution: https://github.com/wenet-e2e/wespeaker/blob/master/docs/pretrained.md#model-license
"""

from functools import lru_cache
from threading import Lock

import numpy as np
import soundfile as sf
import torch
from torch import nn

from .audio_format import normalized_samples


_REPO = "Wespeaker/wespeaker-voxceleb-resnet34"
_REVISION = "ff1ac5bca8ef11e90662b879aa923979e0bd277b"
_RATE = 16000
_DIM = 256
_LOAD_LOCK = Lock()
_COMPARISON_SECONDS = 10


class _Block(nn.Module):
    def __init__(self, source, target):
        super().__init__()
        stride = 1 if source == target else 2
        self.conv1 = nn.Conv2d(source, target, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(target)
        self.conv2 = nn.Conv2d(target, target, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(target)
        self.shortcut = nn.Identity() if stride == 1 else nn.Sequential(
            nn.Conv2d(source, target, 1, stride=2, bias=False), nn.BatchNorm2d(target))

    def forward(self, x):
        hidden = self.bn1(self.conv1(x)).relu()
        return (self.bn2(self.conv2(hidden)) + self.shortcut(x)).relu()


class _SentenceEncoder(nn.Module):
    """Inference-only ResNet34 with temporal statistics pooling and one embedding layer."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        channels = 32
        for i, count in enumerate((3, 4, 6, 3)):
            width = 32 << i
            blocks = [_Block(channels, width)] + [_Block(width, width) for _ in range(count - 1)]
            self.add_module(f"layer{i + 1}", nn.Sequential(*blocks))
            channels = width
        self.seg_1 = nn.Linear(2 * channels * (80 // 8), _DIM)

    def forward(self, frames):
        # Convolve on frequency and time, then pool over time only.
        x = self.bn1(self.conv1(frames.transpose(1, 2).unsqueeze(1))).relu()
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        variance, mean = torch.var_mean(x.flatten(1, 2), dim=-1)
        return self.seg_1(torch.cat([mean, (variance + 1e-7).sqrt()], dim=1))


@lru_cache(maxsize=1)
def _load_encoder(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    # Training speaker IDs have no role in grouping the current recording.
    state.pop("projection.weight")
    model = _SentenceEncoder()
    model.load_state_dict(state)
    return model.eval().to(memory_format=torch.channels_last)


@lru_cache(maxsize=2)
def _encoder(*, local_files_only=False):
    from huggingface_hub import hf_hub_download

    try:
        path = hf_hub_download(_REPO, "avg_model.pt", revision=_REVISION, local_files_only=local_files_only)
        return _load_encoder(path)
    except Exception as error:
        raise RuntimeError(f"Could not load WeSpeaker. Check access to {_REPO} or the local model cache.") from error


def _mono_16k(samples, rate):
    from scipy.signal import resample_poly

    mono = np.asarray(samples, dtype=np.float32)
    if mono.ndim == 2:
        mono = mono.mean(axis=1)
    if mono.ndim != 1 or len(mono) < round(.6 * rate) or not np.isfinite(mono).all() or mono.std() < 1e-4:
        return None
    return resample_poly(mono, _RATE, rate) if rate != _RATE else mono


def _read_sentence(file, interval):
    rate = file.samplerate
    try:
        start, end = interval
        if isinstance(start, bool) or isinstance(end, bool) or not (0 <= start < end <= len(file) / rate):
            return None
        first, stop = round(start * rate), round(end * rate)
    except (TypeError, ValueError, OverflowError):
        return None
    if stop - first < round(0.6 * rate):
        return None
    # The sentence planner caps phrases at 15s, except for individual words
    # with exceptionally long ASR timestamps. Bound the audio read either way.
    file.seek(first)
    samples = file.read(min(stop - first, 15 * rate), dtype="float32", always_2d=True)
    return _mono_16k(samples, rate)


def _speech_only(audio, detector):
    from silero_vad import get_speech_timestamps

    # Room noise can produce highly similar embeddings across unrelated
    # speakers. Reject mostly silent lines and trim quiet edges only here,
    # leaving the original sentence timing unchanged for voice conversion.
    regions = get_speech_timestamps(audio, detector, sampling_rate=_RATE, threshold=0.35,
                                    min_speech_duration_ms=100, speech_pad_ms=50)
    if sum(r["end"] - r["start"] for r in regions) < 0.45 * _RATE:
        return None
    return audio[regions[0]["start"]:regions[-1]["end"]]


@torch.inference_mode()
def _unit_vector(audio, model):
    from torchaudio.compliance.kaldi import fbank

    # WeSpeaker uses 16-bit scale, 80 log Mel bins and per-utterance mean normalization.
    features = fbank(torch.from_numpy(audio[None]) * 32768, sample_frequency=_RATE,
                     num_mel_bins=80, window_type="hamming", frame_length=25, frame_shift=10,
                     dither=0, use_energy=False)
    features -= features.mean(dim=0)
    vector = model(features.unsqueeze(0))[0].numpy()
    norm = np.linalg.norm(vector)
    return vector / norm if np.isfinite(norm) and norm > 0 else None


@torch.inference_mode()
def embed_sentences(source: str, intervals: list[tuple[float, float]]) -> np.ndarray:
    """Return one unit vector per interval, leaving unusable rows at zero."""
    from silero_vad import load_silero_vad

    result = np.zeros((len(intervals), _DIM), dtype=np.float32)
    model = None
    detector = None
    with sf.SoundFile(source) as file:
        for row, interval in enumerate(intervals):
            audio = _read_sentence(file, interval)
            if audio is None:
                continue
            if detector is None:
                # The bundled Silero detector is stateful. Keep one per request.
                detector = load_silero_vad()
            audio = _speech_only(audio, detector)
            if audio is None:
                continue
            if model is None:
                with _LOAD_LOCK:
                    model = _encoder(local_files_only=False)
            vector = _unit_vector(audio, model)
            if vector is not None:
                result[row] = vector
    return result


def reference_comparison(path, *, local_files_only=True):
    """Compare aligned turns to one prepared reference, returning scalar scores.

    Diagnostics use cached weights and skip failures. An explicit measurement
    can fetch WeSpeaker and reports file or inference errors to the caller.
    Either mode returns an empty report for insufficient audio.
    """
    def unavailable(original, raw_render, final, rate):
        return {}

    try:
        with sf.SoundFile(path) as file:
            audio = _read_sentence(file, (0, min(_COMPARISON_SECONDS, len(file) / file.samplerate)))
    except Exception as error:
        if not local_files_only:
            raise RuntimeError("Could not read the target voice. Check that the reference is still available.") from error
        return unavailable
    if audio is None:
        return unavailable
    try:
        with _LOAD_LOCK:
            model = _encoder(local_files_only=local_files_only)
        target = _unit_vector(audio, model)
        if target is None:
            return unavailable
        short_target = len(audio) < 2 * _RATE
    except Exception as error:
        if not local_files_only:
            raise RuntimeError(f"WeSpeaker could not analyze the target voice. Check access to {_REPO} "
                               "or the local model cache.") from error
        return unavailable

    def compare(original, raw_render, final, rate):
        try:
            # Use identical windows for all three signals. Independent activity
            # detection could discard a dropout or the end of a short word.
            count = min(len(original), _COMPARISON_SECONDS * rate)
            report = {"analyzed_seconds": float(count / rate), "short_clip": bool(short_target or count < 2 * rate)}
            vectors = {"target": target}
            for name, samples in (("original", original), ("raw", raw_render), ("final", final)):
                if samples is None and name == "raw":
                    continue
                if len(samples) < count:
                    return {}
                mono = _mono_16k(normalized_samples(samples[:count]), rate)
                if mono is None:
                    return {}
                vector = _unit_vector(mono, model)
                if vector is None:
                    return {}
                for other, previous in vectors.items():
                    key = f"{name}_vs_target" if other == "target" else f"{other}_vs_{name}"
                    report[key] = float(np.clip(vector @ previous, -1, 1))
                vectors[name] = vector
            return report
        except Exception as error:
            if not local_files_only:
                raise RuntimeError("WeSpeaker could not compare the original and converted speech.") from error
            return {}

    return compare
