"""WAV client for the optional local voice conversion services."""

import io
import os
from dataclasses import dataclass
from math import gcd

import httpx
import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt


@dataclass(frozen=True)
class VoiceService:
    name: str
    url_variable: str
    port: int
    rate: int
    reference_seconds: int
    lead: int
    tail: int
    tolerance: int = 0


SERVICES = {
    # Give isolated words some space on both sides, plus two 256-sample
    # mel frames at the end. Crop the guards before returning to the mixer.
    "seed-vc": VoiceService("Seed-VC v2", "PLAYDIFFUSION_SEED_VC_URL", 7861, 22050, 25, 3528, 3528 + 512, 512),
    # Chatterbox fades in over the first 40 ms. Protect the onset with two
    # 40 ms tokens, then crop the guards at the model's native sample rate.
    "chatterbox": VoiceService("ChatterboxVC", "PLAYDIFFUSION_CHATTERBOX_URL", 7862, 24000, 10, 1920, 1920, 1920),
    "cosyvoice": VoiceService("CosyVoice 3", "PLAYDIFFUSION_COSYVOICE_URL", 7868, 24000, 10, 1920, 1920),
    "miocodec": VoiceService("MioCodec 44.1 kHz v2", "PLAYDIFFUSION_MIOCODEC_URL", 7869, 44100, 15, 0, 0),
    "vevo2": VoiceService("Vevo2 FM", "PLAYDIFFUSION_VEVO2_URL", 7870, 24000, 10, 1920, 1920),
    "humaneness": VoiceService("LAION Humaneness", "PLAYDIFFUSION_HUMANENESS_URL", 7871, 24000, 10, 1920, 1920),
}


def _wav(data, rate):
    buffer = io.BytesIO()
    sf.write(buffer, data, rate, format="WAV", subtype="FLOAT")
    return buffer.getvalue()


def _resample(data, source_rate, target_rate):
    if source_rate == target_rate:
        return data
    factor = gcd(source_rate, target_rate)
    return resample_poly(data, target_rate // factor, source_rate // factor)


def _seed_offset(source, rendered, rate):
    """Estimate a small, constant timing error from speech energy in four bands."""
    if len(source) < .3 * rate:
        return 0
    step = round(.002 * rate)
    count = len(source) // step
    waves = np.stack((source, rendered))
    envelopes = []
    for band in ((100, 500), (500, 1500), (1500, 3500), (3500, 7500)):
        filtered = sosfilt(butter(2, band, btype="bandpass", fs=rate, output="sos"), waves)
        power = np.mean(filtered[:, :count * step].reshape(2, count, step) ** 2, axis=2)
        levels = np.log(power + np.maximum(power.mean(axis=1, keepdims=True) * .005, 1e-12))
        levels -= levels.mean(axis=1, keepdims=True)
        envelopes.append(levels / np.maximum(.1, levels.std(axis=1, keepdims=True)))
    a, b = np.stack(envelopes, axis=-1)
    # Use the same interior for every candidate. Ignore ambiguous matches
    # and small improvements to avoid moving already well-timed speech.
    radius = 15
    scores = [np.mean(a[radius:-radius] * b[i:i + count - 2 * radius])
              for i in range(2 * radius + 1)]
    best = int(np.argmax(scores))
    if scores[best] < .55 or scores[best] - scores[radius] < .05:
        return 0
    return (best - radius) * step


class ServiceVoiceConverter:
    """Submit only the selected speech and reference, with no host file paths."""

    def __init__(self, backend, reference_path, *, steps=30, similarity=.7, intelligibility=0.,
                 seed=-1, reference_context=False, extra_guard_ms=0,
                 cosy_guidance=None, cosy_steps=None, humaneness_seed=None):
        self.backend = backend
        self.service = service = SERVICES[backend]
        self.extra_guard = round(extra_guard_ms * service.rate / 1000)
        self.settings = {}
        if backend == "seed-vc":
            if not 1 <= steps <= 100 or not 0 <= similarity <= 1 or not 0 <= intelligibility <= 1:
                raise ValueError("Seed-VC expects 1–100 steps and guidance values between 0 and 1.")
            self.settings = {"steps": str(int(steps)), "similarity": str(similarity),
                             "intelligibility": str(float(intelligibility))}
            if seed is None or not -1 <= seed <= 2147483647 or int(seed) != seed:
                raise ValueError("Choose a whole number from 0 to 2147483647 or -1 for a random take.")
            if seed != -1:
                self.settings["seed"] = str(int(seed))
        if backend == "miocodec" and reference_context:
            self.settings["reference_context"] = "1"
        if backend == "cosyvoice":
            if cosy_guidance is not None:
                if not 0 <= cosy_guidance <= 2:
                    raise ValueError("Choose CosyVoice guidance between 0 and 2.")
                self.settings["cosy_guidance"] = str(float(cosy_guidance))
            if cosy_steps is not None:
                if not 5 <= cosy_steps <= 30 or int(cosy_steps) != cosy_steps:
                    raise ValueError("Choose 5–30 whole CosyVoice flow steps.")
                self.settings["cosy_steps"] = str(int(cosy_steps))
        if backend == "humaneness" and humaneness_seed is not None:
            if not 0 <= humaneness_seed <= 2147483647 or int(humaneness_seed) != humaneness_seed:
                raise ValueError("Choose a whole Humaneness seed between 0 and 2147483647.")
            self.settings["humaneness_seed"] = str(int(humaneness_seed))
        self.url = os.getenv(service.url_variable, f"http://127.0.0.1:{service.port}").rstrip("/")
        with sf.SoundFile(reference_path) as f:
            ref = f.read(service.reference_seconds * f.samplerate, dtype="float32", always_2d=True).mean(axis=1)
            if len(ref) < f.samplerate or not np.isfinite(ref).all() or ref.std() < 1e-5:
                raise ValueError(f"Choose at least one second of audible reference speech for {service.name}.")
            self.reference = _wav(_resample(ref, f.samplerate, service.rate), service.rate)

    def __call__(self, source, rate):
        (output, offset), = self.convert_lines([source], rate)
        self.last_offset_ms = offset
        return output

    def convert_lines(self, sources, rate):
        """Convert selected short lines with one target, separated by quiet guards."""
        service = self.service
        contents = [_resample(source, rate, service.rate) for source in sources]
        lead, tail = service.lead, service.tail
        if self.backend == "chatterbox" and len(contents) == 1:
            # S3Gen fades its first token. If the selection already has a
            # quiet lead-in, extra padding can change the tokens of short words.
            x = contents[0]
            token = service.rate // 25
            if len(x) >= 8 * token and np.mean(x[:token] ** 2) < .016 * np.mean(x ** 2):
                lead, tail = 0, -len(x) % token
        # Alternate takes change the context on whole 40 ms boundaries.
        # Crop these extra samples at the native rate before mixing.
        lead += self.extra_guard
        tail += self.extra_guard
        # Keep each slice on an integer sample boundary at the model rate.
        parts = [np.pad(x, (lead, lead)) for x in contents]
        # A manually selected fragment can be shorter than the model's
        # minimum context. Discard this extra padding before the final mix.
        extra = max(tail - lead, round(.3 * service.rate) - sum(map(len, parts)))
        speech = np.pad(np.concatenate(parts), (0, extra))
        converted = self._request(speech)
        outputs = []
        start = lead
        for source, content, part in zip(sources, contents, parts, strict=True):
            offset = 0
            if self.backend == "seed-vc":
                offset = _seed_offset(content, converted[start:start + len(content)], service.rate)
            end = start + len(content) + lead
            output = _resample(converted[start + offset:end], service.rate, rate)
            if len(output) < len(source) or not np.isfinite(output).all():
                raise RuntimeError(f"{service.name} returned incomplete audio for this sentence.")
            outputs.append((output[:len(source)], 1000 * offset / service.rate))
            start += len(part)
        return outputs

    def _request(self, speech):
        service = self.service
        files = {"source": ("source.wav", _wav(speech, service.rate), "audio/wav"),
                 "reference": ("reference.wav", self.reference, "audio/wav")}
        try:
            response = httpx.post(f"{self.url}/convert", data=self.settings, files=files,
                                  timeout=httpx.Timeout(1200, connect=5), trust_env=False)
        except httpx.ConnectError as error:
            raise RuntimeError(f"Cannot connect to {service.name}. Start it with "
                               f"'docker compose --profile {self.backend} up -d --build' or choose PlayDiffusion.") from error
        except httpx.RequestError as error:
            raise RuntimeError(f"Check the {self.backend} logs. {service.name} did not complete the request.") from error
        if not response.is_success:
            try:
                detail = response.json().get("detail")
            except (ValueError, AttributeError):
                detail = None
            message = str(detail)[:400] if detail else f"Check the {self.backend} service logs."
            raise RuntimeError(f"{service.name} returned HTTP {response.status_code}. {message}")
        if "seed" in self.settings and response.headers.get("X-Seed-VC-Seed") != self.settings["seed"]:
            raise RuntimeError("The Seed-VC service did not confirm the requested seed. "
                               "Rebuild it with docker compose --profile seed-vc up -d --build or use -1.")
        if "reference_context" in self.settings and response.headers.get("X-Reference-Context") != "1":
            raise RuntimeError("The MioCodec service did not confirm reference context. "
                               "Rebuild it with docker compose --profile miocodec up -d --build or turn the option off.")
        for field in ("cosy_guidance", "cosy_steps", "humaneness_seed"):
            header = "X-" + field.replace("_", "-")
            if field in self.settings and response.headers.get(header) != self.settings[field]:
                raise RuntimeError(f"{service.name} did not confirm {field.replace('_', ' ')}. "
                                   f"Rebuild it with docker compose --profile {self.backend} up -d --build {self.backend}.")
        try:
            converted, output_rate = sf.read(io.BytesIO(response.content), dtype="float32")
        except sf.LibsndfileError as error:
            raise RuntimeError(f"{service.name} returned an unreadable audio file.") from error
        if (converted.ndim != 1 or output_rate != service.rate or not np.isfinite(converted).all()
                or abs(len(converted) - len(speech)) > service.tolerance):
            raise RuntimeError(f"{service.name} returned invalid audio or changed the duration of the sentence.")
        return converted
