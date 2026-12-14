"""Optional local speech cleanup on generated mono speech, before mixing."""

import io
import os

import httpx
import numpy as np
import soundfile as sf

from .voice_service import _resample, _wav


MODELS = {
    "deepfilter": ("DeepFilterNet3", 48000, 7880),
    "resemble-enhance": ("Resemble Enhance", 44100, 7881),
}


class VoiceCleaner:
    def __init__(self, model):
        if model not in MODELS:
            raise ValueError("Choose a supported voice cleanup model.")
        self.name, self.rate, port = MODELS[model]
        self.model = model
        key = f"PLAYDIFFUSION_{model.upper().replace('-', '_')}_URL"
        self.url = os.getenv(key, f"http://127.0.0.1:{port}").rstrip("/")

    def _request(self, files=None):
        try:
            if files is None:
                response = httpx.get(f"{self.url}/health", timeout=5., trust_env=False)
            else:
                response = httpx.post(f"{self.url}/enhance", files=files,
                                      timeout=httpx.Timeout(600., connect=5.), trust_env=False)
        except httpx.ConnectError as error:
            raise RuntimeError(f"Cannot reach {self.name}. Turn off Voice cleanup or start the worker with "
                               f"docker compose up -d --build {self.model}") from error
        except httpx.RequestError as error:
            raise RuntimeError(f"{self.name} cleanup failed: {error}") from error
        if not response.is_success:
            try:
                message = response.json().get("detail")
            except (ValueError, AttributeError):
                message = None
            raise RuntimeError(f"{self.name} returned HTTP {response.status_code}. {str(message or response.text)[:500]}")
        return response

    def check_available(self):
        """Check the selected worker before spending time synthesizing new takes."""
        self._request()

    def __call__(self, samples, rate):
        if not np.any(samples):
            return samples
        native = _resample(samples, rate, self.rate)
        response = self._request({"audio": ("converted.wav", _wav(native, self.rate), "audio/wav")})
        try:
            cleaned, sample_rate = sf.read(io.BytesIO(response.content), dtype="float32")
        except sf.LibsndfileError as error:
            raise RuntimeError(f"{self.name} did not return valid audio.") from error
        if sample_rate != self.rate or cleaned.shape != native.shape or not np.isfinite(cleaned).all():
            raise RuntimeError(f"{self.name} must return finite mono audio at {self.rate} Hz with the same duration.")
        # Polyphase resampling rounds up on each pass. Remove only those extra frames.
        return _resample(cleaned, self.rate, rate)[:len(samples)]
