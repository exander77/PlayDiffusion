"""Model selection, local reference transcription and optional TTS services."""

import io
import os
from dataclasses import dataclass

import numpy as np
import soundfile as sf

from .asr_cache import lookup_asr, store_asr
from .local_asr import has_repetition_loop, transcribe_local


@dataclass(frozen=True)
class SpeechService:
    label: str
    port: int
    languages: tuple[str, ...]
    hint: str


QWEN_LANGUAGES = ("Auto", "English", "Chinese", "Japanese", "Korean", "German",
                  "French", "Russian", "Portuguese", "Spanish", "Italian")
COSYVOICE_BACKENDS = ("cosyvoice-tts", "cosyvoice-rl")
# CosyVoice infers the output language from the text. Its two inference
# modes share the synthesis worker's language field.
COSYVOICE_MODES = ("Auto", "Cross-lingual")
_COSYVOICE_HINT = (
    "Try 3–10 seconds of clean speech. Enter the exact words in the reference or let local Whisper "
    "transcribe them. Cross-lingual uses the voice alone. Write the new text in Chinese, English, "
    "Japanese, Korean, German, Spanish, French, Italian or Russian."
)
FIRERED_LANGUAGES = ("English", "Arabic", "Cantonese", "Chinese", "Czech", "Dutch", "Finnish",
                     "French", "German", "Greek", "Hindi", "Indonesian", "Italian", "Japanese",
                     "Korean", "Polish", "Portuguese", "Romanian", "Russian", "Spanish", "Thai",
                     "Turkish", "Ukrainian", "Vietnamese")
XTTS_LANGUAGES = ("English", "Arabic", "Chinese", "Czech", "Dutch", "French", "German", "Hindi",
                  "Hungarian", "Italian", "Japanese", "Korean", "Polish", "Portuguese", "Russian",
                  "Spanish", "Turkish")
CHATTERBOX_LANGUAGES = ("English", "Arabic", "Chinese", "Danish", "Dutch", "Finnish", "French", "German",
                        "Greek", "Hebrew", "Hindi", "Italian", "Japanese", "Korean", "Malay", "Norwegian",
                        "Polish", "Portuguese", "Russian", "Spanish", "Swahili", "Swedish", "Turkish")
SERVICES = {
    "qwen-tts": SpeechService("Qwen3-TTS 1.7B Base", 7863, QWEN_LANGUAGES,
                              "For closer voice matching, provide a transcript of the reference."),
    "cosyvoice-tts": SpeechService("CosyVoice 3 0.5B Base", 7872, COSYVOICE_MODES, _COSYVOICE_HINT),
    "cosyvoice-rl": SpeechService("CosyVoice 3 0.5B RL", 7873, COSYVOICE_MODES, _COSYVOICE_HINT),
    "firered": SpeechService("FireRedTTS3 Base", 7864, FIRERED_LANGUAGES,
                             "Choose the output language. For best results, use a reference in the same language."),
    "chatterbox-tts": SpeechService("Chatterbox Turbo", 7865, ("English",),
                                    "English only. Use more than 5 seconds of reference speech. "
                                    "Try [laugh], [chuckle] or [cough]. Output includes the Perth watermark."),
    "xtts": SpeechService("XTTS-v2", 7866, XTTS_LANGUAGES,
                          "The [Coqui license](https://tts-hub.github.io/cpml/LICENSE.txt) "
                          "limits the model and its outputs to noncommercial use. Include the license or its URL "
                          "when sharing the audio. If you agree to its terms, "
                          "set `COQUI_TOS_AGREED=1` in your `.env` file."),
    "chatterbox-mtl": SpeechService("Chatterbox Multilingual", 7867, CHATTERBOX_LANGUAGES,
                                    "Choose the output language. Output includes the Perth watermark."),
}
LABELS = {"playdiffusion": "PlayDiffusion", "f5-tts": "F5-TTS",
          **{key: service.label for key, service in SERVICES.items()}}
WHISPER_MODELS = ("tiny", "base", "small", "medium", "large", "turbo")


def needs_transcript(backend, voice_only=False, cosy_mode="Auto"):
    """Keep the visible reference controls and the synthesis request in sync."""
    if backend in COSYVOICE_BACKENDS:
        return cosy_mode == "Auto"
    return backend in ("f5-tts", "firered") or (backend == "qwen-tts" and not voice_only)


def check_reference(reference, backend):
    if not reference:
        raise ValueError("Upload or record the reference voice first.")
    if backend not in LABELS:
        raise ValueError("Choose a text-to-speech model.")
    if backend == "playdiffusion":
        return
    duration = sf.info(reference).duration
    limit = 12 if backend == "f5-tts" else 30
    if not 1 <= duration <= limit:
        raise ValueError(f"Use 1–{limit} seconds of reference speech for {LABELS[backend]}.")
    if backend == "chatterbox-tts" and duration <= 5:
        raise ValueError("Chatterbox Turbo requires more than five seconds of reference speech.")


def transcribe_reference(reference, whisper_client, model, language):
    """Keep local ASR independent of the requested output language."""
    if model not in WHISPER_MODELS:
        raise ValueError("Choose a local Whisper model.")
    code = None if language == "auto" else language
    cached = lookup_asr(reference, "Local Whisper", model, language=code, allow_text_only=True)
    if cached:
        return cached[0]
    text, words = transcribe_local(whisper_client, reference, model, language=code)
    if not text.strip() or has_repetition_loop(text, words):
        raise ValueError("Could not transcribe the reference reliably. Enter the spoken words manually.")
    store_asr(reference, "Local Whisper", model, text.strip(), words, language=code, allow_text_only=True)
    return text.strip()


def _service_url(backend):
    variable = "PLAYDIFFUSION_" + backend.replace("-", "_").upper() + "_URL"
    return os.getenv(variable, f"http://127.0.0.1:{SERVICES[backend].port}").rstrip("/")


def synthesize_service(backend, text, reference, transcript, language):
    """Send only the chosen reference and synthesis inputs to the configured worker."""
    import httpx

    service = SERVICES[backend]
    if backend in COSYVOICE_BACKENDS:
        if language not in service.languages:
            raise ValueError(f"Choose a supported synthesis mode for {service.label}.")
        if needs_transcript(backend, cosy_mode=language):
            transcript = (transcript or "").strip()
            if not transcript:
                raise ValueError(f"Provide the reference transcript for {service.label} or choose Cross-lingual.")
        else:
            transcript = ""
    elif language not in service.languages:
        raise ValueError(f"Choose an output language supported by {service.label}.")
    check_reference(reference, backend)
    samples, rate = sf.read(reference, dtype="float32", always_2d=True)
    mono = samples.mean(axis=1)
    if not np.isfinite(mono).all() or mono.std() < 1e-5:
        raise ValueError("Choose a reference with audible speech.")
    stream = io.BytesIO()
    sf.write(stream, mono, rate, format="WAV", subtype="FLOAT")
    try:
        result = httpx.post(
            _service_url(backend) + "/synthesize",
            data={"text": text, "language": language, "reference_text": transcript},
            files={"reference": ("reference.wav", stream.getvalue(), "audio/wav")},
            timeout=httpx.Timeout(1800, connect=5), trust_env=False,
        )
    except httpx.ConnectError as error:
        raise RuntimeError(f"Cannot connect to {service.label}. Start it with "
                           f"'docker compose --profile {backend} up -d --build'.") from error
    except httpx.RequestError as error:
        raise RuntimeError(f"{service.label} did not complete the request. Check the {backend} logs.") from error
    if not result.is_success:
        try:
            detail = result.json().get("detail")
        except (ValueError, AttributeError):
            detail = None
        message = detail[:400] if isinstance(detail, str) else f"Check the {backend} logs."
        raise RuntimeError(f"{service.label} returned HTTP {result.status_code}. {message}")
    try:
        with sf.SoundFile(io.BytesIO(result.content)) as output:
            if output.format not in {"WAV", "WAVEX"} or output.channels != 1 or not 8000 <= output.samplerate <= 192000:
                raise RuntimeError(f"{service.label} returned an unexpected audio format.")
            samples = output.read(dtype="float32")
            if not samples.size or not np.isfinite(samples).all() or not samples.any():
                raise RuntimeError(f"{service.label} returned invalid or silent speech.")
            return output.samplerate, samples / max(1.0, np.abs(samples).max())
    except sf.LibsndfileError as error:
        raise RuntimeError(f"{service.label} returned an unreadable WAV.") from error
