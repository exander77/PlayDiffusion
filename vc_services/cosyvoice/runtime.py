"""Use the CosyVoice3 speech-to-speech path without loading a text model."""

from contextlib import contextmanager
from functools import lru_cache
from io import StringIO
from pathlib import Path

import numpy as np
import soundfile as sf


RATE = 24000
SUPPORTS_COSY_OPTIONS = True
_TOKEN = RATE // 25
_MODEL = "FunAudioLLM/Fun-CosyVoice3-0.5B-2512"
_REVISION = "29e01c4e8d000f4bcd70751be16fa94bf3d85a18"


@lru_cache(maxsize=1)
def _load_model():
    import torch
    from cosyvoice.cli.frontend import CosyVoiceFrontEnd
    from cosyvoice.cli.model import CosyVoice3Model
    from huggingface_hub import hf_hub_download
    from hyperpyyaml import load_hyperpyyaml

    def file(name):
        return hf_hub_download(_MODEL, filename=name, revision=_REVISION)

    # Keep the published flow, vocoder and mel extractor. The rest of the
    # pinned configuration creates discriminators and a training dataset.
    config = Path(file("cosyvoice3.yaml")).read_text(encoding="utf-8")
    inference, _, _ = config.partition("\nhifigan:")
    models = load_hyperpyyaml(StringIO(inference), overrides={"llm": None})
    if models["sample_rate"] != RATE or models["token_frame_rate"] != 25:
        raise RuntimeError("Unexpected CosyVoice3 audio configuration.")
    frontend = CosyVoiceFrontEnd(
        get_tokenizer=lambda: None,
        feat_extractor=models["mel_spec_transform1"],
        campplus_model=file("campplus.onnx"),
        speech_tokenizer_model=file("speech_tokenizer_v3.onnx"),
    )
    model = CosyVoice3Model(llm=None, flow=models["flow"], hift=models["hift"])
    for name in ("flow", "hift"):
        weights = torch.load(file(name + ".pt"), map_location="cpu", mmap=True, weights_only=True)
        if name == "hift":
            weights = {k.removeprefix("generator."): v for k, v in weights.items()}
        layer = getattr(model, name)
        layer.load_state_dict(weights, strict=True, assign=True)
        layer.eval().to(model.device)
    return frontend, model


def _read(path):
    import torch

    samples, rate = sf.read(path, dtype="float32")
    if rate != RATE or samples.ndim != 1 or not _TOKEN <= samples.size <= RATE * 30:
        raise ValueError("CosyVoice3 requires 40 ms to 30 seconds of mono 24 kHz speech.")
    # Prompt mels are 20 ms, speech tokens 40 ms. A partial prompt token
    # would shift the first converted phoneme by one mel frame.
    padded = np.pad(samples, (0, -len(samples) % _TOKEN))
    return torch.from_numpy(padded)[None], len(samples)


@contextmanager
def _flow_options(model, guidance, steps):
    """Apply overrides only for this request, under the service inference lock."""
    if guidance is None and steps is None:
        yield
        return
    decoder = model.flow.decoder
    previous = decoder.inference_cfg_rate

    def set_steps(module, args, kwargs):
        # CausalMaskedDiffWithDiT.inference passes n_timesteps=10 explicitly.
        # Override that keyword without replacing upstream token2wav or tts.
        return args, {**kwargs, "n_timesteps": steps}

    hook = decoder.register_forward_pre_hook(set_steps, with_kwargs=True) if steps is not None else None
    try:
        if guidance is not None:
            decoder.inference_cfg_rate = guidance
        yield
    finally:
        decoder.inference_cfg_rate = previous
        if hook is not None:
            hook.remove()


def convert(source, reference, *, cosy_guidance=None, cosy_steps=None):
    import torch

    if cosy_guidance is not None and not 0 <= cosy_guidance <= 2:
        raise ValueError("CosyVoice3 guidance must be between 0 and 2.")
    if cosy_steps is not None and (not isinstance(cosy_steps, int) or not 5 <= cosy_steps <= 30):
        raise ValueError("CosyVoice3 requires 5–30 whole flow steps.")
    speech, length = _read(source)
    prompt, _ = _read(reference)
    frontend, model = _load_model()
    with torch.inference_mode():
        inputs = frontend.frontend_vc(speech, prompt, RATE)
        if inputs["source_speech_token"].shape[1] != speech.shape[1] // _TOKEN:
            raise RuntimeError("Unexpected number of CosyVoice3 speech tokens.")
        # This is the upstream inference_vc path. Source tokens bypass the
        # language model, preserving the original delivery on its own clock.
        with _flow_options(model, cosy_guidance, cosy_steps):
            result, = model.tts(**inputs, stream=False, speed=1.0)
        audio = result["tts_speech"]
        if audio.shape != speech.shape or not torch.isfinite(audio).all():
            raise RuntimeError("CosyVoice3 returned an invalid or incomplete waveform.")
        return RATE, audio[0, :length].float().cpu().numpy()
