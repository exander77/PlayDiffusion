"""CosyVoice3 zero-shot and cross-lingual synthesis, with Base or RL weights."""

import hashlib
import os
from functools import lru_cache, partial
from io import StringIO
from pathlib import Path

import numpy as np
import soundfile as sf


RATE = 24000
_MODEL = "FunAudioLLM/Fun-CosyVoice3-0.5B-2512"
_REVISION = "29e01c4e8d000f4bcd70751be16fa94bf3d85a18"
_CONFIG_SHA256 = "f5a6b2c6f05139d0f18861a1fe506f751e787026b77c05f7e8fef9f8a4405965"
_PROMPT = "You are a helpful assistant.<|endofprompt|>"
_WEIGHTS = {"base": "llm.pt", "rl": "llm.rl.pt"}


def _checkpoint():
    variant = os.getenv("COSYVOICE_TTS_VARIANT", "base")
    if variant not in _WEIGHTS:
        raise RuntimeError("COSYVOICE_TTS_VARIANT must be base or rl.")
    llm = _WEIGHTS[variant]
    filenames = (
        "cosyvoice3.yaml", "campplus.onnx", "speech_tokenizer_v3.onnx", "flow.pt", "hift.pt",
        "CosyVoice-BlankEN/config.json", "CosyVoice-BlankEN/tokenizer_config.json",
        "CosyVoice-BlankEN/merges.txt", "CosyVoice-BlankEN/vocab.json", llm,
    )
    local = os.getenv("COSYVOICE_TTS_MODEL_DIR")
    if local:
        directory = Path(local)
        if not directory.is_absolute():
            raise RuntimeError("COSYVOICE_TTS_MODEL_DIR must be an absolute local path.")
        for filename in filenames:
            if not (directory / filename).is_file():
                raise RuntimeError(f"Local CosyVoice3 checkpoint is missing {filename}.")
    else:
        from huggingface_hub import hf_hub_download

        for filename in filenames:
            path = hf_hub_download(_MODEL, filename=filename, revision=_REVISION)
        directory = Path(path).parent
    return directory, llm


def _language_model(blank):
    import torch
    from cosyvoice.llm.llm import CosyVoice3LM, Qwen2Encoder
    from cosyvoice.utils.common import ras_sampling
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from transformers.modeling_utils import no_init_weights

    # Both published llm checkpoints contain the complete Qwen encoder.
    # Build its architecture without downloading or initializing a second
    # copy of the pretraining weights. Strict loading below fills all layers.
    config = Qwen2Config.from_json_file(str(blank / "config.json"))

    class CheckpointEncoder(Qwen2Encoder):
        def __init__(self):
            torch.nn.Module.__init__(self)
            with no_init_weights():
                self.model = Qwen2ForCausalLM(config)

    return CosyVoice3LM(
        llm_input_size=config.hidden_size, llm_output_size=config.hidden_size,
        speech_token_size=6561, llm=CheckpointEncoder(),
        sampling=partial(ras_sampling, top_p=0.8, top_k=25, win_size=10, tau_r=0.1),
    )


@lru_cache(maxsize=1)
def _load_model():
    import torch
    from cosyvoice.cli.frontend import CosyVoiceFrontEnd
    from cosyvoice.cli.model import CosyVoice3Model
    from cosyvoice.tokenizer.tokenizer import get_qwen_tokenizer
    from hyperpyyaml import load_hyperpyyaml

    directory, llm = _checkpoint()
    blank = directory / "CosyVoice-BlankEN"
    # HyperPyYAML can construct Python objects. Only evaluate the published
    # graph, even with a local checkpoint. Skip all training components.
    config = (directory / "cosyvoice3.yaml").read_bytes()
    if hashlib.sha256(config).hexdigest() != _CONFIG_SHA256:
        raise RuntimeError("Expected the pinned CosyVoice3 2512 inference configuration.")
    inference, _, _ = config.decode("utf-8").partition("\nhifigan:")
    models = load_hyperpyyaml(StringIO(inference), overrides={"llm": None})
    model = CosyVoice3Model(llm=_language_model(blank), flow=models["flow"], hift=models["hift"])
    for name, filename in (("llm", llm), ("flow", "flow.pt"), ("hift", "hift.pt")):
        weights = torch.load(directory / filename, map_location="cpu", mmap=True, weights_only=True)
        if name == "hift":
            weights = {k.removeprefix("generator."): v for k, v in weights.items()}
        layer = getattr(model, name)
        layer.load_state_dict(weights, strict=True, assign=True)
        layer.eval().to(model.device)
    # Release the temporary network parameters before ONNX Runtime prepares
    # its speech tokenizer. Both allocations otherwise peak at the same time.
    frontend = CosyVoiceFrontEnd(
        get_tokenizer=partial(get_qwen_tokenizer, token_path=str(blank),
                              version="cosyvoice3", skip_special_tokens=True),
        feat_extractor=models["mel_spec_transform1"],
        campplus_model=str(directory / "campplus.onnx"),
        speech_tokenizer_model=str(directory / "speech_tokenizer_v3.onnx"),
    )
    return frontend, model


def synthesize(text, reference, reference_text, language):
    transcript = (reference_text or "").strip()
    if language not in {"Auto", "Cross-lingual"}:
        raise ValueError("Choose Auto or Cross-lingual for CosyVoice3.")
    if language == "Auto" and not transcript:
        raise ValueError("Provide the reference transcript or choose Cross-lingual.")
    if "<|endofprompt|>" in text or "<|endofprompt|>" in transcript:
        raise ValueError("Omit <|endofprompt|> from the text and transcript. It is added automatically.")

    import torch
    from torchaudio.functional import resample

    samples, rate = sf.read(reference, dtype="float32")
    prompt = resample(torch.from_numpy(samples)[None], rate, RATE)
    frontend, model = _load_model()
    waves = []
    with torch.inference_mode():
        for segment in frontend.text_normalize(text, split=True):
            if language == "Cross-lingual":
                inputs = frontend.frontend_cross_lingual(_PROMPT + segment, prompt, RATE, "")
            else:
                inputs = frontend.frontend_zero_shot(segment, _PROMPT + transcript, prompt, RATE, "")
            result, = model.tts(**inputs, stream=False, speed=1.0)
            waves.append(result["tts_speech"].squeeze(0).float().cpu().numpy())
    if not waves:
        raise ValueError("Enter words to synthesize with CosyVoice3.")
    return RATE, np.concatenate(waves)
