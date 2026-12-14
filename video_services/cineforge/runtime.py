"""One timed dialogue turn using the official Fun-CineForge Space's visual and speech models."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download, try_to_load_from_cache

MODEL = "FunAudioLLM/Fun-CineForge"
REVISION = "b57d93ef30188df5086dd74f26bb768b1b8776b4"
WEIGHTS = Path("pretrained_models")
FILES = (
    "asd.onnx", "version-RFB-320.onnx", "face_recog_ir101.onnx", "fqa.onnx", "fun_2d.pth", "fun_2d.zip",
    "funcineforge_zh_en/camplus.onnx",
    "funcineforge_zh_en/llm/ds-model.pt.best/mp_rank_00_model_states.pt",
    "funcineforge_zh_en/flow/ds-model.pt.best/mp_rank_00_model_states.pt",
    "funcineforge_zh_en/vocoder/ds-model.pt.best/avg_5_removewn.pt",
    "funcineforge_zh_en/flow/config.yaml", "funcineforge_zh_en/vocoder/config.yaml",
    "funcineforge_zh_en/vocoder/hift_causal.hyper.yaml",
    *("Qwen2-0.5B-CosyVoice-BlankEN/" + name for name in
      ("config.json", "generation_config.json", "merges.txt", "model.safetensors",
       "tokenizer_config.json", "vocab.json")),
)
# TorchScript includes executable instructions. Check against the pinned LFS object.
FAN_SHA256 = "cd938726adb1f15f361263cce2db9cb820c42585fa8796ec72ce19107f369a46"


class SetupError(RuntimeError):
    pass


def missing():
    return [name for name in FILES
            if not isinstance(try_to_load_from_cache(MODEL, name, revision=REVISION), str)]


def prepare():
    """Link the public HF cache without modifying it or replacing the Space's LLM config."""
    for name in FILES:
        try:
            src = Path(hf_hub_download(MODEL, name, revision=REVISION))
        except OSError as exc:
            raise SetupError(f"Cannot load {name}. Run docker compose run --rm cineforge "
                             "python runtime.py --download to populate the Hugging Face cache.") from exc
        if name == "fun_2d.zip":
            with src.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != FAN_SHA256:
                    raise SetupError("Invalid Fun-CineForge facial landmark weights in the cache.")
        dst = WEIGHTS / name
        dst.parent.mkdir(exist_ok=True, parents=True)
        if dst.is_symlink():
            dst.unlink()
        dst.symlink_to(src.absolute())


@lru_cache(maxsize=1)
def _load():
    import torch
    from funcineforge import AutoFrontend
    from speaker_diarization.run import GlobalModels

    if not torch.cuda.is_available():
        raise SetupError("Fun-CineForge requires GPU access. Check /dev/kfd and /dev/dri for ROCm.")
    prepare()
    # Use the CPU for ONNX models and visual tracking. ROCm runs the LLM, flow and vocoder.
    visual = GlobalModels(config_path="decode_conf/diar.yaml", pretrained_dir=str(WEIGHTS),
                          device="cpu", batch_size=1)
    engine = AutoFrontend(str(WEIGHTS), "decode_conf/decode.yaml", None, "cuda:0")
    engine.model.model.eval()
    return visual, engine


def _script(video, frames, features, reference, turn):
    # One monologue spanning the already trimmed selection. Unknown age and gender
    # are represented by the dataset's ignore ID, as in the upstream demo.
    duration = frames / 25
    return {
        "utt": "clip_0", "type": "独白", "start": 0.0, "end": duration, "speech_length": frames,
        "messages": [
            {"role": "text", "content": turn.text},
            {"role": "vocal", "content": str(reference)},
            {"role": "video", "content": str(video)},
            {"role": "face", "content": str(features)},
            {"role": "dialogue", "content": [{"start": 0., "duration": duration,
                                              "spk": "1", "gender": "unknown", "age": "unknown"}]},
            {"role": "clue", "content": turn.direction},
        ],
    }


def dub(video, frames, source, reference, turn, seed):
    from funcineforge.datasets import FunCineForgeDS
    from speaker_diarization.local.vision_processer import VisionProcesser

    visual, engine = _load()
    features = video.with_suffix(".pkl")
    processor = VisionProcesser(str(video), str(source), [[0., frames / 25]], str(features),
                                visual, conf=visual.conf)
    try:
        processor.run()
        detections = len(processor.active_facial_embs["faceI"])
    finally:
        processor.close()
    script = video.with_suffix(".jsonl")
    script.write_text(json.dumps(_script(video, frames, features, reference, turn)) + "\n", encoding="utf-8")
    dataset = FunCineForgeDS(str(script), **engine.dataset_conf)
    # Call the same inner inference as AutoFrontend and collect the returned
    # waveform. Its optional MoviePy muxer would re-encode the picture.
    item = dataset[0]
    runner = engine.model
    options = dict(runner.kwargs, random_seed=seed, output_dir=None)
    results, _ = runner.model.inference(data_in=[item], data_lengths=1, key=[item["utt"]], **options)
    wave = results[0][0]
    if wave is None:
        raise RuntimeError("The model generated no audio tokens.")
    samples = wave[0].detach().float().cpu().numpy()
    if samples.ndim != 1 or not np.isfinite(samples).all() or samples.std() < 1e-6 or not samples.size:
        raise RuntimeError("The model returned invalid or silent speech.")
    return runner.model.sample_rate, samples, detections


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--download", required=True, action="store_true")
    parser.parse_args()
    prepare()
    print("Fun-CineForge weights ready.")
