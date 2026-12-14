FROM rocm/pytorch:rocm7.2.1_ubuntu24.04_py3.12_pytorch_release_2.9.1

WORKDIR /opt/cineforge
ENV HF_HOME=/app/.cache/huggingface \
    PYTHONPATH=/opt/cineforge \
    TOKENIZERS_PARALLELISM=false

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg git libsndfile1 && rm -rf /var/lib/apt/lists/*

COPY cineforge/requirements.txt /tmp/cineforge-requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip <<'SH'
set -eu
python -m pip list --format=freeze | grep -Ei '^(torch|torchaudio|torchvision|triton)==' > /tmp/amd-wheels.txt
# face-alignment requests a second OpenCV distribution. Use headless OpenCV.
grep -v '^face-alignment' /tmp/cineforge-requirements.txt >/tmp/requirements.txt
python -m pip install -c /tmp/amd-wheels.txt -r /tmp/requirements.txt
python -m pip install --no-deps face-alignment==1.4.1
SH

ARG SPACE_REVISION=15ecf42a5208a6755723b19e94927da13b8d26cd
RUN <<'SH'
set -eu
git init -q
git fetch --depth 1 https://huggingface.co/spaces/FunAudioLLM/Fun-CineForge-Demo "$SPACE_REVISION"
git checkout FETCH_HEAD -- LICENSE funcineforge speaker_diarization decode_conf pretrained_models/funcineforge_zh_en/llm/config.yaml
rm -rf .git
# The Space uses only the visual pools when given a selected time interval.
# Skip ModelScope's unused VAD pipeline and the optional MoviePy muxer.
sed -i '0,/^    raise ImportError("Please install modelscope/{ /^try:$/,/^    raise ImportError("Please install modelscope/d; }' speaker_diarization/run.py
sed -i '/^from moviepy/d' funcineforge/models/inference_model.py
# The published model states include optimizer tensors. Map on demand.
sed -i 's/torch.load(path, map_location=map_location)/torch.load(path, map_location=map_location, mmap=True, weights_only=True)/' funcineforge/utils/load_pretrained_model.py
python -c 'import torch, torchaudio; assert torch.version.hip; from funcineforge import AutoFrontend; import funcineforge.models; from speaker_diarization.run import GlobalModels'
SH

COPY cineforge/runtime.py cineforge/service.py ./
EXPOSE 7876
CMD ["python", "-m", "uvicorn", "service:app", "--host", "127.0.0.1", "--port", "7876"]
