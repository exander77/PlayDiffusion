FROM rocm/pytorch:rocm7.2.1_ubuntu24.04_py3.12_pytorch_release_2.9.1

WORKDIR /opt/seed-vc
ENV HF_HOME=/app/.cache/huggingface

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg git libsndfile1 && rm -rf /var/lib/apt/lists/*

# Upstream requirements install CUDA wheels and training packages. Keep AMD's
# existing torch stack and install the dependencies for the v2 inference path.
COPY requirements.txt /tmp/seed-vc-requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip <<'SH'
set -eu
python -m pip list --format=freeze | grep -Ei '^(torch|torchaudio|torchvision|triton)==' > /tmp/amd-wheels.txt
python -m pip install -c /tmp/amd-wheels.txt -r /tmp/seed-vc-requirements.txt
python -c "import torch, torchaudio; from transformers import HubertModel; assert torch.version.hip"
SH

ARG SEED_VC_REVISION=51383efd921027683c89e5348211d93ff12ac2a8
RUN git init -q && \
    git fetch --depth 1 https://github.com/Plachtaa/seed-vc.git "$SEED_VC_REVISION" && \
    git checkout FETCH_HEAD -- LICENSE configs/v2 modules hf_utils.py inference_v2.py && \
    rm -rf .git

COPY timbre-output.patch /tmp/timbre-output.patch
RUN git apply /tmp/timbre-output.patch && python -c "from modules.v2.vc_wrapper import VoiceConversionWrapper; from modules.bigvgan.bigvgan import BigVGAN"
COPY service.py runtime.py ./

EXPOSE 7861
CMD ["python", "-m", "uvicorn", "service:app", "--host", "127.0.0.1", "--port", "7861"]
