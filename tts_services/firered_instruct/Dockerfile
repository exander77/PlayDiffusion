FROM rocm/pytorch:rocm7.2.1_ubuntu24.04_py3.12_pytorch_release_2.9.1

# These layers use the same local build cache as firered/Dockerfile.
WORKDIR /opt/firered
ENV HF_HOME=/app/.cache/huggingface

RUN apt-get update && apt-get install -y --no-install-recommends \
    git libsndfile1 && rm -rf /var/lib/apt/lists/*

COPY firered/requirements.txt /tmp/firered-requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip <<'SH'
set -eu
python -m pip list --format=freeze | grep -Ei '^(torch|torchaudio|torchvision|triton)==' > /tmp/amd-wheels.txt
python -m pip install -c /tmp/amd-wheels.txt -r /tmp/firered-requirements.txt
SH

ARG FIRERED_REVISION=7a1f3a7282ff184cc1c7f070556baaf5f08b5216
RUN git init -q && \
    git fetch --depth 1 https://github.com/FireRedTeam/FireRedTTS3.git "$FIRERED_REVISION" && \
    git checkout FETCH_HEAD -- LICENSE fireredtts3 && rm -rf .git

# Both cores use the same Qwen3 configuration and RedAE codec.
COPY firered/torch-backend.patch /tmp/torch-backend.patch
RUN git apply /tmp/torch-backend.patch && \
    python -c "import torch, torchaudio; from fireredtts3.core import FireRedTTS3; assert torch.version.hip"

COPY firered_instruct/instruct.patch /tmp/instruct.patch
RUN git apply /tmp/instruct.patch && python -c "from fireredtts3.core import FireRedTTS3Instruct"
COPY firered_instruct/service.py ./
EXPOSE 7878
CMD ["python", "-m", "uvicorn", "service:app", "--host", "127.0.0.1", "--port", "7878"]
