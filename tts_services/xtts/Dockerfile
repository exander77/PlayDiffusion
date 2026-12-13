FROM rocm/pytorch:rocm7.2.1_ubuntu24.04_py3.12_pytorch_release_2.9.1

WORKDIR /opt/xtts
ENV HF_HOME=/app/.cache/huggingface

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libsndfile1 && rm -rf /var/lib/apt/lists/*

COPY xtts/requirements.txt /tmp/xtts-requirements.txt
# Coqui checks for the torchcodec distribution at import time on PyTorch 2.9.
# The actual WAV reader uses SoundFile to avoid loading torchcodec's native library.
RUN --mount=type=cache,target=/root/.cache/pip <<'SH'
set -eu
python -m pip list --format=freeze | grep -Ei '^(torch|torchaudio|torchvision|triton)==' > /tmp/amd-wheels.txt
python -m pip install -c /tmp/amd-wheels.txt -r /tmp/xtts-requirements.txt
SH
RUN python -c "import torch, torchaudio; from TTS.tts.models.xtts import Xtts; assert torch.version.hip"

COPY xtts/runtime.py service.py ./
EXPOSE 7866
CMD ["python", "-m", "uvicorn", "service:app", "--host", "127.0.0.1", "--port", "7866"]
