FROM rocm/pytorch:rocm7.2.1_ubuntu24.04_py3.12_pytorch_release_2.9.1

WORKDIR /opt/qwen-tts
ENV HF_HOME=/app/.cache/huggingface

RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 sox && rm -rf /var/lib/apt/lists/*

COPY qwen/requirements.txt /tmp/qwen-tts-requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip <<'SH'
set -eu
python -m pip list --format=freeze | grep -Ei '^(torch|torchaudio|torchvision|triton)==' > /tmp/amd-wheels.txt
python -m pip install -c /tmp/amd-wheels.txt -r /tmp/qwen-tts-requirements.txt
# Keep the ROCm torch stack and omit the upstream CLI's separate Gradio UI.
python -m pip install --no-deps qwen-tts==0.1.1
python -c "import torch, torchaudio; from qwen_tts import Qwen3TTSModel; assert torch.version.hip"
SH

COPY qwen/runtime.py service.py ./
EXPOSE 7863
CMD ["python", "-m", "uvicorn", "service:app", "--host", "127.0.0.1", "--port", "7863"]
