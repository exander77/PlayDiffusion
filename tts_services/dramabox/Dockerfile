FROM rocm/pytorch:rocm7.2.1_ubuntu24.04_py3.12_pytorch_release_2.9.1

WORKDIR /opt/dramabox
ENV HF_HOME=/app/.cache/huggingface \
    PYTHONPATH=/opt/dramabox:/opt/perth/src

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg git libsndfile1 && rm -rf /var/lib/apt/lists/*

# Preserve ROCm PyTorch, use native SDPA and skip the upstream Gradio and
# optional CUDA-only denoising dependencies.
COPY dramabox/requirements.txt /tmp/dramabox-requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip <<'SH'
set -eu
python -m pip list --format=freeze | grep -Ei '^(torch|torchaudio|torchvision|triton)==' > /tmp/amd-wheels.txt
python -m pip install -c /tmp/amd-wheels.txt -r /tmp/dramabox-requirements.txt
SH

ARG DRAMABOX_REVISION=b6120855f60c22c4a795a3e6e1f3abc4f13c0d55
ARG PERTH_REVISION=ff1c8ac55a976971245cdd53c18d6131ca00d993
RUN <<'SH'
set -eu
git init -q
git fetch --depth 1 https://github.com/resemble-ai/DramaBox.git "$DRAMABOX_REVISION"
git checkout FETCH_HEAD -- LICENSE ltx2/ltx_core ltx2/ltx_pipelines src/inference_server.py src/audio_conditioning.py src/duration_estimator.py src/text_chunker.py
rm -rf .git
git init -q /opt/perth
git -C /opt/perth fetch --depth 1 https://github.com/resemble-ai/Perth.git "$PERTH_REVISION"
git -C /opt/perth checkout FETCH_HEAD -- LICENSE src/perth
rm -rf /opt/perth/.git
python -c 'import torch, torchaudio, bitsandbytes, perth; from src.inference_server import TTSServer; assert torch.version.hip; perth.PerthImplicitWatermarker()'
SH

COPY dramabox/runtime.py dramabox/service.py ./
EXPOSE 7874
CMD ["python", "-m", "uvicorn", "service:app", "--host", "127.0.0.1", "--port", "7874"]
