FROM rocm/pytorch:rocm7.2.1_ubuntu24.04_py3.12_pytorch_release_2.9.1

WORKDIR /opt/chatterbox-mtl
ENV HF_HOME=/app/.cache/huggingface \
    PYTHONPATH=/opt/chatterbox-mtl/src:/opt/perth/src

RUN apt-get update && apt-get install -y --no-install-recommends \
    git libsndfile1 && rm -rf /var/lib/apt/lists/*

COPY multilingual/requirements.txt /tmp/mtl-requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip <<'SH'
set -eu
python -m pip list --format=freeze | grep -Ei '^(torch|torchaudio|torchvision|triton)==' > /tmp/amd-wheels.txt
python -m pip install -c /tmp/amd-wheels.txt -r /tmp/mtl-requirements.txt
# s3tokenizer declares training and development dependencies alongside inference.
python -m pip install --no-deps s3tokenizer==0.3.0
SH

ARG CHATTERBOX_REVISION=ab55923c27757c90cfcc407baa57dc25a7d25217
ARG PERTH_REVISION=ff1c8ac55a976971245cdd53c18d6131ca00d993
RUN git init -q && \
    git fetch --depth 1 https://github.com/resemble-ai/chatterbox.git "$CHATTERBOX_REVISION" && \
    git checkout FETCH_HEAD -- LICENSE src/chatterbox/mtl_tts.py src/chatterbox/models && rm -rf .git && \
    git init -q /opt/perth && \
    git -C /opt/perth fetch --depth 1 https://github.com/resemble-ai/Perth.git "$PERTH_REVISION" && \
    git -C /opt/perth checkout FETCH_HEAD -- LICENSE src/perth && rm -rf /opt/perth/.git

# Read the Chinese character table directly from the pinned model snapshot.
COPY multilingual/tokenizer.patch /tmp/tokenizer.patch
RUN git apply /tmp/tokenizer.patch && \
    python -c "import torch, torchaudio, perth; from chatterbox.mtl_tts import ChatterboxMultilingualTTS; assert torch.version.hip; perth.PerthImplicitWatermarker()"

COPY multilingual/runtime.py service.py ./
EXPOSE 7867
CMD ["python", "-m", "uvicorn", "service:app", "--host", "127.0.0.1", "--port", "7867"]
