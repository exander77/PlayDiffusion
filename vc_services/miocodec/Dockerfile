FROM rocm/pytorch:rocm7.2.1_ubuntu24.04_py3.12_pytorch_release_2.9.1

WORKDIR /opt/miocodec-vc
# The official WavLM extractor downloads via torchaudio, outside HF_HOME.
ENV HF_HOME=/app/.cache/huggingface \
    TORCH_HOME=/app/.cache/huggingface/torch \
    PYTHONPATH=/opt/miocodec-vc/src

COPY miocodec/requirements.txt /tmp/miocodec-requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip <<'SH'
set -eu
python -m pip list --format=freeze | grep -Ei '^(torch|torchaudio|torchvision|triton)==' > /tmp/amd-wheels.txt
python -m pip install -c /tmp/amd-wheels.txt -r /tmp/miocodec-requirements.txt
SH

ARG MIOCODEC_REVISION=f41765d4d6f48649461fbb0c67add80169ce0f00
RUN git init -q && \
    git fetch --depth 1 https://github.com/Aratako/MioCodec.git "$MIOCODEC_REVISION" && \
    git checkout FETCH_HEAD -- LICENSE licenses src/miocodec && rm -rf .git && \
    python -c "import torch, torchaudio; from miocodec import MioCodecModel, load_audio; assert torch.version.hip"

COPY service.py miocodec/runtime.py ./
EXPOSE 7869
CMD ["python", "-m", "uvicorn", "service:app", "--host", "127.0.0.1", "--port", "7869"]
