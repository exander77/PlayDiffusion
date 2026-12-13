FROM rocm/pytorch:rocm7.2.1_ubuntu24.04_py3.12_pytorch_release_2.9.1

WORKDIR /opt/vevo2
ENV HF_HOME=/app/.cache/huggingface

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg git libsndfile1 && rm -rf /var/lib/apt/lists/*

COPY vevo2/requirements.txt /tmp/vevo2-requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip <<'SH'
set -eu
python -m pip list --format=freeze | grep -Ei '^(torch|torchaudio|torchvision|triton)==' > /tmp/amd-wheels.txt
python -m pip install -c /tmp/amd-wheels.txt -r /tmp/vevo2-requirements.txt
python -c "import torch, torchaudio, whisper; assert torch.version.hip"
SH

ARG AMPHION_REVISION=26f6883110181f1dbfe95c70a7c7dbaf4de5f42a
RUN git init -q && \
    git fetch --depth 1 --filter=blob:none https://github.com/open-mmlab/Amphion.git "$AMPHION_REVISION" && \
    git checkout FETCH_HEAD -- LICENSE models/svc/vevo2 models/svc/flow_matching_transformer \
        models/vc/flow_matching_transformer models/codec/coco models/codec/amphion_codec \
        models/codec/melvqgan/melspec.py utils/util.py utils/hparam.py && rm -rf .git

# Exclude optional notebook, pitch extraction and transcription dependencies.
COPY vevo2/fm-only.patch /tmp/fm-only.patch
COPY vevo2/whisper_encoder.py ./
RUN git apply /tmp/fm-only.patch && python -c "from models.svc.vevo2.vevo2_utils import Vevo2InferencePipeline"

COPY service.py vevo2/runtime.py ./
EXPOSE 7870
CMD ["python", "-m", "uvicorn", "service:app", "--host", "127.0.0.1", "--port", "7870"]
