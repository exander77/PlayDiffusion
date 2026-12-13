FROM rocm/pytorch:rocm7.2.1_ubuntu24.04_py3.12_pytorch_release_2.9.1

WORKDIR /opt/cosyvoice
ENV HF_HOME=/app/.cache/huggingface \
    PYTHONPATH=/opt/cosyvoice:/opt/matcha

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg git libsndfile1 && rm -rf /var/lib/apt/lists/*

COPY cosyvoice/requirements.txt /tmp/cosyvoice-requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip <<'SH'
set -eu
python -m pip list --format=freeze | grep -Ei '^(torch|torchaudio|torchvision|triton)==' > /tmp/amd-wheels.txt
python -m pip install -c /tmp/amd-wheels.txt -r /tmp/cosyvoice-requirements.txt
# Only Whisper's feature extractor is used. Keep the image's ROCm Triton.
python -m pip install --no-deps openai-whisper==20250625
SH

ARG COSYVOICE_REVISION=06becc8476ae40d1cb9afe8143e7311e650a301c
ARG MATCHA_REVISION=dd9105b34bf2be2230f4aa1e4769fb586a3c824e
RUN <<'SH'
set -eu
git init -q
git fetch --depth 1 https://github.com/QwenAudio/CosyVoice.git "$COSYVOICE_REVISION"
git checkout FETCH_HEAD -- LICENSE cosyvoice
rm -rf .git
# CosyVoice supplies its own DiT decoder. Keep Matcha's BASECFM and mel
# extractor without importing its training utilities or unused decoder.
git init -q /opt/matcha
git -C /opt/matcha fetch --depth 1 https://github.com/shivammehta25/Matcha-TTS.git "$MATCHA_REVISION"
git -C /opt/matcha checkout FETCH_HEAD -- LICENSE matcha/utils/audio.py matcha/models/components/flow_matching.py
rm -rf /opt/matcha/.git
sed -i '/^from matcha\./d; /^log = get_pylogger/d; /^class CFM(/,$d' /opt/matcha/matcha/models/components/flow_matching.py
SH

COPY cosyvoice/frontend.patch /tmp/frontend.patch
RUN git apply /tmp/frontend.patch && python -c "import torch, torchaudio; assert torch.version.hip; from cosyvoice.cli.frontend import CosyVoiceFrontEnd; from cosyvoice.cli.model import CosyVoice3Model; import cosyvoice.flow.flow_matching, cosyvoice.flow.DiT.dit, cosyvoice.transformer.upsample_encoder, matcha.utils.audio"

COPY service.py ./
COPY cosyvoice/runtime.py ./
EXPOSE 7872
CMD ["sh", "-c", "exec python -m uvicorn service:app --host 127.0.0.1 --port \"${COSYVOICE_TTS_PORT:-7872}\""]
