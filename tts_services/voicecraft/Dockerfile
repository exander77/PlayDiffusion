FROM rocm/pytorch:rocm7.2.1_ubuntu24.04_py3.12_pytorch_release_2.9.1

WORKDIR /opt/voicecraft
ENV HF_HOME=/app/.cache/huggingface

RUN apt-get update && apt-get install -y --no-install-recommends \
    git libsndfile1 espeak-ng libespeak-ng1 && rm -rf /var/lib/apt/lists/*

COPY voicecraft/requirements.txt /tmp/voicecraft-requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip <<'SH'
set -eu
python -m pip list --format=freeze | grep -Ei '^(torch|torchaudio|torchvision|triton)==' > /tmp/amd-wheels.txt
python -m pip install -c /tmp/amd-wheels.txt -r /tmp/voicecraft-requirements.txt
SH

ARG VOICECRAFT_REVISION=f0a7a971363905883a21c466a3aa4ea2d4c0b690
ARG AUDIOCRAFT_REVISION=c5157b5bf14bf83449c17ea1eeb66c19fb4bc7f0
RUN <<'SH'
set -eu
git init -q
git fetch --depth 1 https://github.com/jasonppy/VoiceCraft.git "$VOICECRAFT_REVISION"
git checkout FETCH_HEAD -- LICENSE-CODE LICENSE-MODEL models data/tokenizer.py
rm -rf .git
# Exclude training metrics. Word times come from the app's ASR.
sed -i '/^from torchmetrics.classification import MulticlassAccuracy/d; /^        self.accuracy_metrics = nn.ModuleList(/,/^        )$/d' models/voicecraft.py

# The upstream training solver depends on a different Torch build. Fetch
# only its EnCodec components and omit distributed training broadcasts.
git init -q
git fetch --depth 1 https://github.com/facebookresearch/audiocraft.git "$AUDIOCRAFT_REVISION"
git checkout FETCH_HEAD -- LICENSE LICENSE_weights audiocraft/quantization \
    audiocraft/modules/conv.py audiocraft/modules/lstm.py audiocraft/modules/seanet.py
rm -rf .git
sed -i '/^import flashy$/d; /flashy.distrib.broadcast_tensors/d' audiocraft/quantization/core_vq.py
python -c "import torch, torchaudio; assert torch.version.hip; from models.voicecraft import VoiceCraft; from audiocraft.modules.seanet import SEANetEncoder, SEANetDecoder; from audiocraft.quantization import ResidualVectorQuantizer; from data.tokenizer import TextTokenizer; assert TextTokenizer()('Hello world.')[0]"
SH

COPY voicecraft/runtime.py voicecraft/service.py ./
EXPOSE 7879
CMD ["python", "-m", "uvicorn", "service:app", "--host", "127.0.0.1", "--port", "7879"]
