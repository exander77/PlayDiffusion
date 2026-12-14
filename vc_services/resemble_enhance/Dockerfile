FROM rocm/pytorch:rocm7.2.1_ubuntu24.04_py3.12_pytorch_release_2.9.1

WORKDIR /opt/resemble-enhance
ENV HF_HOME=/app/.cache/huggingface

RUN apt-get update && apt-get install -y --no-install-recommends \
    git libsndfile1 && rm -rf /var/lib/apt/lists/*

# Use the ROCm image's torch, torchaudio, scipy, matplotlib and pandas.
# The flow solver calls float() on SciPy's 1D fsolve result, which needs NumPy < 2.4.
RUN --mount=type=cache,target=/root/.cache/pip <<'SH'
set -eu
python -m pip list --format=freeze | grep -Ei '^(torch|torchaudio|torchvision|triton)==' > /tmp/amd-wheels.txt
python -m pip install -c /tmp/amd-wheels.txt \
    fastapi==0.115.12 huggingface-hub==0.34.4 numpy==1.26.4 omegaconf==2.3.0 \
    python-multipart==0.0.20 rich==14.0.0 soundfile==0.13.1 tabulate==0.9.0 uvicorn==0.34.3
SH

ARG RESEMBLE_REVISION=8e978149bfe8abab3eb77d965d579a111afdb0ff
RUN <<'SH'
set -eu
git init -q
git fetch --depth 1 https://github.com/resemble-ai/resemble-enhance.git "$RESEMBLE_REVISION"
git checkout FETCH_HEAD -- LICENSE resemble_enhance
rm -rf .git
# Bypass training imports so inference doesn't load DeepSpeed.
sed -i 's/^from \.train import Denoiser, HParams/from .denoiser import Denoiser, HParams/' resemble_enhance/denoiser/inference.py
sed -i '/^from \.\.utils\./d; /^    @global_leader_only/d; /^    def _visualize(/a\        from ..utils.train_loop import TrainLoop' resemble_enhance/enhancer/enhancer.py
python -c 'import torch, torchaudio; assert torch.version.hip; from resemble_enhance.enhancer.enhancer import Enhancer'
SH

COPY resemble_enhance/service.py ./
EXPOSE 7881
CMD ["python", "-m", "uvicorn", "service:app", "--host", "127.0.0.1", "--port", "7881"]
