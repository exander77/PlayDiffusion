FROM rocm/pytorch:rocm7.2.1_ubuntu24.04_py3.12_pytorch_release_2.9.1

WORKDIR /opt/cinedub
ENV HF_HOME=/app/.cache/huggingface \
    PYTHONPATH=/opt/cinedub:/opt/mmaudio \
    ENABLE_TORCH_COMPILE=0 ENABLE_GRADIENT_CHECKPOINT=0 \
    TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
    IMAGEIO_FFMPEG_EXE=/usr/bin/ffmpeg

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg git libsndfile1 && rm -rf /var/lib/apt/lists/*

COPY cinedub/requirements.txt /tmp/cinedub-requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip <<'SH'
set -eu
python -m pip list --format=freeze | grep -Ei '^(torch|torchaudio|torchvision|triton)==' > /tmp/amd-wheels.txt
python -m pip install -c /tmp/amd-wheels.txt -r /tmp/cinedub-requirements.txt
SH

ARG CINEDUB_REVISION=c2914cd71fe79dcf1fe674e4a2473c02e932bc2a
ARG MMAUDIO_REVISION=974010a026c731054592d8f777218bd9d85a6c24
RUN <<'SH'
set -eu
git init -q
git fetch --depth 1 https://github.com/dalision/cinedub_infer.git "$CINEDUB_REVISION"
git checkout FETCH_HEAD -- LICENSE inference.py stable_audio_tools
rm -rf .git
git init -q /opt/mmaudio
git -C /opt/mmaudio remote add origin https://github.com/hkchengrex/MMAudio.git
git -C /opt/mmaudio fetch --depth 1 --filter=blob:none origin "$MMAUDIO_REVISION"
git -C /opt/mmaudio checkout FETCH_HEAD -- LICENSE mmaudio/ext/synchformer
rm -rf /opt/mmaudio/.git
SH

COPY cinedub/inference.patch /tmp/cinedub-inference.patch
RUN <<'SH'
set -eu

# Keep the release's reference helpers and sampler. The CLI imports training,
# dataset and logging packages unrelated to speech generation.
sed -i -e '/^from pytorch_lightning/d' -e '/^from accelerate/d' \
       -e '/^from stable_audio_tools\.training/d' -e '/^from stable_audio_tools\.data/d' \
       -e '/^print(" ".join(sys.argv))/d' -e '/^def inject_audio_prompt/,/^def generate_diffusion_cond/{ /^def generate_diffusion_cond/!d; }' \
       -e '/^def snap_mask_ranges_to_sync_blocks/,$d' inference.py
git apply --unidiff-zero /tmp/cinedub-inference.patch
# k-diffusion imports a legacy CLIP that expects setuptools' removed
# pkg_resources shim. Use the existing packaging distribution instead.
sed -i 's/^from pkg_resources import packaging$/import packaging/' "$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/clip/clip.py"
python -c 'import torch, inference; assert torch.version.hip; from stable_audio_tools.models import autoencoders, conditioners; assert conditioners.Synchformer is not None; from transformers.models.t5gemma.modeling_t5gemma import T5GemmaModel'
SH

COPY cinedub/download.py cinedub/runtime.py cinedub/service.py ./
EXPOSE 7875
CMD ["python", "-m", "uvicorn", "service:app", "--host", "127.0.0.1", "--port", "7875"]
