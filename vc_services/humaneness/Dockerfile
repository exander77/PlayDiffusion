FROM rocm/pytorch:rocm7.2.1_ubuntu24.04_py3.12_pytorch_release_2.9.1

WORKDIR /opt/chatterbox-vc
ENV HF_HOME=/app/.cache/huggingface \
    PYTHONPATH=/opt/chatterbox-vc/src:/opt/perth/src

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg git libsndfile1 && rm -rf /var/lib/apt/lists/*

COPY chatterbox_service/requirements.txt /tmp/chatterbox-vc-requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip <<'SH'
set -eu
python -m pip list --format=freeze | grep -Ei '^(torch|torchaudio|torchvision|triton)==' > /tmp/amd-wheels.txt
python -m pip install -c /tmp/amd-wheels.txt -r /tmp/chatterbox-vc-requirements.txt
# s3tokenizer also declares developer tooling. All inference dependencies are above.
python -m pip install --no-deps s3tokenizer==0.3.0
SH

ARG CHATTERBOX_REVISION=ab55923c27757c90cfcc407baa57dc25a7d25217
ARG PERTH_REVISION=ff1c8ac55a976971245cdd53c18d6131ca00d993
# Chatterbox's top-level package eagerly imports multilingual text synthesis.
# Install the official voice converter and its S3Gen modules as a namespace package.
RUN git init -q && \
    git fetch --depth 1 https://github.com/resemble-ai/chatterbox.git "$CHATTERBOX_REVISION" && \
    git checkout FETCH_HEAD -- LICENSE src/chatterbox/vc.py src/chatterbox/models && rm -rf .git && \
    git init -q /opt/perth && \
    git -C /opt/perth fetch --depth 1 https://github.com/resemble-ai/Perth.git "$PERTH_REVISION" && \
    git -C /opt/perth checkout FETCH_HEAD -- LICENSE src/perth && rm -rf /opt/perth/.git && \
    python -c "import torch, torchaudio, perth; from chatterbox.vc import ChatterboxVC; assert torch.version.hip; perth.PerthImplicitWatermarker()"

WORKDIR /opt/humaneness
# Keep audited Python modules in the image. Never import code from a writable
# model cache. The three checksums pin LAION revision 735e5e5.
ARG LAION_RELEASE=https://huggingface.co/laion/Humaneness-Voice-Converter/raw/735e5e5f9fad9ed444ff953ad73f9719f8079588
ADD --checksum=sha256:e0992749fe1025faa3d3656ff17aad0c50c3a78d8356301af524331a3d250b6d $LAION_RELEASE/infer.py ./infer.py
ADD --checksum=sha256:7fa88f3c73fbedfd2b805a3b0007edd100da98064ac4dcf0c76659b0840bb7c0 $LAION_RELEASE/conditioning/ears-medium/model.py ./ears_model.py
ADD --checksum=sha256:77313f700e3e0e1c279dd6b2aceb467b3151a7e48fae8e292c65a0a553cf0a52 $LAION_RELEASE/NOTICE.md ./LAION-NOTICE.md

RUN <<'SH'
set -eu
# Strip the CLI and replace its dynamic import with the packaged module.
sed -i -e '/^import importlib.util/d' -e '/^def main()/,$d' \
    -e '/^    location = directory/,/^    spec.loader.exec_module(module)/c\    import ears_model as module' \
    -e "s/torch.autocast('cuda', dtype=torch.bfloat16)/torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda')/" infer.py
# The Chatterbox image uses Transformers 4.46. Whisper requires an explicit
# head mask, a full query dimension on the bias, and returns a tuple.
sed -i 's/h=layer(h,attention)/h=layer(h,attention.expand(-1,-1,n,-1),layer_head_mask=None)[0]/' ears_model.py
! grep -q 'spec_from_file_location\|exec_module' infer.py
python -c 'import infer, ears_model'
SH

COPY vc_services/humaneness/NOTICE.md vc_services/humaneness/runtime.py vc_services/service.py ./
EXPOSE 7871
CMD ["python", "-m", "uvicorn", "service:app", "--host", "127.0.0.1", "--port", "7871"]
