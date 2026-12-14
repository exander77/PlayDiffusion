# CineDub speech worker

This image uses the VTS sampler from [CineDub](https://github.com/dalision/cinedub_infer/tree/c2914cd71fe79dcf1fe674e4a2473c02e932bc2a) and the video encoder from [MMAudio](https://github.com/hkchengrex/MMAudio/tree/974010a026c731054592d8f777218bd9d85a6c24/mmaudio/ext/synchformer). The image includes the original licenses. It omits training imports and the JSONL batch CLI, selects local model snapshots and loads reference prompts directly. Both voice references must decode successfully before generation. The original CineDub release targets CUDA. The ROCm image keeps PyTorch's built-in attention fallback.

The [CineDub weights](https://huggingface.co/Dalision/cinedub) have separate noncommercial terms. Review the model card and request access to CineDub and [T5Gemma](https://huggingface.co/google/t5gemma-ml-ml-ul2) before downloading. The other components are [FLAN-T5](https://huggingface.co/google/flan-t5-base), [Apple DFN5B CLIP](https://huggingface.co/apple/DFN5B-CLIP-ViT-H-14-384) and [Synchformer from MMAudio](https://huggingface.co/hkchengrex/MMAudio). Use a read token with access to both gated models.

With HF_TOKEN in the shell environment, these commands build the worker, prepare about 16.6 GB of files in the shared Hugging Face cache, and check the cache offline.

```bash
docker compose build cinedub
docker compose run --rm -e HF_TOKEN cinedub python download.py
docker compose run --rm cinedub python download.py --check
```

The downloader checks access before fetching missing files. Inference reads pinned snapshots without a token and checks the official CineDub checkpoint digest before loading it. Voice cloning uses at most three seconds in total, shared roughly equally between two speakers. For longer dialogue, use multiple clips of 1–10 seconds each. The model generates the entire spoken performance and can change timing within the clip.

To run offline tests from the PlayDiffusion checkout, use the built worker image.

```bash
docker run --rm --network none -v "$PWD/video_services/cinedub/tests:/tests:ro" playdiffusion-cinedub:local python -m unittest discover -s /tests
```
