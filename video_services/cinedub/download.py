"""Populate the pinned CineDub cache explicitly, after verifying gated access."""

import argparse
import hashlib
import os
from pathlib import Path

from huggingface_hub import get_hf_file_metadata, hf_hub_download, hf_hub_url
from huggingface_hub.errors import LocalEntryNotFoundError

CINEDUB = "Dalision/cinedub"
GEMMA = "google/t5gemma-ml-ml-ul2"
FLAN = "google/flan-t5-base"
CLIP = "apple/DFN5B-CLIP-ViT-H-14-384"
SYNC = "hkchengrex/MMAudio"
GATED = {CINEDUB, GEMMA}
CHECKPOINT = "checkpoint/step=300000.ckpt"
CHECKPOINT_SHA256 = "183a12209cfb748d89045e7bf74b1d11f791d4fc4a43fc097c7bd8ad329c689d"
TEXT_FILES = ("model.safetensors", "config.json", "special_tokens_map.json",
              "tokenizer_config.json", "tokenizer.json")
FILES = {
    CINEDUB: ("9646732dd925403021603fa8798a2478cf56c47e", (CHECKPOINT,)),
    GEMMA: ("60ae22be3af7bbcdad039d5d1bcc962e6263208b", (*TEXT_FILES, "tokenizer.model")),
    FLAN: ("7bcac572ce56db69c1ea7c8af255c5d7c9672fc2", (*TEXT_FILES, "spiece.model")),
    CLIP: ("01b771ed0d1395ca5ffdd279897d665ebe00dfd2",
           ("open_clip_pytorch_model.bin", "open_clip_config.json")),
    SYNC: ("eb13a1a98fdbec91753775c57b074ccdfc60587c", ("ext_weights/synchformer_state_dict.pth",)),
}


class SetupError(RuntimeError):
    """Expected setup problem, suitable for showing to the user."""


def missing():
    """Find missing files without making any network requests."""
    result = {}
    for repo, (revision, names) in FILES.items():
        for name in names:
            try:
                hf_hub_download(repo, name, revision=revision, local_files_only=True, token=False)
            except LocalEntryNotFoundError:
                result.setdefault(repo, []).append(name)
    return result


def ensure_access(repos, token):
    denied = []
    for repo in repos:
        if repo not in GATED:
            continue
        if token:
            revision, names = FILES[repo]
            try:
                get_hf_file_metadata(hf_hub_url(repo, names[0], revision=revision), token=token)
                continue
            except OSError:
                pass
        denied.append("https://huggingface.co/" + repo)
    if denied:
        raise SetupError("Check access to " + " and ".join(denied)
                         + " and supply HF_TOKEN with read access to these models. No downloads started.")


def populate():
    absent = missing()
    token = os.environ.get("HF_TOKEN", "").strip()
    ensure_access(absent, token)
    for repo, names in absent.items():
        for name in names:
            print(f"Downloading {repo}/{name}", flush=True)
            hf_hub_download(repo, name, revision=FILES[repo][0], token=token if repo in GATED else False)


def verify_checkpoint(path):
    # The official Lightning release may require an unrestricted pickle reader.
    # Only permit the exact upstream file, even if a different snapshot is cached.
    with open(path, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != CHECKPOINT_SHA256:
        raise SetupError("CineDub checkpoint SHA-256 mismatch. Restore the official pinned weights.")


def local_models():
    absent = missing()
    if absent:
        raise SetupError("CineDub cache is missing " + ", ".join(absent) +
                         ". Run docker compose run --rm -e HF_TOKEN cinedub python download.py.")
    paths = {repo: Path(hf_hub_download(repo, names[0], revision=revision, local_files_only=True, token=False))
             for repo, (revision, names) in FILES.items()}
    verify_checkpoint(paths[CINEDUB])
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check the local cache only")
    args = parser.parse_args()
    try:
        if not args.check:
            populate()
        local_models()
    except SetupError as exc:
        raise SystemExit(str(exc)) from None
    except Exception as exc:
        raise SystemExit(f"CineDub cache setup failed ({type(exc).__name__}). Check HF_TOKEN, network and disk space.") from None
    print("CineDub files are present and the checkpoint hash is verified.")


if __name__ == "__main__":
    main()
