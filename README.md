# PlayDiffusion

https://github.com/user-attachments/assets/5b15f9d5-cb53-450f-84f6-5f7dda3e44e5

[Blog Post](https://blog.play.ai/blog/play-diffusion)

## Installation

Local Whisper and Qwen can supply the transcript and word timings for editing. The OpenAI Whisper API option takes an API key in the demo.

1. Set up virtualenv: `python3.11 -m venv .venv` or `uv venv`
2. Activate virutalenv: `source .venv/bin/activate`
3. Install package and dependencies: `pip install '.[demo]'` or `uv sync --extra demo`
4. Run demo: `python demo/gradio-demo.py` or `uv run demo/gradio-demo.py`

## Editing a word in a long recording

The demo remembers your active tab, inpainting model, ASR backend and model, checkboxes, and advanced settings when you return to the same address in the same browser. Inpaint and Text to Speech keep separate sampling settings.

Successful transcriptions and their word timestamps are cached in `./cache/asr` beside the Compose file. Upload the same file and select the same backend and model to reuse its transcript, even if the filename changed. You can also run ASR again to refresh it. For installations without Compose, set `PLAYDIFFUSION_ASR_CACHE_DIR` to choose the cache directory.

To try a different recognizer for English dialogue, select **Qwen3-ASR-1.7B** under **ASR Backend** and click **Run ASR**. The first run downloads about 6.5 GB of weights for the recognizer and Qwen3-ForcedAligner-0.6B into the mounted Hugging Face cache. Both models run locally. The aligner adds word timestamps for editing, and long gaps detected between speech regions retain their positions on the original timeline. Qwen has a separate transcript cache and the app loads its models only for transcription.

If local Whisper gets stuck repeating a word, phrase, or whole sentence, the app retries with independent decoding windows and temperature fallback. On the retry, a local voice detector identifies long gaps in dialogue so Whisper can skip them and resume at the next line. Word timestamps still refer to the original recording. If the detector finds no usable speech intervals, the retry uses the full audio. If the retry also produces a loop, the app shows the first result with a warning and skips caching it. Existing local cache entries with such a loop are also skipped. Click **Run ASR** to transcribe the recording again, or select a model with a healthy cached transcript and click **Use cached transcript**.

With the default **PlayDiffusion** inpainter, run transcription to get word timestamps, change the text, and leave **Edit only near changed words** checked. With **Preserve neighboring words** enabled (the default), a timed single-word substitution regenerates the changed word and uses the surrounding recorded words as model context. Uncheck it to let the model regenerate adjacent words too. Insertions, deletions and multiword changes use the wider context for generation. The splice uses up to 60 ms of crossfade on each side. When the original and synthesized waveforms of an audible neighbor align poorly at a word-only edit, the mixer shortens that side's fade to at most 20 ms to avoid a dip or two overlapping voices. Transcription still covers the full input.

Local edits with either model copy the decoded samples outside each highlighted splice exactly. The full output, previews and region downloads use WAV with the source sample rate, channel count and PCM or floating-point bit depth. For example, 24-bit stereo WAV and FLAC inputs produce 24-bit stereo WAVs. Lossy inputs such as MP3 export to 32-bit float WAV to avoid another lossy encode.

**Keep video sync** is on by default for local PlayDiffusion edits. It gives each replacement the duration of its original region, including any neighbors you regenerate. Later audio stays at the same sample positions even with multiple edits. The model controls the timing of individual syllables within each region. If a replacement sounds rushed, shorten the wording or include a longer phrase. Turn the switch off to allow duration changes and use the syllable ratio setting. The browser remembers your choice. F5 always fits the original duration.

To give a correctly spelled word another take, select its timestamp under **First word to regenerate**. Leave **Last word to regenerate** empty for a single word, or choose the end of a phrase. You can also change other words in **Desired output text**. For example, select “hippogriffs,” change “forest” to “castle,” then click **Run Inpainter** once to apply both edits. The selectors refer to the original recording even if an earlier replacement changes the number of words. Leave them empty to render only the text changes. Both PlayDiffusion and F5-TTS support this workflow.

Uncheck **Preserve neighboring words** if you also want to regenerate the transition into the next word. In Python, pass the desired transcript as `output_text` and set `regenerate_word_range=(i, i + 1)` on `InpaintInput` to regenerate the word at zero-based index `i` in the original transcript.

Local edits use unchanged words in the excerpt to match speech level and tone. For a substitution with identifiable boundaries, the mixer also compares the active speech in the original and generated words. It can raise or lower the replacement by up to 3 dB beyond the initial level match to account for differences in syllable emphasis. This adjustment fades in and out inside the word. Very short or noise-dominated words rely on the initial match. Suitable nearby pauses provide a reference for steady background noise.

After rendering, both players seek to five seconds before the first splice, or to the beginning for an earlier edit. The waveforms highlight each splice, including its crossfades, on their own timelines. Select a region under **Listen to an edited region** to compare the original and edited excerpts.

After a render, **Download edited regions (WAV)** lists one file per changed region. Click the download arrow beside a filename to save that part of the finished recording with up to three seconds of audio on either side. The filename includes the region number and its start and end times in the edited recording.

To investigate an audible edit, enable **Save edit diagnostics** before running the local inpainter. Compose writes to `./diagnostics/` beside the Compose file, with one folder per rendered excerpt in each run. Compare `original.wav`, `raw-render.wav` and `final.wav`. In `levels.json`, the `splices` list gives each splice's positions within those files and the model's regeneration boundaries. The report also includes the excerpt transcript, word timestamps, recording positions and level measurements. Diagnostic capture is off by default.

When the demo cannot locate a local edit, it asks you to rerun transcription. Uncheck **Edit only near changed words** to resynthesize the entire recording with PlayDiffusion at the vocoder's native rate in 16-bit mono. The timestamped selectors also work in this mode.

In Python, set `keep_video_sync=True` on `InpaintInput` to lock local edits to the recording's timeline. The Python API defaults to variable timing and can fall back to full resynthesis for ordinary text changes with missing timestamps. Set `allow_full_fallback=False` to keep variable timing while requiring local editing. Use `local_edit=False` to request full resynthesis explicitly. Local edits return 24-bit and 32-bit integer samples in an `int32` array with 24-bit samples left-aligned. When writing with SoundFile, specify the source WAV subtype to retain that precision.

### Using F5-TTS for a pronunciation repair

Select **F5-TTS** under **Inpainting model** in the Inpaint tab. You can reuse the same ASR transcript and word times with either inpainter.

- If the text needs correcting, change the word or phrase in **Desired output text** and click **Run Inpainter**.
- To give another word a new take in the same run, use the timestamped word selectors.
- If the end of the old pronunciation bleeds through, uncheck **Preserve neighboring words** to regenerate the transition into the next word. You can compare the splices under **Listen to an edited region**.

F5 fits a replacement into the original time span and uses surrounding speech as a voice reference. The editor runs locally, uses the same level matching and stereo splice as PlayDiffusion, and preserves the recording duration. Use PlayDiffusion for standalone insertions, deletions or full-recording generation.

The first F5 edit downloads about 1.4 GB into the mounted Hugging Face cache. The supplied F5TTS_v1_Base checkpoint targets English and Mandarin Chinese and is licensed under CC BY-NC 4.0. [F5-TTS model card](https://huggingface.co/SWivid/F5-TTS) · [Checkpoint language details](https://github.com/SWivid/F5-TTS/blob/main/src/f5_tts/infer/SHARED.md)

## Docker / Podman

For an AMD Strix Halo GPU, run the following command from the workspace
directory containing `compose.yml`. Compose builds `Dockerfile.rocm` from
the local PlayDiffusion checkout and passes through `/dev/kfd` and `/dev/dri`.

Compose serves Gradio on port 7860 with the public share tunnel disabled.
To bind to one LAN interface, set `GRADIO_SERVER_NAME` in a `.env` file
beside `compose.yml` to an IP assigned to the host, for example
`GRADIO_SERVER_NAME=10.9.8.247`.

```bash
docker compose up -d --build
docker compose logs -f playdiffusion
```

The first ROCm build installs the Python dependencies. Subsequent builds reuse that layer while the base image and `pyproject.toml` stay the same. Editing `src/` rebuilds the local PlayDiffusion package offline. Editing only `demo/` copies the updated UI into the image.

The following standalone commands use the NVIDIA image.

```
podman build -t playdiffusion-py:latest .
```

```
podman run -it --rm \
  --device nvidia.com/gpu=all \
  --network=host \
  -v $HOME/.cache/huggingface:/app/.cache/huggingface \
  -v $HOME/.cache/whisper:$HOME/.cache/whisper \
  -p 7860:7860 \
  playdiffusion-py:latest
```

or

```
docker build -t playdiffusion-py:latest .
```

```
docker run -it --rm \
  --gpus all \
  --network=host \
  -v $HOME/.cache/huggingface:/app/.cache/huggingface \
  -v $HOME/.cache/whisper:$HOME/.cache/whisper
  -p 7860:7860 \
  playdiffusion-py:latest
```

## Hugging Face Gradio and Checkpoints

[Gradio](https://huggingface.co/spaces/PlayHT/PlayDiffusion)

[Model Checkpoints](https://huggingface.co/PlayHT/PlayDiffusion)

## Introduction


Autoregressive transformer models have proven highly effective for synthesizing speech from text. However, they face a significant limitation: **modifying portions of the generated audio —known as inpainting— or removing them without leaving discontinuity artifacts is beyond their standard capabilities**. Thus different approaches are needed for more general speech editing tools. Consider the sentence:

> *“The answer is out there, Neo. It's looking for you.”*

Now suppose you want to change 🔴 "Neo" to 🟢 "Morpheus" *after* generation. With traditional AR models, your options are limited.
- **Regenerate the entire sentence**, which is computationally expensive and often leads to variations in prosody or speech rhythm.
- **Replace just the word “Neo”**, which results in noticeable artifacts or mismatches at word boundaries.
- **Regenerate from a midway point**, e.g., from “Morpheus. It's looking for you.”, but this has the potential of changing the prosody of the unedited part ("It's looking for you."), creating unwanted variations in the speech rhythm.

All of these approaches compromise both the coherence and naturalness of the audio. Instead, for these type of speech editing tools, non-autoregressive approaches are favorable [[1](https://arxiv.org/pdf/2401.04577), [2](https://arxiv.org/pdf/2305.09636)].


## PlayDiffusion Model

At [Play.AI](http://play.ai/), we’ve addressed this problem with a **novel diffusion-based approach for audio speech editing**. Here’s how it works:

1. First, we encode an audio sequence into a discrete space, converting the waveform into a more compact representation. Each unit in this representation is called a **token**. This process works with both real speech and audio generated by Text-to-Speech models.
2. When a segment needs to be modified, we **mask** that portion of the audio.
3. A **diffusion model**, conditioned on the updated text is used to **denoise** the masked region.
    1. The surrounding context is preserved seamlessly, ensuring smooth transitions and consistent speaker characteristics.
4. The resulting output token sequence is then transformed back to a speech waveform using our BigVGAN decoder model.

By using a **non-autoregressive diffusion model**, we can better maintain context at the edit boundaries—resulting in high-quality, coherent audio edits. This marks a significant step forward in audio editing capabilities and paves the way for dynamic, fine-grained speech modification.

The full process is outlined in Figure 1.

![Image](https://framerusercontent.com/images/GgCrdo9t74j0vxz1x4CxKoaagA.jpg?scale-down-to=4096)

> **Figure 1.** PlayDiffusion Model. 1) The input audio containing the speech “The answer is out there Neo. It's looking for you.” is encoded to discrete audio tokens. 2) The tokens that corresponds to the speech targeted for editing is masked. Here we mask the tokens for “Neo”. 3) Given the updated text and the full input token sequence (i.e., masked and unmasked) the PlayDiffusion model generates the edited output sequence. 4) The sequence is transformed to a waveform by our BigVGAN, conditioned on the speaker embedding extracted from the original clip.

## Training

We started with a pre-trained decoder-only text-transformer architecture and introduced crucial modifications tailored specifically for audio generation:

1. **Non-Causal Masking:**
Unlike standard decoder-only LLMs, like GPT, which employ causal attention (allowing tokens only to attend to previous ones), our modified Llama implementation uses non-causal attention heads. This allows the model to simultaneously leverage past, present, and future tokens.
2. **Custom Tokenizer and Embedding Reduction:**
To optimize efficiency, particularly for English speech synthesis, we used a custom Byte Pair Encoding (BPE) tokenizer consisting of only 10,000 text tokens. This drastically decreases the size of the embedding table, significantly boosting computational speed without compromising audio quality.
3. **Speaker Conditioning:**
Our model incorporates speaker conditioning derived from a pre-trained embedding model $e(w):\R^t \to \R^k$, which maps waveforms of varying length $t$ to fixed-size vectors of dimension $k$. This captures essential speaker characteristics, ensuring consistent voice identity across synthesized or edited audio segments.

During **training**, like MaskGCT [[3]](https://arxiv.org/pdf/2409.00750), we randomly mask a percentage of audio tokens. The model learns to accurately predict these masked tokens based on context provided by the speaker embeddings, textual input, and remaining unmasked audio tokens. This method effectively trains the model to handle partial or complete audio masking scenarios. Given text samples at different time-steps as $x_t$ and text condition $\mathbf{C}$, we model the loss as:

$$
\mathcal{L}_{\text{mask}} = - \sum _{\mathcal{X} \in \mathcal{D}, t \in \[0,T]} \sum _{i=1}^{N} m _{t,i} \cdot \log p{\theta}(x_i | \mathbf{X}_t, \mathbf{C}).
$$

where the mask $m_{t,i}$ is defined as:

$$
m_{t,i} = \begin{cases}
1, & \text{if token } i \text{ is masked} \\
0, & \text{otherwise}
\end{cases}
$$

During **inference**, decoding occurs iteratively, starting with a **fully masked token** sequence. The decoding process is conducted over multiple steps, designated as T:

- **Step-wise Decoding Process:**
    1. **Preliminary Prediction:** At each iteration, the model generates an initial prediction, X̂₀,  conditioned on the current masked audio and textual input.
    2. **Confidence Scoring:** Tokens receive a confidence score based on the model’s prediction. Newly predicted (previously masked) tokens are assigned a confidence equivalent to their predicted probabilities, while tokens previously determined remain unaltered with a confidence score of 1.
    3. **Adaptive Remasking:** Utilizing a progressively decreasing schedule, $\gamma$, we select a specific number of lowest-confidence tokens for remasking in subsequent iterations. The number of tokens to remask reduces progressively with each iteration, focusing the model’s refinement efforts on areas of highest uncertainty. See MaskGCT [[3]](https://arxiv.org/pdf/2409.00750) for further details.

This iterative decoding process continues until all steps are complete, gradually refining token predictions and resulting in coherent, high-quality audio outputs.

## **Reference:**

[1] Alon Ziv, Itai Gat, Gael Le Lan, Tal Remez, Felix Kreuk, Alexandre Défossez, Jade Copet, Gabriel Synnaeve, and Yossi Adi. 2024. Masked audio generation using a single non-autoregressive transformer. arXiv preprint [arXiv:2401.04577](https://arxiv.org/pdf/2401.04577).

[2] Zalán Borsos, Matt Sharifi, Damien Vincent, Eugene Kharitonov, Neil Zeghidour, and Marco Tagliasacchi. 2023. SoundStorm: Efficient parallel audio generation. arXiv preprint [arXiv:2305.09636](https://arxiv.org/pdf/2305.09636).

[3] Yuancheng Wang, Haoyue Zhan, Liwei Liu, Ruihong Zeng, Haotian Guo, Jiachen Zheng, Qiang Zhang, Xueyao Zhang, Shunsi Zhang, and Zhizheng Wu. 2025. Maskgct: Zero-shot text-to-speech with masked generative codec transformer. In ICLR. [Arxiv link](https://arxiv.org/pdf/2409.00750).
