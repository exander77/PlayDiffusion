# PlayDiffusion

https://github.com/user-attachments/assets/5b15f9d5-cb53-450f-84f6-5f7dda3e44e5

[Blog Post](https://blog.play.ai/blog/play-diffusion)

## Installation

Local Whisper and Qwen can supply the transcript and word timings for editing. The OpenAI Whisper API option takes an API key in the demo.

1. Set up virtualenv: `python3.11 -m venv .venv` or `uv venv`
2. Activate virutalenv: `source .venv/bin/activate`
3. Install package and dependencies: `pip install '.[demo]'` or `uv sync --extra demo`
4. Run demo: `python demo/gradio-demo.py` or `uv run demo/gradio-demo.py`

Standalone launches keep Gradio sharing off by default. Set `GRADIO_SHARE=true` to request a public share link. PlayDiffusion downloads and loads each model component when a task first uses it. F5 can run without loading PlayDiffusion weights.

After a server restart, copy any unsaved text from the old tab before reloading. The editor displays a reload notice when the server session changes. For tabs opened before the restart check was introduced, use a hard refresh once. An old page can otherwise send events to the wrong Gradio controls.

## Editing a word in a long recording

In **Inpaint**, upload audio, record with the microphone, or drop an MP4, MOV, MKV or WebM into the video input. The original video appears in a player and its first soundtrack loads into the waveform. The extracted WAV keeps the sample rate, channel count and any silence before a late start. Run ASR or use a cached transcript, edit the words and click **Run Inpainter**.

The full edited WAV remains available under **Output audio**. You can export the same edit in several formats without running the model again.

- For video, choose **MP4 soundtrack** and click **Export edited MP4**. The app copies the first video stream without re-encoding it and adds one edited soundtrack. It omits extra tracks, subtitles and chapters. The picture must be compatible with MP4. Leave **Keep video sync** on for local edits or use F5-TTS. Export pads or trims the end of the audio to match the picture and cannot correct timing changes within the recording.
- **AAC** is the default for MP4. **ALAC** uses lossless compression at up to 24-bit precision. **Original codec** re-encodes the edited audio using the source codec when supported. A lossy codec can lose quality on each encode.
- The full edited video preview starts up to five seconds before the first change. If the browser can play the picture but lacks ALAC support, the preview plays the edited WAV alongside it. The download keeps the selected codec.
- For a separate audio file, choose **Audio-only format** and click **Export audio**. Choices include the original codec, WAV, FLAC, MP3 and AAC or ALAC in an M4A file.

In **Voice Conversion**, upload a video to preview the original picture and load its first soundtrack automatically. After converting the recording, you can preview and download the complete MP4. **Video Dubbing** has its own full MP4 export and preview. Video import and format conversion require FFmpeg and ffprobe, included in the Docker image.

The demo remembers your active tab, inpainting model, ASR backend and model, checkboxes, and advanced settings when you return to the same address in the same browser. Inpaint and Text to Speech keep separate sampling settings.

Successful transcriptions and their word timestamps are cached in `./cache/asr` beside the Compose file. Upload the same file and select the same backend and model to reuse its transcript, even if the filename changed. You can also run ASR again to refresh it. For installations without Compose, set `PLAYDIFFUSION_ASR_CACHE_DIR` to choose the cache directory.

All three ASR backends check that each word has an ordered, positive-duration interval matching the transcript before offering a cached result. If Whisper returns unusable timings, the text stays available for review. Try another model or rerun ASR to enable local editing.

To try a different recognizer for English dialogue, select **Qwen3-ASR-1.7B** under **ASR Backend** and click **Run ASR**. The first run downloads about 6.5 GB of weights for the recognizer and Qwen3-ForcedAligner-0.6B into the mounted Hugging Face cache. Both models run locally. The aligner adds word timestamps for editing, and long gaps detected between speech regions retain their positions on the original timeline. Qwen has a separate transcript cache and the app loads its models only for transcription.

If local Whisper gets stuck repeating a word, phrase, or whole sentence, the app retries with independent decoding windows and temperature fallback. On the retry, a local voice detector identifies long gaps in dialogue so Whisper can skip them and resume at the next line. Word timestamps still refer to the original recording. If the detector finds no usable speech intervals, the retry uses the full audio. If the retry also produces a loop, the app shows the first result with a warning and skips caching it. Existing local cache entries with such a loop are also skipped. Click **Run ASR** to transcribe the recording again, or select a model with a healthy cached transcript and click **Use cached transcript**.

With the default **PlayDiffusion** inpainter, run transcription to get word timestamps, change the text, and leave **Edit only near changed words** checked. With **Preserve neighboring words** enabled (the default), a timed single-word substitution regenerates the changed word and uses the surrounding recorded words as model context. Uncheck it to let the model regenerate adjacent words too. Insertions, deletions and multiword changes use the wider context for generation. The splice uses up to 60 ms of crossfade on each side. When the original and synthesized waveforms of an audible neighbor align poorly at a word-only edit, the mixer shortens that side's fade to at most 20 ms to avoid a dip or two overlapping voices. Transcription still covers the full input.

**Speaker context** controls which neighboring speech the local models hear. Leave **Both sides** selected for a continuous line. For the first word of a new speaker, choose **After edit** to exclude the previous line. For the last word before a speaker change, choose **Before edit**. This applies to every edit in the run. Each needs an unchanged, audible word on the selected side within the context window of up to six words and five seconds. The browser remembers the setting. The Python option is `reference_context="both"`, `"before"` or `"after"`.

The editor splits long chains of separate edits at unchanged words to keep excerpts short. A single long replacement stays together. Local edits copy the decoded samples outside each highlighted splice exactly. The full output, previews and region downloads use WAV with the source sample rate, channel count and PCM or floating-point bit depth. For example, 24-bit stereo WAV and FLAC inputs produce 24-bit stereo WAVs. Lossy inputs such as MP3 export to 32-bit float WAV to avoid another lossy encode.

**Keep video sync** is on by default for local PlayDiffusion edits. It gives each replacement the duration of its original region, including any neighbors you regenerate. Later audio stays at the same sample positions even with multiple edits. The model controls the timing of individual syllables within each region. If a replacement sounds rushed, shorten the wording or include a longer phrase. Turn the switch off to allow duration changes and use the syllable ratio setting. The browser remembers your choice. F5 always fits the original duration.

### Regenerate several words or phrases

All seven inpainting choices can regenerate correctly spelled words and change the wording in the same run. In **Desired output text**, put square brackets around each word or phrase you want to hear again. For example, if the original says “The hippogriffs flew over the old castle”, enter `The [hippogriffs] soared over [the old castle]`. The **Original words / Replacement words** table shows all three edits in recording order.

| Original words | Replacement words |
| --- | --- |
| hippogriffs | hippogriffs |
| flew | soared |
| the old castle | the old castle |

You can also select words by timestamp. Choose **First word to regenerate** and optionally **Last word to regenerate**. Click **Add selection** to pick another word or range. **Run Inpainter** includes the current selection, checked entries under **Added selections**, bracketed words and ordinary text changes. The word numbers in the table always refer to the original recording. Overlapping ranges render once. The models can render adjacent words together when there is no long pause between them.

Uncheck an added selection to exclude it. **Clear all** resets the timestamp selections and removes bracket markers while keeping wording changes. Markup stays out of the model prompt. To keep literal brackets in the text, type `\[Music\]`. The app escapes these automatically when loading a transcript.

Uncheck **Preserve neighboring words** if you also want to regenerate the transition into the next word. In Python, pass plain text as `output_text` and set `regenerate_word_ranges=[(1, 2), (4, 7)]` on `InpaintInput` for the two selections above. Indices start at zero and the end is exclusive. The single-range option `regenerate_word_range=(i, i + 1)` still works.

Local edits use unchanged words in the excerpt to match speech level and tone. For each substitution with identifiable boundaries, the mixer also compares the active speech in the original and generated words. In stereo, clear speech in the original word determines the replacement's left/right balance, even if the surrounding speaker is on the other side. The mixer can raise or lower the replacement by up to 3 dB beyond the initial level match to account for differences in syllable emphasis. This adjustment fades in and out inside the word. Very short or noise-dominated words rely on the initial match. Suitable nearby pauses provide a reference for steady background noise.

After rendering, both players seek to five seconds before the first splice, or to the beginning for an earlier edit. The waveforms highlight each splice, including its crossfades, on their own timelines. Select a region under **Listen to an edited region** to compare the original and edited excerpts.

Use the download arrow on **Output audio** to save the complete recording. The filename includes the source name, model and edit times on the output timeline. For example, `Scene 03-edited-f5-tts-2-regions-10.015s-48.200s.wav` has two edited regions. The first starts at 10.015 seconds and the last ends at 48.200 seconds.

**Download edited regions (WAV)** lists one file per changed region. Click the download arrow beside a filename to save that part of the finished recording with up to three seconds of audio on either side. The filename includes the region number and its start and end times in the edited recording.

To investigate an audible edit, enable **Save edit diagnostics** before running the local inpainter. Compose writes to `./diagnostics/` beside the Compose file, with one folder per rendered excerpt in each run. Compare `original.wav`, `raw-render.wav` and `final.wav`. In `levels.json`, the `splices` list gives each splice's positions within those files and the model's regeneration boundaries. The report also includes the excerpt transcript, word timestamps, recording positions and level measurements. Diagnostic capture is off by default.

For each splice, `levels_per_channel` gives peak and RMS levels in dBFS for the original, raw and final audio. Under `mix`, `word_match` records whether the mixer could calibrate that word and why it skipped a correction. Gains are linear multipliers and crossfade lengths are measured in sample frames.

When the demo cannot locate a local edit, it asks you to rerun transcription. Uncheck **Edit only near changed words** to resynthesize the entire recording with PlayDiffusion at the vocoder's native rate in 16-bit mono. The timestamped selectors also work in this mode.

In Python, set `keep_video_sync=True` on `InpaintInput` to lock local edits to the recording's timeline. The Python API defaults to variable timing and can fall back to full resynthesis for ordinary text changes with missing timestamps. Set `allow_full_fallback=False` to keep variable timing while requiring local editing. Use `local_edit=False` to request full resynthesis explicitly. Local edits return 24-bit and 32-bit integer samples in an `int32` array with 24-bit samples left-aligned. When writing with SoundFile, specify the source WAV subtype to retain that precision.

### Using F5-TTS for a pronunciation repair

In **Inpaint**, choose **F5-TTS** under **Inpainting model** below the transcript. You can switch models using the same ASR transcript and word times. The separate **ASR Backend** and **Local Whisper Model** controls choose how the transcript is generated.

- If the text needs correcting, change the word or phrase in **Desired output text** and click **Run Inpainter**.
- To give another word a new take in the same run, use the timestamped word selectors.
- If the end of the old pronunciation bleeds through, uncheck **Preserve neighboring words** to regenerate the transition into the next word. You can compare the splices under **Listen to an edited region**.

F5 fits a replacement into the original time span and uses surrounding speech as a voice reference. The editor runs locally, uses the same level matching and stereo splice as PlayDiffusion, and preserves the recording duration. Use PlayDiffusion for standalone insertions, deletions or full-recording generation.

The first F5 edit downloads about 1.4 GB into the mounted Hugging Face cache. The supplied F5TTS_v1_Base checkpoint targets English and Mandarin Chinese and is licensed under CC BY-NC 4.0. [F5-TTS model card](https://huggingface.co/SWivid/F5-TTS) · [Checkpoint language details](https://github.com/SWivid/F5-TTS/blob/main/src/f5_tts/infer/SHARED.md)

### Optional inpainting models

Start the app and one worker from the directory containing `compose.yml`. For example, use the following command for CosyVoice 3 Base.

```sh
docker compose up -d --build playdiffusion cosyvoice-tts
```

Choose the matching **Inpainting model** below the transcript. To try a different worker, run `docker compose up -d --build` with its service name. The first generation downloads missing weights to the shared Hugging Face cache. Each worker stays loaded until stopped. On a shared GPU, release idle workers with a command such as `docker compose stop cosyvoice-tts`.

| Model | Compose service | How it edits |
| --- | --- | --- |
| CosyVoice 3 Base | `cosyvoice-tts` | Synthesizes only the new words using a nearby voice sample and its transcript. |
| CosyVoice 3 RL | `cosyvoice-rl` | Uses the same voice reference method with the RL language model. |
| Qwen3-TTS | `qwen-tts` | Uses the 1.7B Base voice cloning model. |
| [FireRedTTS3-Instruct](https://github.com/FireRedTeam/FireRedTTS3) | `firered-instruct` | Edits a local clip of up to 20 seconds. The app checks the returned transcript and uses Qwen3-ForcedAligner to locate the replacement. The Instruct checkpoint adds about 8.5 GB if Base is already cached. |
| [VoiceCraft](https://github.com/jasonppy/VoiceCraft#license) | `voicecraft` | Fills a timed mask in up to 16 seconds of English speech. The GigaSpeech 830M checkpoint and codec use about 4.5 GB. Review the upstream model and code licenses before use. |

For CosyVoice and Qwen, provide at least a second of nearby speech from the same speaker. **Speaker context** lets you choose which side supplies the voice. The existing Text to Speech workers serve these three models. FireRed Instruct and VoiceCraft have their own loopback services on ports 7878 and 7879. Only change `PLAYDIFFUSION_FIRERED_INSTRUCT_URL` or `PLAYDIFFUSION_VOICECRAFT_URL` to a trusted endpoint. The app sends local audio excerpts and text to these services.

All five workers fit each replacement to the original word interval, match levels and blend inside the edit. The editor keeps the recording length and the samples outside the selected regions. If a replacement would require a speed change beyond 0.5×–2×, select a longer phrase or turn off **Preserve neighboring words**. Use PlayDiffusion for standalone insertions or deletions. **Save edit diagnostics** records the generated and fitted durations and tempo ratio for each splice.

## Text to Speech

Select **Text to Speech** to speak new text in a reference voice. Use **Voice Conversion** when you already have the spoken performance.

1. Choose a speech model and enter the text you want spoken. Upload or record 6–10 seconds of clean speech from one speaker. References are optional for DramaBox and MiniMax H3. You can also use **Use a reference from Inpaint** to copy just the specified interval.
2. Where a reference transcript is offered, type the words in the clip or click **Transcribe reference** and correct them. A blank transcript runs local Whisper automatically. The cache matches the reference recording, Whisper model and reference language. Select **English** to reuse matching English Inpaint transcriptions. You can set the output language separately. A transcript with unreliable word times can be cached as text for synthesis. Inpaint and sentence selection still require valid timestamps.
3. Click **Convert to Speech**. Download the WAV from **Generated speech**. The filename includes the reference name and model. The browser remembers model settings and languages. It does not store the reference transcript or input text as preferences.

| Model | Compose profile | Controls and requirements |
| --- | --- | --- |
| PlayDiffusion | Default | English. Uses the original sampling controls and optional audio token ratio. |
| [F5-TTS](https://huggingface.co/SWivid/F5-TTS) | Default | English and Mandarin. Uses the same checkpoint as Inpaint. Requires a 1–12 second reference and transcript. Set the target duration to 0 for automatic timing or 0.1–30 seconds to fit the generated speech. A fixed duration overrides speed. The checkpoint uses CC BY-NC 4.0. |
| [Qwen3-TTS 1.7B Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) | `qwen-tts` | Ten languages and automatic language selection. Use the reference transcript for cloning or select **Use speaker embedding only** to skip transcription. |
| [CosyVoice 3 0.5B Base](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512/tree/main) | `cosyvoice-tts` | Uses `llm.pt`. Try 3–10 seconds of clean speech. The text determines the language. |
| [CosyVoice 3 0.5B RL](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512/tree/main) | `cosyvoice-rl` | Uses `llm.rl.pt`, the reinforcement-learned language model. Compare pronunciation and voice match with Base on the same text and reference. |
| [DramaBox · LTX-2.3](https://huggingface.co/ResembleAI/Dramabox) | `dramabox` | English. Direct the performance with text and optionally a 3–30 second reference. Uses up to the first ten seconds. Includes a Perth watermark. |
| [MiniMax H3 · WanGP](tts_services/wangp/README.md) | Separate WanGP worker | Scripted dialogue with up to three voice samples. Requires territory and license confirmation. |
| [FireRedTTS3 Base](https://github.com/FireRedTeam/FireRedTTS3) | `firered` | 24 languages including Czech. Choose the output language and provide a matching reference transcript. Spell out numbers and abbreviations. This service runs locally without the optional external text normalizer. |
| [Chatterbox Turbo](https://github.com/resemble-ai/chatterbox) | `chatterbox-tts` | English. Requires more than five seconds of reference audio. Supports `[laugh]`, `[cough]` and `[chuckle]`. |
| [XTTS-v2](https://huggingface.co/tts-hub/XTTS-v2) | `xtts` | 17 languages including Czech. Requires the license opt-in below. |
| [Chatterbox Multilingual](https://github.com/resemble-ai/chatterbox) | `chatterbox-mtl` | 23 languages. Choose the language of the new text. |

For either **CosyVoice 3** model, start with **Clone with reference transcript**. Use **Cross-lingual · voice only** to skip transcription, especially if the new text is in a different language. Supported languages include English, Chinese, Japanese, Korean, German, Spanish, French, Italian and Russian. For Japanese, try katakana. Both variants generate 24 kHz mono WAVs. Direct voice conversion bypasses the language model, so Base and RL appear only in Text to Speech.

To start both variants alongside the app, run `docker compose up -d --build playdiffusion cosyvoice-tts cosyvoice-rl`. Each adds about 2 GB of language model weights. They share about 2.4 GB of cached files with the CosyVoice converter. Each service loads its own copy into memory. For a local checkpoint, mount the pinned 2512 directory inside the service and set `COSYVOICE_TTS_MODEL_DIR` to that absolute path. The configuration must match the published revision.

For **DramaBox**, put a description such as “A woman speaks quietly with playful suspicion” in **Voice and delivery**. Enter ordinary dialogue in **Text to speak**, or quote the words and write actions outside the quotes, for example `"Who's there?" She sighs. "It's you."` Leave the duration at zero to estimate it, or choose 1–45 seconds. The model rounds to a roughly 0.32 second grid. Change the seed for another take. The [archived research code](https://github.com/resemble-ai/DramaBox) uses LTX-2.3's audio component. The ROCm service loads the released weights and 4-bit Gemma text encoder and skips the optional reference denoiser.

Both Chatterbox speech models retain the Perth watermark. Chatterbox Multilingual uses its built-in fallbacks for Chinese word segmentation, Hebrew diacritics and Russian stress marks. The optional services accept 1–30 seconds of reference audio, subject to model-specific limits above.

### Starting optional speech models on ROCm

From the folder containing `compose.yml`, start the Compose-managed TTS services with the following command. The WanGP worker runs separately.

```bash
docker compose --profile tts up -d --build
```

For just one model, replace `tts` with its profile from the table. To also start all optional voice converters, use `docker compose --profile tts --profile voices up -d --build`. The app and both built-in TTS models still work with `docker compose up -d --build`.

**XTTS-v2** requires acceptance of the [Coqui Public Model License](https://tts-hub.github.io/cpml/LICENSE.txt), which limits the model and its outputs to noncommercial use. Include the license or its URL when sharing the model or generated audio. The default configuration leaves acceptance unset. If you agree to the terms, add `COQUI_TOS_AGREED=1` to `.env` next to `compose.yml` and run `docker compose --profile xtts up -d --build` to apply the setting.

The Compose services download weights to `./cache/huggingface` on first use and retain loaded models until stopped. FireRed alone needs about 12.3 GB of downloads. Stop unused services to release memory, for example `docker compose --profile tts stop firered`. Check first-run progress with `docker compose --profile tts logs -f firered`.

The app sends text, the reference WAV and any required transcript to the selected service. The default endpoints listen on loopback. Qwen uses port 7863, FireRed 7864, Turbo 7865, XTTS 7866, Chatterbox Multilingual 7867, CosyVoice Base 7872, CosyVoice RL 7873 and DramaBox 7874. Only override `PLAYDIFFUSION_QWEN_TTS_URL`, `PLAYDIFFUSION_FIRERED_URL`, `PLAYDIFFUSION_CHATTERBOX_TTS_URL`, `PLAYDIFFUSION_XTTS_URL`, `PLAYDIFFUSION_CHATTERBOX_MTL_URL`, `PLAYDIFFUSION_COSYVOICE_TTS_URL`, `PLAYDIFFUSION_COSYVOICE_RL_URL` or `PLAYDIFFUSION_DRAMABOX_URL` with a trusted endpoint.

### MiniMax H3 through WanGP

**Powered by MiniMax H3.** Check the [MiniMax H3 license](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) and [WanGP terms](https://github.com/deepbeepmeep/WanGP/blob/main/LICENSE.txt). The H3 community license excludes the European Union, United Kingdom, United States and South Korea. The restrictions cover hosting, use and outputs. Operators should review the distribution and user terms before offering access.

On an eligible host, follow the [WanGP worker setup](tts_services/wangp/README.md). Activate the installed WanGP Python environment and run these commands from the PlayDiffusion checkout.

```bash
export WANGP_ROOT=/absolute/path/to/WanGP
python -m pip install fastapi uvicorn python-multipart numpy soundfile
python tts_services/wangp/service.py
```

In another terminal, run `docker compose up -d --build playdiffusion`. The app uses `http://127.0.0.1:7877` by default. Keep the worker private. Use `PLAYDIFFUSION_WANGP_URL` only for a trusted endpoint.

The first H3 generation in **Text to Speech** or **Video Dubbing** asks you to confirm eligibility and agree to the license. **Confirm and generate** lets WanGP automatically download missing model files into its own storage on the first valid request. Starting the worker, checking its health, selecting the model or cancelling the dialog never triggers the download. Confirmation applies to both tabs until you reload the page. It is a user declaration and does not check your location.

In **Text to Speech**, try one block per turn with optional voice samples in speaker order. Provide 2–15 seconds per sample. WanGP shares a 15-second budget across references. Set the duration limit to 4–300 seconds. The app starts at 30 seconds.

```text
Speaker 1:
[English, softly] Is anyone there?

Speaker 2:
[English, quietly] I'm by the window.
```

## Video Dubbing

Use **Video Dubbing** to replace selected lines in an existing video. **Transcript and speakers** analyzes the full soundtrack and lets you choose a different voice and model for each person. **Manual clip** works on a single short scene and also accepts silent videos.

After generating or exporting an MP4, use **Full video preview** above the download to play the entire movie and seek between edits. The player uses the same file you can download, including for partial exports. If your browser cannot decode the original video codec, download the MP4 and open it in a compatible player.

From the directory with `compose.yml`, start the app and the workers you want. For example, the following command starts both scripted models with public weights and CosyVoice 3 for voice conversion.

```bash
docker compose up -d --build playdiffusion cineforge dramabox cosyvoice
```

| Model | Input and limits | First download |
| --- | --- | --- |
| [Fun-CineForge](https://huggingface.co/FunAudioLLM/Fun-CineForge) | One speaker, 2.1–10 seconds, English or Chinese. Supply a 3–10 second reference. It uses facial features from the picture and can use the original audio to locate the active speaker. | About 14 GB |
| [CineDub](https://huggingface.co/Dalision/cinedub) | One or two English speakers, 1–10 seconds. Uses the picture and a script. References are optional. Requires gated model access. | About 17 GB |
| [DramaBox](https://github.com/resemble-ai/DramaBox) | One English speaker, 1–10 seconds. Synthesizes from the script, delivery, duration and optional reference. It does not analyze the picture. | About 17 GB, shared with Text to Speech |
| [MiniMax H3 · WanGP](tts_services/wangp/README.md) | One or two speakers, 1–10 seconds. The worker receives only the script, directions and optional voice samples. The app fits the generated speech to the scene. | Automatic after confirmation in the app, shared with Text to Speech |
| CosyVoice 3 | Transcript workflow, 0.5–10 seconds per take. Converts the recorded voice and keeps the original wording and performance. Requires a target voice. | Shared with Voice Conversion |

### Transcript and speakers

For the default setup, start the app and both voice workers with `docker compose up -d --build playdiffusion cineforge cosyvoice`. Upload a video, set a target voice for each speaker and click **Generate dubbed MP4**. This processes the checked lines in one run and makes a full-length MP4 available to download. The app copies the original video stream, mixes the finished takes into the first soundtrack and encodes that track once as mono or stereo AAC. It omits other audio tracks and subtitles.

1. **Analyze on upload** transcribes the movie automatically in this workflow. The manual clip workflow skips this step. Choose **Local Whisper** with automatic language detection or English, or **Qwen3-ASR-1.7B** for English. Choose a starting model under **Model for new speakers**. You can change each person's model later. To use different recognition settings or analyze manually, click **Analyze video**.
2. Leave **Reuse cached ASR** on to reuse matching timed transcripts. Video analysis uses a deterministic 16 kHz mono copy. Inpaint and Voice Conversion keep the original rate and channels, so their cache entries can differ. The app keeps speaker assignments, edited scripts and generated takes in the session. Reanalyzing or changing the movie resets them.
3. Check the detected speakers. The local WeSpeaker model groups lines across the entire recording. Set **Speaker count** to 0 for automatic detection or enter the expected total. Very short or ambiguous lines can remain **Uncertain**. Detection can mistake rapid handoffs or overlapping speech. It does not separate simultaneous voices.
4. Rename speakers, add missing ones and upload a clean voice for each, or choose **Source sentences** and select a first and optional last sentence. The range includes intervening audio. With optional references, an unreferenced model can produce a different voice across takes.
5. All assigned lines start selected. **Select all**, **Deselect all** and **Invert selection** apply across the dialogue. On a speaker card, use **Select speaker**, **Deselect speaker** or **Invert lines** to change just that person's checkboxes. **Only this speaker** clears the other speakers' lines. Assigning an **Uncertain** line selects it, and changing it back to **Uncertain** clears it. You can override individual **Dub** checkboxes at any time.
6. Play the original lines, correct the speaker dropdowns and type the script in **New dialogue**. For unchanged wording and delivery, choose **CosyVoice 3**. Choose a scripted model to change the words. Select a line and a word to split an unedited sentence, or merge adjacent lines from the same speaker.
7. **Backup model for short lines** applies when grouping nearby checked phrases and using available silence cannot meet the primary model's minimum duration. By default CosyVoice 3 converts the original performance using the same target voice. It cannot change words. For an edited line, select a scripted backup with a shorter minimum. Start the selected worker before generating. Choose **No backup** to use only the assigned model. The report lists any backup takes.
8. **Generate dubbed MP4** reuses matching takes and generates missing ones. The app can divide long unedited dialogue at word boundaries. If any selected lines fail, the app lists them and offers a clearly marked partial MP4 with their original audio, provided at least one full selected line succeeded. Fix the issue and click again to reuse completed work. Changes to a voice, model, script, grouping or mix settings require fresh takes for the affected intervals.
9. For detailed review, **Generate selected dialogue** prepares takes without assembling the movie. Compare the original and dubbed previews and download raw or fitted WAVs. **Regenerate chosen sentence** retries the take containing the checked line. Change the seed for another scripted performance. **Export selected dialogue to MP4** requires every selected take to be ready. Generate missing takes or uncheck those lines before exporting. The working previews use lower-resolution video.

On a memory-limited host, finish transcription before loading the voice models. In an 8 GB LXC on Strix Halo, loading Qwen3-ASR while a warm CosyVoice worker was resident could exhaust the container's RAM. Stop unused workers with a command such as `docker compose stop cosyvoice`, analyze the video, then restart the required worker with `docker compose up -d cosyvoice`. The app and its open editor can stay running.

### Manual clip

1. Upload a local MP4, MOV, MKV or WebM, enter **Start** and **End** times in seconds and click **Preview original selection**. H.264 MP4 is the safest choice for browser playback and export.
2. Write the dialogue or click **Transcribe selection** to replace the text with the local Whisper result. This uses the shared ASR cache for the selected audio. Correct the words and add speaker labels yourself for two-speaker scenes.
3. For CineDub or MiniMax H3, enter one turn per line, starting with `A:` and using `B:` for the other speaker. Give both voices a reference or leave both blank. CineDub uses three seconds of reference in total, split equally between speakers. For H3, supply at least two seconds per voice and use the delivery fields for language and style. For the other models, enter plain text for one speaker.
4. Set the voice and delivery instructions and click **Generate dialogue**. First use may take several minutes. Compare the original and dubbed previews. Save **Raw speech** to hear the model output and **Fitted selection** to hear the audio prepared for the movie. Changing settings clears the generated result.
5. Click **Export full video** to download an MP4. Export reuses the fitted audio. The video stream is copied at original resolution and frame rate. The output has one mono or stereo AAC track based on the first input soundtrack. Other tracks and subtitles are omitted. Source video codecs incompatible with MP4 require conversion before upload.

The working preview is a 25 fps copy up to 960 × 540. The mixer uses pitch-preserving tempo adjustment if needed, keeps the selected sample count, matches overall speech level and fades across 15 ms at each boundary. New dialogue can still differ in mouth timing and expression. Quiet stereo differences can retain some room sound. Music, effects and voices in the center of the original mix can disappear inside the interval. Use separate dialogue and ambience tracks when available. Export re-encodes the soundtrack, including audio outside the selection.

If the generated audio is less than half or more than twice the selection length, **Raw speech** remains available. Adjust the script or the selection and generate again to enable export.

### Dubbing diagnostics

Turn on **Save dubbing diagnostics** in **Video Dubbing** before generating. The setting is off by default and remembered in this browser for both workflows. In **Transcript and speakers**, you can also turn it on after a run and click **Generate selected dialogue** again. The app saves matching cached takes without generating them again. **Manual clip** captures during generation only.

Compose saves each take under `./diagnostics/<run>/dub-001/` beside the Compose file. Compare `original.wav`, `raw.wav` and `fitted.wav` to check the source, the model output before fitting, and the exact audio prepared for the movie. Only available stages are saved. A failed fit keeps the raw speech. A transcript generation failure records the error type.

`levels.json` includes the script, timings, model and backup choice, seed, mix settings, levels, quiet intervals measured in 20 ms windows and any reported face detection count. A cached WeSpeaker model can also compare the original and fitted speech to a single target voice. Short samples are less reliable. Timing changes can cause large level differences even when every word is present.

The app does not save the video or a separate copy of the voice reference in this folder. The audio and text stay on the server until you delete them. Turn capture off when you finish testing.

### CineDub setup

Review the [CineDub](https://huggingface.co/Dalision/cinedub) and [T5Gemma](https://huggingface.co/google/t5gemma-ml-ml-ul2) model terms. Both require access from your Hugging Face account. CineDub has noncommercial restrictions. After approval, set a read token in your shell as `HF_TOKEN` for the download command only. The worker checks access to the gated files before downloading and uses the mounted cache for later inference.

```bash
docker compose build cinedub
docker compose run --rm -e HF_TOKEN cinedub python download.py
docker compose run --rm cinedub python download.py --check
docker compose up -d --build playdiffusion cinedub
```

The `video` profile builds all three workers. The app uses loopback by default. Only point `PLAYDIFFUSION_CINEDUB_URL` (7875), `PLAYDIFFUSION_CINEFORGE_URL` (7876) and `PLAYDIFFUSION_DRAMABOX_URL` (7874) at services you trust. CineDub receives the silent selection, script and selected voice samples. Fun-CineForge can also receive the selection's audio. DramaBox receives only text, synthesis controls and any chosen voice reference. See the [CineDub notes](video_services/cinedub/NOTICE.md) and [Fun-CineForge notes](video_services/cineforge/NOTICE.md) for backend tests and model details.

To test DramaBox offline from the PlayDiffusion checkout after building its image, run the following command.

```bash
docker run --rm --network none -v "$PWD/tts_services/dramabox/tests:/tests:ro" playdiffusion-dramabox:local python -m unittest discover -s /tests
```

### Other options for video audio

For an existing recording where the actor's delivery matters, try **Voice Conversion** with CosyVoice 3 first. [ElevenLabs Voice Changer](https://elevenlabs.io/docs/overview/capabilities/voice-changer) offers a hosted speech-to-speech workflow. [MiniMax Speech](https://platform.minimax.io/docs/api-reference/speech-t2a-http) can synthesize a fresh Czech line from text for subsequent timing adjustment. [BytePlus Seed Audio](https://docs.byteplus.com/en/docs/modelark/seed-audio-1-5) takes video and a script for dubbing. These hosted alternatives would require sending inputs to a provider. None of the included workflows calls them. For ambient sound and effects, see [MMAudio](https://github.com/hkchengrex/MMAudio) and [HunyuanVideo Foley](https://github.com/Tencent-Hunyuan/HunyuanVideo-Foley).

## Converting a speaker's voice

The **Voice Conversion** tab combines whole-recording and selective conversion on the source timeline. The original Python `PlayDiffusion.rvc()` method remains available.

### Extract voices from one recording and use them in another

1. In **Voice Samples**, upload the recording that supplies the voices. Use audio, MP4, MOV, MKV or WebM. Choose local Whisper or Qwen3-ASR and click **Analyze reference**. The app reuses a matching cached transcript by default. If you already loaded a recording in **Voice Conversion**, **Copy recording from Voice Conversion** also brings over its transcript, speaker corrections and checked lines with assigned speakers.
2. Play the lines and correct the speaker labels. Assign **Uncertain** lines before checking them. Use **Select all**, **Invert selection** or **Uncheck all** across speakers. **Select speaker** and **Uncheck speaker** change only the chosen speaker’s lines. **Suggest for all speakers** picks whole lines within each voice’s time limit. Skip music, noisy passages and overlapping voices. Speaker detection cannot isolate people talking simultaneously.
3. Click **Build voice samples** once. Each speaker with checked lines gets a separate WAV download. With multiple speakers you can also download the full set as a ZIP. Use **Sample to preview** to hear how the model and silence settings in **Voice Conversion** affect each sample. CosyVoice 3, for example, uses up to 10 seconds.
4. Click **Open Voice Conversion** and upload the recording to edit. For a single voice, choose a **Built voice sample** and click **Use sample as default**. For several voices, choose **Selected sentences**, run ASR and pick a built sample on each speaker’s card. Click **Use sample** on each card, review the checked sentences and click **Convert selection**. Speaker numbers in the two recordings are independent.

The samples stay available across tabs during the current session. Changing the reference recording, labels or checked lines clears the sample list until you rebuild. Voices already assigned in **Voice Conversion** stay in place. Download WAVs before reloading the page to reuse them later. Each WAV contains all its checked lines in recording order at the original sample rate and channel count. Adjacent lines stay continuous, with a 60 ms pause between separate excerpts.

### Select sentences and speakers

1. Choose **Selected sentences**. Click **Use Inpaint recording** to copy the original audio, matching video if present, ASR settings, transcript and word times. Edits in **Desired output text** stay in Inpaint. You can also upload audio or video here and click **Run ASR** or **Use cached transcript**. Both tabs use the same mounted `./cache/asr` directory and match the recording by content and ASR settings.
2. In **Speakers**, check the detected voices. Leave **Speaker count** at 0 for automatic estimation, or enter a known count. **Add speaker** generates the next available name, such as **Speaker 3**. Change the name and click **Rename** to update every assigned line without losing the reference.
3. Upload or record clean speech in each speaker's **Reference voice** field. For PlayDiffusion, try 20–30 seconds because the encoder pads short references to 30 seconds. For Seed-VC v2 and ChatterboxVC, start with 8–10 seconds. You can also open **Reference from sentences**, pick **First sentence** and click **Use sentences**. Choose **Last sentence** for a continuous excerpt from the start of the first through the end of the last, including pauses. Check that the entire excerpt contains just the target speaker.
4. Loading a reference checks that speaker’s lines for conversion. **Keep original** unchecks the lines and retains the reference. **Convert all** checks them again. To share a reference, choose **Upload reference**, **Source range** or **Source sentences** at the top, then click **Use default** on each relevant speaker.
5. In **Sentences**, click **Play** to hear a line of the original recording. Use the speaker selector beside it to correct the assignment, or choose **Uncertain** to uncheck it. **Assign several sentences** moves multiple lines at once. These controls also work with detection disabled.
6. Check **Convert** for the sentences you want to change. Unchecked lines stay original. Checked lines without their own speaker reference use the default target. **Keep all** unchecks the list. Choose a conversion model and click **Convert selection** to produce one recording.

Speaker detection uses the WeSpeaker project's [VoxCeleb ResNet34](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34) on CPU. The first use downloads about 45 MB to the Hugging Face cache. See the [upstream model credits and license](https://github.com/wenet-e2e/wespeaker/blob/master/docs/pretrained.md#model-license). The app groups whole ASR sentences and phrases. Brief or indistinct lines may appear as **Uncertain**. Check any sentence that contains more than one voice. Use **Time range** for part of a sentence.

Voice Conversion and Video Dubbing use the same speaker detection for audio and video. When punctuation splits an uninterrupted phrase into short fragments, the detector can listen to them together. You can still play, assign and convert each line separately. Automatic detection can also find a recurring speaker from several consistent short replies. Isolated interjections under 0.6 seconds usually need manual assignment.

The ASR cache stores the original transcript and timings. Use **Detect speakers** to repeat detection without transcribing again. This resets speaker names, references and selections. Loading another transcript also resets those assignments.

**Skip silence in voice references** is on by default for uploads, recordings and sentence ranges, including each speaker's own target. It trims quiet ends and shortens quiet gaps of at least half a second, leaving about 100 ms beside speech. If the selection is at least a second long, cleanup keeps at least one second. Each model's duration limit applies after cleanup. The browser remembers this setting.

Use **Listen to prepared reference** to check the exact excerpt before conversion. If you hear a missing breath or quiet syllable, disable cleanup and listen again. The original upload, source timing and pauses in the performance remain unchanged. Background music and other voices can still be heard in a reference. Pick a different excerpt if you hear them.

### Clean converted speech

**Voice cleanup** defaults to **Off**. The browser remembers your choice. Start the optional worker for the model you want on the server.

| Model | When to try it | Startup command |
| --- | --- | --- |
| [DeepFilterNet3](https://github.com/Rikorose/DeepFilterNet) | Hiss or background noise. Runs on x86-64 CPU with a 12 dB attenuation limit. The image includes the model. | `docker compose up -d --build deepfilter` |
| [Resemble Enhance](https://github.com/resemble-ai/resemble-enhance) | Muffled or degraded speech. Uses ROCm when available and downloads about 680 MiB on first use into the shared Hugging Face cache. | `docker compose up -d --build resemble-enhance` |

Try **Preview** on a short sentence first. Each new take passes through the chosen worker before level matching, stereo placement, blending and take comparison. The worker receives only the converted mono speech. The original recording, reference and unchecked lines bypass it. A reused preview has already been processed. Changing the setting clears saved previews.

Both workers preserve the number of samples. DeepFilterNet3 uses 16-bit PCM internally. Resemble Enhance can change timbre or consonants. Cleanup can reduce noise, but words that were generated incorrectly may still need a new take. Any music or other voices within a converted sentence may also be affected.

### Preview and save

For **Entire recording**, choose a target and model and click **Convert recording**. **Time range** accepts times in seconds. Use 0 for the end to include the rest of the recording. Only sentence selection requires transcription.

For a partial conversion, click **Preview** to compare one line with the original. **Convert selection** reuses the latest preview for each line and renders the rest. Changing the selection, assignments or settings clears those previews. The progress panel reports the model, preparation, current sentence and output steps. For optional models, the panel waits on each service request until that audio returns. The first request may take longer while the service loads its model.

Use **Sentence to preview or play** to choose any checked line across all speakers. The dropdown shows the transcript number, speaker, time and text. After conversion, switching sentences loads the saved excerpts immediately. The full recordings stay available below. To play an unchecked line, use **Play** in the transcript.

Download the full WAV from **Converted recording** or save individual regions with up to three seconds of surrounding audio on either side.

For a video, finish **Convert selection** or **Convert recording**. Choose **MP4 soundtrack** and click **Export converted MP4** to preview and download the full movie. When comparing takes, use **Export best fit MP4** and **Export default MP4** separately. A sentence preview alone cannot be exported as a movie.

The export copies the first video stream without re-encoding and includes one converted soundtrack. Additional tracks, chapters and subtitles are omitted. **AAC** is the default. **Original codec** re-encodes the edited audio using the source codec where supported. **ALAC** preserves the mixed audio losslessly. Uploading or recording new audio detaches the previous movie.

### Measure similarity

Click **Measure similarity** after a preview or conversion. Each row compares the original and the final mixed speech to the target used for that sentence, including individual speaker assignments and the default target. Only rendered selections appear. The comparison excludes neighboring speech in previews and does not run the converter again. You can leave **Save conversion diagnostics** off.

The **vs. original** column shows the change from the original voice to the selected output. With multiple takes, **vs. default** shows how much the chosen take differs from the first take in similarity to the target. For example, a change from 0.41 to 0.57 gives +0.16. WeSpeaker cosine similarity ranges from −1 to 1. Treat short clips cautiously and listen for clear words, timing and natural delivery. A high score alone cannot detect garbled speech. The first measurement may download the local WeSpeaker model. Audio stays local.

The comparison uses up to ten seconds from the start of each selection and its prepared target. Recordings and manual ranges get one row. Segments under 0.6 seconds and unusable audio show a reason instead of a score. A new preview replaces that line's take. Changing settings or assignments clears the results.

### Automatically compare takes

**One take** keeps the original workflow and speed. **Best of 2** and **Best of 3** try alternate settings for selections up to 15 seconds long. They can take two or three times as long. The browser remembers this setting. Each line gets its own winner, even in a grouped request. The next conversion still reuses the preview you heard.

| Model | Alternatives after your current settings |
|---|---|
| Seed-VC v2 | 30 steps with intelligibility guidance at 0. Try similarity guidance of 0, 0.35 and 0.7 in order, skipping duplicate settings. A fixed seed stays fixed. |
| MioCodec | Toggle reference context. This model has two distinct options. |
| PlayDiffusion | Repeat a short reference with quiet gaps to use more of the encoder window. For references of 15 seconds or longer, try centered 15- and 10-second excerpts when usable. |
| CosyVoice 3 | **Advanced** tries a different acoustic setting on take two and a clean excerpt of the target on take three. |
| LAION Humaneness | Increase the starting seed by one for each additional take. |
| ChatterboxVC and Vevo2 | Add 40 or 80 ms of quiet context at both ends, then remove it on the model's sample clock. |

For **CosyVoice 3**, start with **Advanced**, guidance **0.7** and **10** flow steps. With these settings the second take uses guidance 1.0 and 15 steps. Stronger guidance may exaggerate the voice. More steps take longer. **Acoustic settings** varies only guidance and steps. **Reference excerpts** tries up to two different cuts from the first ten seconds of the prepared voice, favoring active speech with quiet boundaries. The app always measures similarity against the full prepared target. When there is too little clean audio for a new excerpt it varies padding instead. **Original padding** restores the previous behavior with the converter's default settings.

For multiple takes, choose how to rank each line.

- **Balanced** combines target similarity with checks for changes in pitch movement, voicing, rhythm, loudness and unusually strong high frequencies. A more consistent take can win with a slightly lower target similarity. The combined score only compares takes of the same line.
- **Balanced + Whisper** also compares the words in the original line and each candidate. It uses a cached multilingual Whisper small, base or tiny model on CPU, in that order. It skips this check if the model is missing, the source transcript is unreliable, or fewer than two takes have usable transcripts. Short lines can be misheard. These checks do not download models or save transcripts.
- **Similarity and levels** keeps the original ranking. It prefers measurable speech, checks for abrupt level changes and then picks the closest speaker match. If no take is long enough to score, it uses levels alone.

When the app compares multiple takes, it offers two WAV downloads for both the preview and the full recording.

- **Default** contains the first take of each line with your chosen settings.
- **Best fit** contains the winning take of each line. If the first take wins everywhere, the two recordings sound identical.

Play **Original excerpt**, **Default excerpt** and **Best fit excerpt** side by side. Starting one pauses the others. The scores above the players follow the selected sentence, for example **Default 0.664 → Best fit 0.670 (+0.006)**. The value in parentheses is the change from the first take. Use **Measure similarity** for all rendered lines and expand any take to see the settings and level changes for every candidate.

Both full recordings have their own players and downloads. They reuse the actual takes, including any previews used in the full recording. Each edited region also has a pair of named clips with three seconds of neighboring audio on either side where available.

Click **Measure similarity** to inspect the checks and settings for each take. The level check counts 20 ms windows that differ from the original by more than 12 dB after accounting for a consistent level shift. With diagnostics enabled, `generation_settings.take_selection` records each candidate's scores and settings. Diagnostics save raw audio only for the winning take.

### Mixing and timing

Each conversion uses the recorded speech as its input. All models share a mixer that tracks the source level and channel balance, crossfades up to 15 ms inside each boundary and restores sustained quiet pauses. The mixer estimates a typical speech level for each selection, limits extra gain to 6 dB above that calibration and reduces overloads locally across all channels. Long passages use overlapping chunks. The output keeps the source frame count, sample rate, channel count and PCM or floating-point precision. Decoded samples outside the selected intervals stay identical. Lossy inputs export as float WAV.

For centered stereo dialogue the mixer retains quiet differences between the left and right channels after subtracting the part correlated with the original voice. This can preserve room sound. Music or ambience mixed into the center channel can still change.

**Dialogue mix** controls how tightly the output follows the recording. **Standard** matches levels over about 140 ms. **Close** also corrects short attacks in 20 ms windows and reduces excess upper frequencies above 2.3 kHz by up to 8 dB. Try it when a word jumps out of the mix. If the voice loses too much brightness, use Standard. **Automatic** selects Close for Seed-VC and MioCodec and Standard for the other models. Changing this setting clears old previews.

**Group short lines for context** is on by default for PlayDiffusion (lines up to 1.5 seconds) and Seed-VC v2 (up to two seconds). The app groups selected lines with the same target into requests of up to four seconds including short silent gaps. Unselected audio stays out of these requests. Each line is cropped and placed back at its own timestamp. A preview is always an individual take, and the next conversion keeps it. To try the grouped version, convert the selection without previewing it first. Turn grouping off when the same target covers different performances that should stay independent.

Seed-VC v2 also checks for consistent timing differences of up to 30 ms by comparing the speech energy across frequency bands. It adjusts the crop only when the match clearly improves.

- If the voice sounds rough or drops out, click **Gentle**. This sets 30 diffusion steps and both guidance sliders to 0. The model still receives the target voice. Check consonants and speaker resemblance before using the take. **Restore Seed-VC defaults** sets the sliders to 30 steps, 0.7 similarity guidance and 0 intelligibility guidance.
- For a fresh take, leave **Random seed** at −1. To compare settings with the same starting noise, enter a number from 0 to 2147483647. Keep the references, selected lines and grouping the same. The seed applies separately to each model request. A grouped conversion and a single-line preview are different inputs. Results can vary across hardware and software versions.
- With **MioCodec**, identical inputs usually produce the same take. Try **Use reference context (experimental)** to decode the line with up to two seconds of target speech tokens on either side. The app keeps only the source interval. Compare both settings because this can improve one speaker and weaken another. Check the first and last syllables in particular.

The browser remembers these controls. Preset buttons leave the random seed unchanged. To install both service updates, run `docker compose --profile seed-vc --profile miocodec up -d --build playdiffusion seed-vc miocodec`. With older services, use a random seed of −1 and leave reference context off.

ChatterboxVC fades in its first 40 ms. The app adds padding to protect a word starting immediately. When the recording already has a quiet lead-in, the app uses that and pads only the last partial token.

Timing within a syllable, pitch and emotion can still change. Use isolated dialogue when available. Music, room sound and other voices in the selected intervals can also change.

### Diagnose a voice conversion

Turn on **Save conversion diagnostics** before clicking **Preview** or **Convert selection**. The setting is off by default and remembered in this browser. Compose saves one folder per selection under `./diagnostics/<run>/voice-001/` beside the Compose file. **Entire recording** saves the entire audio. Turn the setting off when finished. Captures stay on the server until you delete them.

Compare `original.wav`, `raw-render.wav` and `final.wav` on the same timeline. The raw file contains the mono model output at the source rate after trimming, resampling and any chunk joins, before level matching or fades. Listen for garbling there first. If only the final file sounds wrong, check `levels.json` for the selection times, model settings, gain limits, peak reduction and per-channel peak and RMS levels. The report lists the original target duration, silence removed, time cut by the model limit and duration used. Diagnostics omit target reference files and paths.

With **Voice cleanup** enabled, compare `raw-render.wav` to `cleaned-render.wav` to isolate the effect of cleanup. The report includes the cleanup model and levels before mixing.

If the conversion reuses a preview, its original and final WAVs are saved again with `reused_preview` set to true. Raw and cleaned files stay in the preview's run folder. Preview again with diagnostics enabled if you need new files. Pure silence skips synthesis and has no raw file.

For new takes, `mix.lines_in_model_request` counts the lines sharing a generation, `mix.chunk_crop_offsets_ms` reports timing corrections and `mix.treble_cut_db` records the treble reduction. Separate diagnostic folders are saved for each line even when several share a model request.

Compare `raw_vs_original` and `final_vs_original` to tell whether a level drop occurred before mixing. The report compares mono RMS in 20 ms windows with a −70 dBFS floor. It gives the largest change and its position in the recording, and the change in the proportion of energy above 3.5 kHz. A positive change means more treble. `relative_drop_windows_over_12_db` counts complete windows more than 12 dB below the typical level difference for that selection. Listen at `deepest_drop_at_seconds` to distinguish a misplaced syllable from missing audio.

When WeSpeaker is already cached, new conversions also include `speaker_similarity` for usable speech. Compare `original_vs_target`, `raw_vs_target` and `final_vs_target`. Higher cosine scores mean a closer match in this model. They cannot establish whether the take sounds natural or the words are clear. The comparison uses up to the first ten seconds of the prepared target and each selection. Treat `short_clip` results cautiously because at least one clip is under two seconds. No voice embeddings are saved and diagnostics never download the model.

### Conversion models

**PlayDiffusion** is the default and works with the standard app. To start the optional conversion services together on the ROCm host, run the following commands beside `compose.yml`.

```bash
docker compose --profile voices up -d --build
docker compose --profile voices logs -f seed-vc chatterbox cosyvoice miocodec vevo2 humaneness
```

To start only one extra service, replace `voices` with `seed-vc`, `chatterbox`, `cosyvoice`, `miocodec`, `vevo2` or `humaneness`. Each service loads its weights on first use and stores them in `./cache/huggingface`. Vevo2 also uses `./cache/whisper`. The app remembers your selected model in the browser. Each loaded model retains memory, so start just the ones you plan to use.

| Model | Behavior | First download |
| --- | --- | --- |
| [Seed-VC v2](https://github.com/Plachtaa/seed-vc/tree/51383efd921027683c89e5348211d93ff12ac2a8) | Timbre only, with style transfer disabled. Start with 30 diffusion steps and 0.7 voice similarity. Uses up to 25 seconds of reference audio. | About 2.2 GB |
| [ChatterboxVC](https://github.com/resemble-ai/chatterbox/blob/ab55923c27757c90cfcc407baa57dc25a7d25217/src/chatterbox/vc.py) | Uses the first 10 seconds of the prepared reference and applies the model's Perth watermark. | About 1.1 GB |
| [CosyVoice 3](https://github.com/QwenAudio/CosyVoice) | Qwen Audio's direct voice conversion path. Runs the speech tokenizer on CPU and the acoustic model and vocoder on ROCm when available. Up to 10 seconds of reference. | About 2.4 GB |
| [LAION Humaneness](https://huggingface.co/laion/Humaneness-Voice-Converter) | Experimental Chatterbox variant. Try 5–10 seconds of clean speech from one speaker and compare different seeds. See [credits and changes](vc_services/humaneness/NOTICE.md). | About 1.45 GB |
| [MioCodec 44.1 kHz v2](https://github.com/Aratako/MioCodec) | Combines source speech tokens with target voice features. Can pick up the reference microphone and room, so use dry speech. Up to 15 seconds of reference. | About 0.9 GB |
| [Vevo2 FM](https://versasinger.github.io/) | Uses only the flow-matching stage for timbre transfer, with pitch shifting disabled. Up to 10 seconds of reference. | About 4.3 GB including Whisper medium |

All optional converters require at least one second of audible reference speech. They listen on loopback at ports 7861 (Seed-VC), 7862 (ChatterboxVC), 7868 (CosyVoice), 7869 (MioCodec), 7870 (Vevo2) and 7871 (Humaneness). The app sends the selected speech and reference as WAV files to the chosen service. Use a trusted endpoint if you override `PLAYDIFFUSION_SEED_VC_URL`, `PLAYDIFFUSION_CHATTERBOX_URL`, `PLAYDIFFUSION_COSYVOICE_URL`, `PLAYDIFFUSION_MIOCODEC_URL`, `PLAYDIFFUSION_VEVO2_URL` or `PLAYDIFFUSION_HUMANENESS_URL`.

### Testing voice replacement

From the PlayDiffusion checkout, run `python -m unittest discover -s tests -p 'test_voice_*.py'` in the demo environment. Each service has a separate test suite for its own dependencies. After building the images, these commands run the service tests offline without loading model weights.

```bash
docker run --rm --network none -v "$PWD/seed_vc_service/tests:/tests:ro" playdiffusion-seed-vc:local python -m unittest discover -s /tests
docker run --rm --network none -v "$PWD/chatterbox_service/tests:/tests:ro" playdiffusion-chatterbox:local python -m unittest discover -s /tests
docker run --rm --network none -v "$PWD/tts_services/cosyvoice/tests:/tests:ro" playdiffusion-cosyvoice-tts:local python -m unittest discover -s /tests
for model in cosyvoice miocodec vevo2 humaneness; do
  docker run --rm --network none -v "$PWD/vc_services/$model/tests:/tests:ro" -v "$PWD/vc_services/tests:/shared:ro" "playdiffusion-$model:local" sh -c 'python -m unittest discover -s /tests && python -m unittest discover -s /shared'
done
```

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

Compose stores Whisper weights under `./cache/whisper`. If an existing container downloaded models into its own filesystem, copy them out before recreating it to avoid downloading them again.

```bash
mkdir -p ./cache/whisper
docker compose cp playdiffusion:/root/.cache/whisper/. ./cache/whisper/
```

The following standalone commands use the NVIDIA image.

```
podman build -t playdiffusion-py:latest .
```

```
podman run -it --rm \
  --device nvidia.com/gpu=all \
  --network=host \
  -v $HOME/.cache/huggingface:/app/.cache/huggingface \
  -v $HOME/.cache/whisper:/root/.cache/whisper \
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
  -v $HOME/.cache/whisper:/root/.cache/whisper \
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
