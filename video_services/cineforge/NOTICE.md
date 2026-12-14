# Fun-CineForge dialogue service

This image adapts the [FunAudioLLM demo](https://huggingface.co/spaces/FunAudioLLM/Fun-CineForge-Demo/tree/15ecf42a5208a6755723b19e94927da13b8d26cd)
and uses its [published English and Chinese models](https://huggingface.co/FunAudioLLM/Fun-CineForge/tree/b57d93ef30188df5086dd74f26bb768b1b8776b4).
The original Apache 2.0 license is included at `/opt/cineforge/LICENSE`. The service
uses the demo's tokenizer configuration, CPU visual processing and ROCm speech
generation. It skips voice activity detection because the user already selected
one speaker's interval. It returns the generated waveform directly so PlayDiffusion
can mix the audio and copy the original video stream into the export.

Choose a single speaker over 2.1–10 seconds. Use a 3–10 second reference and
provide a script and optional delivery instructions. The working video is a
silent 25 fps MP4. The original audio is sent separately when available to
help identify the active speaker. If the scene has no usable faces the visual
conditioning may be empty. The `X-CineForge-Face-Frames` response header reports
the number of face samples that the model detected.

The service downloads model files into the shared Hugging Face cache on first use.
To prepare them ahead of time, run these commands next to `compose.yml`.

```bash
docker compose build cineforge
docker compose run --rm cineforge python runtime.py --download
```

With the service running, `curl http://127.0.0.1:7876/health` lists any missing
cache files. Run the offline tests from the PlayDiffusion checkout after building
the image. They use FFmpeg and simulated model output, and do not require a GPU.

```bash
docker run --rm --network none -v "$PWD/video_services/cineforge/tests:/tests:ro" playdiffusion-cineforge:local python -m unittest discover -s /tests
```
