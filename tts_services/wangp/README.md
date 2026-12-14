# MiniMax H3 speech through WanGP

**Powered by MiniMax H3** through the [WanGP Python API](https://github.com/deepbeepmeep/WanGP/blob/main/docs/API.md).
This optional service uses an existing WanGP installation. PlayDiffusion does
not bundle WanGP or H3 weights, and Compose does not launch this service.

Check the [MiniMax H3 license](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE)
and [WanGP terms](https://github.com/deepbeepmeep/WanGP/blob/main/LICENSE.txt)
before installation or use. H3 excludes the EU, UK, Republic of Korea and US.
Only run this integration where the operator, users and deployment are eligible.
The confirmation records a user's assertion for the request. It cannot verify
location, grant rights or accept terms on the operator's behalf.

## Start the worker

1. Follow [WanGP's installation guide](https://github.com/deepbeepmeep/WanGP)
   on the supported machine. Use a dedicated checkout with its Python environment,
   GPU dependencies, network access and a persistent writable model directory.
   The integration targets [revision bfb63a8](https://github.com/deepbeepmeep/WanGP/tree/bfb63a8cb6bd507d5daa372d79d3277db950b252)
   and its [H3 voice clone preset](https://github.com/deepbeepmeep/WanGP/blob/bfb63a8cb6bd507d5daa372d79d3277db950b252/defaults/minimax_h3_tts_ref2va_pruned.json).
2. Activate that environment. From this directory run the following, adjusting
   the absolute checkout path. Keep a single worker per GPU.

   ```bash
   export WANGP_ROOT=/absolute/path/to/WanGP
   python -m pip install fastapi uvicorn python-multipart numpy soundfile
   python service.py
   ```

3. Check `curl --fail http://127.0.0.1:7877/health`. This checks the checkout's
   files only. It never imports WanGP, loads models or tests GPU availability.
   The host-network Compose app uses this address by default. Keep the service
   on loopback. It has no authentication. If a trusted private connection uses
   a different endpoint, set `PLAYDIFFUSION_WANGP_URL` to its base URL and
   recreate the app container.
4. Choose **MiniMax H3 · WanGP** in Text to Speech. Review the confirmation
   before generating. On the first confirmed, valid synthesis request, WanGP
   [downloads missing files](https://github.com/deepbeepmeep/WanGP/blob/bfb63a8cb6bd507d5daa372d79d3277db950b252/wgp.py#L4127-L4178)
   for the selected checkpoint, text encoder and dependencies, including
   [Whisper for dialogue cleanup](https://github.com/deepbeepmeep/WanGP/blob/bfb63a8cb6bd507d5daa372d79d3277db950b252/models/minimax_h3/minimax_h3_handler.py#L1842-L1845).
   No separate download command or CLI prompt is required in online mode.
   Leave offline mode disabled and provide any required repository access in
   the WanGP environment. The [rank-8 checkpoints](https://huggingface.co/DeepBeepMeep/MiniMax-H3/tree/main)
   alone are 21.1 GB for INT8 or 40.3 GB for BF16. Reserve additional space for
   the text encoder and supporting files. This first run can take much longer than subsequent
   ones. Restarting the worker releases the GPU and retains cached weights.

## Dialogue

```text
Speaker 1:
[English, softly] Is anyone there?

Speaker 2:
[English, quietly] I'm by the window.
```

Use one block per turn. Directions in square brackets guide delivery. Attach
up to three mono WAVs in speaker order, each 2–15 seconds. If the total exceeds
15 seconds, WanGP caps each clip at an equal share of 15 seconds. Speakers
without references use a generated voice. The duration is a maximum, from 4
to 300 whole seconds. A value of 0 uses the preset's 15 seconds. The worker
checks the [dialogue plan](https://github.com/deepbeepmeep/WanGP/blob/bfb63a8cb6bd507d5daa372d79d3277db950b252/models/minimax_h3/dialogue.py#L148-L172)
before rendering and suggests a longer limit if a turn would be cut. Each
turn gets at most 45 seconds. Split long turns and check the rendered speech.

## HTTP contract and tests

`POST /synthesize` takes form fields `text` (native prompt), `duration`, `seed`
(default 42), and `territory_confirmed`. Missing or false confirmation returns
403. Optional multipart files are `reference`, `reference_b` and `reference_c`.
The result is a 32 kHz stereo float WAV from WanGP's in-memory output.
The worker serializes jobs, disables WanGP console streaming and removes
request-specific references and gallery outputs after each request.

Run `python -m unittest discover -s tests -v` with `httpx` installed for
offline HTTP tests using a simulated WanGP session.
