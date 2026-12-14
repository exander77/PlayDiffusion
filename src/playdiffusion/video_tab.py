"""Gradio controls for short dubbing passes over an existing movie."""

from functools import wraps
from pathlib import Path
from tempfile import TemporaryDirectory

import gradio as gr
import soundfile as sf
from gradio.processing_utils import save_file_to_cache
from gradio.utils import get_upload_folder
from gradio_client.utils import strip_invalid_filename_characters

from . import audio_diagnostics, tts_workflow, video_clip, video_dub

_HINTS = {
    "cineforge": "Fun-CineForge uses the picture, the selected audio when present, and your reference voice. "
                 "Choose **2.1–10 seconds** with one speaker. Use English or Chinese and a **3–10 second** reference.",
    "cinedub": "CineDub uses the picture to time English dialogue. Choose **1–10 seconds**. "
               "For two speakers, start with A and prefix each line with `A:` or `B:`. "
               "Give both speakers a reference or leave both empty. It uses 3 seconds total, split equally. "
               "Requires access to [CineDub](https://huggingface.co/Dalision/cinedub) "
               "and [T5Gemma](https://huggingface.co/google/t5gemma-ml-ml-ul2).",
    "dramabox": "DramaBox generates a new performance from the script and optional voice sample. "
                "Choose **1–10 seconds** with one speaker. It uses the duration of the selection. "
                "The model does not see the video frames. Use plain English text or put dialogue in quotes "
                "and acting directions outside the quotes.",
    "wangp": tts_workflow.SERVICES["wangp"].hint + " Choose **1–10 seconds**. For two voices, "
             "start each line with `A:` or `B:` and add both references or leave both blank. "
             "Use the delivery fields for language and style. WanGP receives the script and voice samples only. "
             "The app fits the performance to your selection.",
}


def _hint(backend):
    if backend == "wangp":
        return _HINTS[backend]
    return _HINTS[backend] + f" Start with `docker compose --profile {backend} up -d --build`."


def _errors(callback):
    @wraps(callback)
    def run(*args, **kwargs):
        try:
            return callback(*args, **kwargs)
        except (ValueError, RuntimeError, OSError) as exc:
            raise gr.Error(str(exc)) from exc

    return run


def _cache(path):
    return save_file_to_cache(str(path), cache_dir=get_upload_folder())


def _name(source, backend, start, end):
    name = strip_invalid_filename_characters(Path(source).stem, max_bytes=110).strip(" .") or "video"
    return f"{name}-{backend}-{start:.3f}s-{end:.3f}s"


@_errors
def describe_video(path):
    if not path:
        return 0, 0, ""
    duration = video_clip.probe_video(path)
    return 0, min(10, int(duration * 1000) / 1000), f"Recording length **{duration:.3f} s**"


@_errors
def preview_video(path, start, end):
    with TemporaryDirectory() as work:
        movie, wave = video_clip.render_clip(path, start, end, work)
        return _cache(video_clip.preview(movie, wave, Path(work) / "original.mp4"))


@_errors
def transcribe_video(path, start, end, model, progress=gr.Progress()):
    import whisper_timestamped as whisper

    progress(.02, desc="Extracting audio from the selected video clip")
    with TemporaryDirectory() as work:
        _, wave = video_clip.render_clip(path, start, end, work)
        if not wave:
            raise ValueError("This video has no audio track. Enter the dialogue manually.")
        return tts_workflow.transcribe_reference(str(wave), whisper, model, "auto", progress=progress)


@_errors
def dub_video(path, start, end, backend, script, direction_a, reference_a, direction_b, reference_b,
              seed, skip_silence, match_levels, stereo_room, diagnostics=False, territory_confirmed=False,
              progress=gr.Progress()):
    """Cache only the chosen clip and audio. Full-length export is a separate action."""
    if backend == "wangp" and territory_confirmed is not True:
        return (gr.skip(),) * 8
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        progress(.03, desc="Preparing selected video and audio")
        movie, source = video_clip.render_clip(path, start, end, folder)
        name = _name(path, backend, start, end)
        progress(.15, desc=f"Generating dialogue with {video_dub.MODELS[backend]} · First use can take minutes")
        details = {}
        rate, samples = video_dub.generate(
            backend, script, movie, source, end - start, folder, reference_a=reference_a,
            reference_b=reference_b, direction_a=direction_a, direction_b=direction_b,
            seed=seed, skip_silence=skip_silence, details=details, territory_confirmed=territory_confirmed)
        raw, mixed = folder / (name + "-raw.wav"), folder / (name + ".wav")
        sf.write(raw, samples, rate, subtype="FLOAT")

        def capture(fitted):
            if not diagnostics:
                return ""
            directory = audio_diagnostics.new_capture_directory()
            turns = video_dub.script_turns(script, backend, direction_a, direction_b)
            metadata = dict(
                workflow="manual", backend=backend, start_seconds=start, end_seconds=end, turns=turns,
                seed=seed, skip_silence=skip_silence, match_levels=match_levels, stereo_room=stereo_room,
                status="ready" if fitted else "fit_failed", face_frames=details.get("face_frames"),
            )
            # A single voice score would misrepresent a take with two speakers.
            target = None
            if reference_a and all(turn["speaker"] == "A" for turn in turns):
                prepared = folder / "target-A.wav"
                target = prepared if prepared.is_file() else reference_a
            if directory and audio_diagnostics.save_dub_capture(
                    directory, 1, metadata=metadata, original=source, raw=raw, fitted=fitted, reference=target):
                return f" Saved dubbing diagnostics in `{directory.name}/`."
            return " Could not save dubbing diagnostics. Check the server logs and folder permissions."

        generated = f"**{video_dub.MODELS[backend]}** generated {len(samples) / rate:.3f} s."
        progress(.86, desc="Fitting the dialogue and blending the boundaries")
        try:
            out_rate, patch = video_dub.mix_selection(source, start, end, rate, samples, match_levels, stereo_room)
        except (ValueError, RuntimeError) as error:
            # Keep expensive takes available even if they cannot be fitted safely.
            message = (f"{generated} **Could not fit the {end - start:.3f} s selection.** {error} "
                       "You can still listen to or download **Raw speech**.") + capture(None)
            return gr.skip(), None, _cache(raw), None, message, None, gr.update(interactive=False), None
        sf.write(mixed, patch, out_rate, subtype="PCM_24")
        progress(.93, desc="Preparing the before and after clips")
        original = _cache(video_clip.preview(movie, source, folder / "original.mp4"))
        dubbed = _cache(video_clip.preview(movie, mixed, folder / (name + "-preview.mp4")))
        audio = _cache(mixed)
        result = (path, start, end, audio, name)
        message = (f"{generated} Fitted to **{end - start:.3f} s** at {start:.3f}–{end:.3f} s. "
                   "Export uses the original video stream.")
        message += video_dub.tempo_note(len(samples) / rate, end - start)
        if details.get("face_frames") == 0:
            message += " **No face detected.** Try a closer view of the speaker for better lip timing."
        elif details.get("face_frames"):
            message += f" Detected a face in {details['face_frames']} sampled frames."
        return original, dubbed, _cache(raw), audio, message + capture(mixed), result, gr.update(interactive=True), None


@_errors
def export_video(rendered):
    if not rendered:
        raise ValueError("Generate the dialogue before exporting.")
    path, start, end, audio, name = rendered
    with TemporaryDirectory() as tmp:
        return _cache(video_clip.replace_clip_audio(path, audio, start, end, Path(tmp) / (name + ".mp4")))


def movie_player(prefix, title="Full video preview", *, upload=False, soundtrack=False):
    """Render a native player and return its browser-only file change handler."""
    player_id = f"{prefix}-preview"
    fallback = ("You can still edit the soundtrack." if upload
                else "Download it to watch in a compatible player.")
    wav = ('<audio preload="metadata"></audio><small hidden>Playing the converted WAV with the picture. '
           'Your download keeps the selected soundtrack codec.</small>') if soundtrack else ""
    gr.HTML(
        f'<div hidden><strong>{title}</strong>'
        f'<video controls playsinline preload="metadata" aria-label="{title}"></video>'
        f'<p hidden>This browser could not play the video. {fallback}</p>{wav}</div>',
        elem_id=player_id, elem_classes=["dub-full-preview"],
    )
    return f"(file, ...args) => window.playDiffusionDubbing.preview('{player_id}', file, ...args)"


def _movie_output(prefix, label, title="Full video preview", *, soundtrack_inputs=()):
    """Play the download itself without passing the full movie through a second encoder."""
    handler = movie_player(prefix, title, soundtrack=bool(soundtrack_inputs))
    download = gr.File(label=label, interactive=False, elem_id=f"{prefix}-download")
    download.change(None, inputs=[download, *soundtrack_inputs], queue=False, api_name=False, js=handler)
    return download


def build_video_tab():
    from .video_editor import build_editor

    source = gr.File(label="Original video", file_types=[".mp4", ".mov", ".mkv", ".webm"],
                     type="filepath", elem_id="dub-video")
    length = gr.Markdown()
    mode = gr.Radio([("Transcript and speakers", "transcript"), ("Manual clip", "manual")],
                    value="transcript", label="Dubbing workflow", elem_id="dub-mode")
    diagnostics = gr.Checkbox(value=False, label="Save dubbing diagnostics", elem_id="dub-diagnostics",
                              info="Save selected audio, generated speech, text, timings and settings on the server. "
                                   "Reference recordings and video are excluded.")
    with gr.Column() as transcript:
        controls = build_editor(source, mode, diagnostics)
    with gr.Column(visible=False) as manual:
        controls.update(_manual_editor(source, length, diagnostics))
    mode.change(lambda value: (gr.update(visible=value == "transcript"), gr.update(visible=value == "manual")),
                mode, [transcript, manual], queue=False, api_name=False)
    return {"video.mode": mode, "video.diagnostics": diagnostics, **controls}


def _manual_editor(source, length, diagnostics):
    gr.Markdown("Select a short scene, write the dialogue and compare the result before exporting the full video.")
    with gr.Row():
        with gr.Column():
            with gr.Row():
                start = gr.Number(label="Start (s)", value=0, minimum=0, elem_id="dub-start")
                end = gr.Number(label="End (s)", value=0, minimum=0, elem_id="dub-end")
            preview = gr.Button("Preview original selection")
            backend = gr.Radio([(label, key) for key, label in video_dub.MODELS.items()],
                               label="Dubbing model", value="cineforge", elem_id="dub-model")
            hint = gr.Markdown(_hint("cineforge"))
            script = gr.Textbox(label="Dialogue", lines=4, elem_id="dub-script",
                                placeholder="Write what the speaker should say, or transcribe the selection.")
            with gr.Row():
                whisper_model = gr.Dropdown(list(tts_workflow.WHISPER_MODELS), value="small",
                                            label="Local Whisper")
                transcribe = gr.Button("Transcribe selection")
            gr.Markdown("Transcribing replaces the dialogue field and reuses cached results. "
                        "Check the words and mark speaker changes manually.")
        with gr.Column():
            direction_a = gr.Textbox(label="Speaker A · voice and delivery", lines=2,
                                      placeholder="An adult woman speaks softly in surprise.")
            reference_a = gr.Audio(label="Speaker A · reference", sources=["upload", "microphone"],
                                   type="filepath", format=None, elem_id="dub-ref-a")
            with gr.Group(visible=False, elem_id="dub-second") as second:
                direction_b = gr.Textbox(label="Speaker B · voice and delivery", lines=2)
                reference_b = gr.Audio(label="Speaker B · reference", sources=["upload", "microphone"],
                                       type="filepath", format=None, elem_id="dub-ref-b")
            seed = gr.Number(label="Seed", value=42, minimum=0, maximum=2147483647, precision=0)
            skip = gr.Checkbox(value=True, label="Skip silence in references")
            match = gr.Checkbox(value=True, label="Match original level")
            stereo = gr.Checkbox(value=True, label="Keep quiet stereo ambience",
                                 info="The selected sound is replaced. Centered music and effects can be lost.")
    generate = gr.Button("Generate dialogue", variant="primary")
    status = gr.Markdown()
    with gr.Row():
        original = gr.Video(label="Original selection", interactive=False, elem_id="dub-original")
        dubbed = gr.Video(label="Dubbed selection", interactive=False, elem_id="dub-preview")
    with gr.Row():
        raw = gr.Audio(label="Raw speech", interactive=False, format=None)
        mixed = gr.Audio(label="Fitted selection", interactive=False, format=None)
    export = gr.Button("Export full video", interactive=False)
    download = _movie_output("dub-manual", "Full MP4 · original video and one AAC soundtrack")
    state = gr.State()
    territory_confirmed = gr.Checkbox(value=False, visible=False)
    clip = [source, start, end]
    inputs = [*clip, backend, script, direction_a, reference_a, direction_b, reference_b, seed, skip, match, stereo]
    outputs = [dubbed, raw, mixed, status, state, export, download]
    source.change(describe_video, source, [start, end, length])
    backend.change(lambda model: (_hint(model), gr.update(visible=model in ("cinedub", "wangp"))),
                   backend, [hint, second], queue=False)
    view = preview.click(preview_video, clip, original)
    asr = transcribe.click(transcribe_video, [*clip, whisper_model], script)
    request = [*inputs, diagnostics, territory_confirmed]
    render = generate.click(dub_video, request, [original, *outputs],
                            js=f"(...args) => window.playDiffusionPreferences.dubRequest(args, {len(request)})",
                            show_progress_on=[dubbed])
    save = export.click(export_video, state, download)
    gr.on([field.change for field in clip], lambda: None, outputs=original,
          cancels=[view, asr], queue=False, show_progress="hidden")
    gr.on([field.change for field in inputs],
          lambda: (None, None, None, "", None, gr.update(interactive=False), None), outputs=outputs,
          cancels=[render, save], queue=False, show_progress="hidden")
    return {"video.backend": backend, "video.seed": seed, "video.skip": skip, "video.match": match,
            "video.stereo": stereo, "video.whisper": whisper_model}
