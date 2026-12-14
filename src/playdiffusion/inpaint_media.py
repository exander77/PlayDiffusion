"""Movie import and export shared by the Inpaint and Voice Conversion tabs."""

from pathlib import Path
from tempfile import TemporaryDirectory

import gradio as gr
import soundfile as sf

from .audio_export import export_edit_audio
from .video_import import export_edit_video, source_audio_codec
from .video_tab import _cache, _errors, _movie_output, movie_player


SOUNDTRACKS = [("Original codec", "original"), ("AAC", "aac"), ("ALAC", "alac")]


def publish_soundtrack(staged, current):
    """A slow decode must not replace a more recent upload."""
    if not current or not staged or current != staged[0]:
        return gr.skip()
    return staged[1], staged[:2], staged[2]


def clear_soundtrack(audio, binding):
    """Clear the movie's decoded waveform, preserving any unrelated audio upload."""
    linked = binding and binding[1] == audio
    return None if linked else gr.skip(), None, None


def video_input(audio, extract, *, prefix="edit"):
    movie = gr.File(label="Or upload a video", elem_id=f"{prefix}-import-video",
                    file_types=[".mp4", ".mov", ".mkv", ".webm"], type="filepath", interactive=True)
    staged, binding = gr.State(), gr.State()
    original_codec = gr.Textbox(visible=False)
    handler = movie_player(f"{prefix}-source", "Original video", upload=True)
    movie.change(None, inputs=movie, js=handler, queue=False, api_name=False)

    def decode(path, progress=gr.Progress()):
        progress(.05, desc="Extracting the first soundtrack")
        return path, extract(path), source_audio_codec(path)

    loading = movie.upload(decode, movie, staged, api_name=False, trigger_mode="always_last",
                           show_progress_on=audio)
    loading.success(publish_soundtrack, [staged, movie], [audio, binding, original_codec], queue=False,
                    api_name=False, show_progress="hidden")
    # Direct uploads, microphone recordings and trims detach the previous picture.
    # Updating the waveform with the decoded soundtrack does not fire Audio.input.
    audio.input(lambda: (None, None, None), outputs=[movie, binding, original_codec], queue=False,
                api_name=False, show_progress="hidden", cancels=[loading])
    movie.clear(clear_soundtrack, [audio, binding], [audio, binding, original_codec], queue=False,
                api_name=False, show_progress="hidden", cancels=[loading])
    return movie, binding, original_codec


def _current(order, review, audio, movie, binding):
    return bool(order.get("review_id") and review and audio
                and order.get("media") == (audio, movie, review[1])
                and (not movie or binding == (movie, audio)))


def export_controls(order, review, audio, movie, binding):
    ready = _current(order, review, audio, movie, binding)
    warning = ""
    if ready and movie:
        spans, rendered = review
        if (abs(sf.info(audio).duration - sf.info(rendered).duration) > .001
                or any(abs(a - c) > .001 or abs(b - d) > .001 for a, b, c, d in spans)):
            warning = ("**Timing changed.** Speech may drift from the picture. MP4 export trims or pads "
                       "the end of the audio to match the video. For fixed timing, use local editing "
                       "with **Keep video sync** or F5-TTS.")
    return gr.update(visible=ready), gr.update(visible=bool(ready and movie)), warning, None, None


def cache_movie(movie, rendered, codec):
    """Combine the original picture and a complete rendered WAV in a new MP4."""
    with TemporaryDirectory() as work:
        dest = Path(work) / f"{Path(rendered).stem}-{codec}.mp4"
        return _cache(export_edit_video(movie, rendered, dest, codec))


@_errors
def encode_edit(order, review, audio, movie, binding, codec, *, video):
    if not _current(order, review, audio, movie, binding) or (video and not movie):
        raise ValueError("The source or edit changed. Run Inpainter again before exporting.")
    ident = order["review_id"]
    rendered = Path(review[1])
    if video:
        path = cache_movie(movie, rendered, codec)
    else:
        with TemporaryDirectory() as work:
            out = export_edit_audio(rendered, movie or audio, codec, work)
            path = str(rendered) if out == rendered else _cache(out)
    return ident, codec, path


def publish_export(staged, order, review, audio, movie, binding, codec):
    # Check live controls again after FFmpeg returns. Inputs can change while
    # a long film is muxing, even when two films have the same soundtrack.
    if (not staged or staged[:2] != (order.get("review_id"), codec)
            or not _current(order, review, audio, movie, binding)):
        return gr.skip()
    return staged[2]


def bind_exports(audio, movie, binding, order, review, revision, render, output_audio, original_codec):
    with gr.Group(visible=False, elem_id="edit-exports") as exports:
        with gr.Group(visible=False, elem_id="edit-movie-options") as movie_options:
            with gr.Row():
                soundtrack = gr.Dropdown(SOUNDTRACKS, value="aac", label="MP4 soundtrack",
                                         elem_id="edit-mp4-codec", interactive=True)
                save_movie = gr.Button("Export edited MP4", variant="primary", elem_id="edit-save-movie")
            gr.Markdown("Copies the original video and adds one edited soundtrack. AAC works in most browsers. "
                        "ALAC is lossless and may need a separate player.")
            warning = gr.Markdown()
            mp4 = _movie_output("edit-result", "Download edited MP4", "Edited video",
                                soundtrack_inputs=[output_audio, soundtrack, original_codec])
        with gr.Row():
            encoding = gr.Dropdown([*SOUNDTRACKS, ("WAV", "wav"), ("FLAC", "flac"), ("MP3", "mp3")],
                                   value="original", label="Audio-only format", interactive=True,
                                   elem_id="edit-audio-codec")
            save_audio = gr.Button("Export audio", elem_id="edit-save-audio")
        encoded = gr.File(label="Download edited audio", interactive=False, elem_id="edit-encoded-audio")
        gr.Markdown("Original codec re-encodes the edited audio using the source codec. "
                    "The full WAV remains available in **Output audio**.")

    inputs = [order, review, audio, movie, binding]
    outputs = [exports, movie_options, warning, encoded, mp4]
    render.success(export_controls, inputs, outputs, queue=False, api_name=False, show_progress="hidden")
    revision.change(lambda: (gr.update(visible=False), None, None), outputs=[exports, encoded, mp4],
                    queue=False, api_name=False, show_progress="hidden")

    def connect(button, codec, download, *, video):
        staged = gr.State()

        def encode(progress=gr.Progress(), *values):
            progress(.05, desc="Copying video and encoding soundtrack" if video else "Encoding edited audio")
            return encode_edit(*values, video=video)

        job = button.click(encode, [*inputs, codec], staged, show_progress_on=download, api_name=False)
        job.success(publish_export, [staged, *inputs, codec], download, queue=False,
                    api_name=False, show_progress="hidden")
        codec.change(lambda: None, outputs=download, queue=False, api_name=False, show_progress="hidden")

    connect(save_movie, soundtrack, mp4, video=True)
    connect(save_audio, encoding, encoded, video=False)
    return {"inpaint.soundtrack": soundtrack, "inpaint.audio_format": encoding}
