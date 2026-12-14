"""Export the last complete voice conversion, independently of sentence previews."""

import gradio as gr

from .inpaint_media import SOUNDTRACKS, cache_movie
from .video_tab import _errors, _movie_output


def attached_movie(source, movie, binding, codec):
    """Keep the original picture when copying a decoded soundtrack from Inpaint."""
    if not movie:
        return None, None, None
    if binding != (movie, source):
        raise gr.Error("Wait for the video soundtrack to load before copying the recording.")
    return movie, binding, codec


def _recording(order, revision, source, movie, binding):
    review = order.get("converted")
    if (not review or not review.get("full_id") or not movie or not source or review["source"] != source
            or order["latest"] != revision or review["revision"] != revision
            or review["movie"] != movie or binding != (movie, source)):
        return None
    return review


def _take(review, default):
    pair = review.get("recordings")
    if default:
        return pair[0] if pair else None
    return review["full_path"]


@_errors
def encode_voice(order, revision, source, movie, binding, codec, *, default):
    review = _recording(order, revision, source, movie, binding)
    path = _take(review, default) if review else None
    if not path:
        raise ValueError("Convert the current recording before exporting this take.")
    return review["full_id"], codec, cache_movie(movie, path, codec)


def publish_voice_export(staged, order, revision, source, movie, binding, codec):
    review = _recording(order, revision, source, movie, binding)
    if not review or not staged or staged[:2] != (review["full_id"], codec):
        return gr.skip()
    return staged[2]


def export_controls(staged, order, revision, source, movie, binding):
    review = _recording(order, revision, source, movie, binding)
    if not review or not staged or staged[0] != revision:
        return gr.skip()
    paired = bool(review.get("recordings"))
    label = "best fit" if paired else "converted"
    return gr.update(visible=True), gr.update(visible=paired), gr.update(value=f"Export {label} MP4"), None, None


def bind_exports(source, movie, binding, original_codec, revision, order, full, default_full, staged, published):
    with gr.Group(visible=False, elem_id="voice-exports") as exports:
        soundtrack = gr.Dropdown(SOUNDTRACKS, value="aac", label="MP4 soundtrack",
                                 elem_id="voice-mp4-codec", interactive=True)
        gr.Markdown("Copies the original video with one converted soundtrack. "
                    "AAC works in most browsers. ALAC is lossless.")
        with gr.Row():
            with gr.Column():
                best_movie = gr.Button("Export converted MP4", variant="primary", elem_id="voice-best-mp4")
                best_mp4 = _movie_output("voice-best-movie", "Download converted MP4", "Converted video",
                                         soundtrack_inputs=[full, soundtrack, original_codec])
            with gr.Column(visible=False) as default_group:
                default_movie = gr.Button("Export default MP4", elem_id="voice-default-mp4")
                default_mp4 = _movie_output("voice-default-movie", "Download default MP4", "Default video",
                                            soundtrack_inputs=[default_full, soundtrack, original_codec])
    inputs = [order, revision, source, movie, binding]
    outputs = [exports, default_group, best_movie, best_mp4, default_mp4]
    quiet = dict(queue=False, api_name=False, show_progress="hidden")
    published.success(export_controls, [staged, *inputs], outputs, **quiet)
    revision.change(lambda: (gr.update(visible=False), None, None), outputs=[exports, best_mp4, default_mp4], **quiet)
    soundtrack.change(lambda: (None, None), outputs=[best_mp4, default_mp4], **quiet)

    def connect(button, download, *, default):
        pending = gr.State()

        def encode(progress=gr.Progress(), *values):
            progress(.05, desc="Copying video and encoding soundtrack")
            return encode_voice(*values, default=default)

        job = button.click(encode, [*inputs, soundtrack], pending, show_progress_on=download, api_name=False)
        job.success(publish_voice_export, [pending, *inputs, soundtrack], download, **quiet)

    connect(best_movie, best_mp4, default=False)
    connect(default_movie, default_mp4, default=True)
    return soundtrack
