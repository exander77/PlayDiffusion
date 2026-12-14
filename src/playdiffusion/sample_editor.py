"""Build separate reference WAVs for the speakers in a conversation."""

from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import gradio as gr
import soundfile as sf
from gradio_client.utils import strip_invalid_filename_characters

from . import inpaint_media, sample_table, voice_cast, voice_editor
from .asr_cache import lookup_asr
from .qwen_asr_backend import QWEN_BACKEND
from .video_tab import _cache, _errors
from .voice_samples import build_samples, suggest_all, suggest_sentences, zip_samples
from .voice_service import SERVICES


def _controls(plan=None, selected=(), speaker=None):
    names = plan["speakers"] if plan else []
    speaker = speaker if speaker in names else next(iter(names), None)
    return (plan, *sample_table.render(plan, selected), gr.update(choices=names, value=speaker),
            gr.update(visible=bool(plan)))


def _new(plan, selected=()):
    speaker = plan["labels"][selected[0]] if selected else None
    return _controls({**plan, "roster_id": uuid4().hex}, selected, speaker)


@_errors
def copy_source(audio, plan, checked):
    if not audio:
        raise ValueError("Load the recording to edit first.")
    if not plan or plan["source"] != audio:
        return audio, None, None, *_controls(), "Recording copied. Analyze the reference to identify speakers."
    current, selected = voice_editor.read_lines(plan, checked)
    # Copy the original speech and manual speaker corrections, never the assigned targets.
    index = {k: current[k] for k in ("source", "text", "words", "sentences")}
    clone = voice_cast.new_cast(index, current["labels"])
    clone["speakers"] = list(current["speakers"])
    message = "Copied the transcript and speaker assignments."
    selected = [key for key in selected if current["labels"][key] in clone["speakers"]]
    if selected:
        message += " Checked lines with a speaker assignment are ready to sample."
    return audio, None, None, *_new(clone, selected), message


def _limit(backend):
    return SERVICES[backend].reference_seconds if backend in SERVICES else 30


@_errors
def edit(action, plan, rows, speaker, name, backend):
    if not plan:
        raise ValueError("Analyze a reference recording first.")
    plan, selected = voice_editor.read_lines(plan, rows)
    if action == "add":
        plan = voice_cast.add_speaker(plan, name)
        speaker = plan["speakers"][-1]
    elif action == "rename":
        plan = voice_cast.rename_speaker(plan, speaker, name)
        speaker = " ".join(name.split())
    elif action in ("suggest", "suggest-all"):
        if action == "suggest":
            if speaker not in plan["speakers"]:
                raise ValueError("Add or choose a reference speaker first.")
            picks = suggest_sentences(plan, speaker, _limit(backend))
            keep = {key for key in selected if plan["labels"][key] != speaker}
            keep.update(picks)
            selected = [key for key in plan["sentences"] if key in keep]
        else:
            picks = selected = suggest_all(plan, _limit(backend))
        if not picks:
            raise ValueError("No complete sentences fit. Check a sentence manually or choose another speaker.")
    else:
        raise ValueError("Unknown reference action.")
    return *_controls(plan, selected, speaker), ""


def assemble(plan, rows, audio, progress=None):
    """Keep full samples independent of the current converter's reference limit."""
    if not audio or not plan or audio != plan["source"]:
        raise ValueError("Analyze the current reference recording first.")
    plan, chosen = voice_editor.read_lines(plan, rows)
    batch = dict(id=uuid4().hex, audio=audio, rows=rows, voices={}, archive=None)
    with TemporaryDirectory() as work:
        if progress is not None:
            progress(.05, desc=f"Grouping {len(chosen)} checked lines by speaker")
        samples = build_samples(plan, chosen, work)
        for i, (name, entry) in enumerate(samples.items()):
            if progress is not None:
                progress(.5 + .35 * i / len(samples), desc=f"Saving voice {i+1} of {len(samples)}")
            # Only the opaque key goes to the browser. Even a rebuild with identical
            # labels must not let an old selector bind a different speaker's audio.
            batch["voices"][f"{batch['id']}-{i}"] = dict(
                name=name, raw=_cache(entry["path"]), seconds=entry["seconds"], count=entry["count"])
        if len(samples) > 1:
            if progress is not None:
                progress(.9, desc="Packaging full-length samples")
            title = strip_invalid_filename_characters(Path(audio).stem, max_bytes=110) or "recording"
            batch["archive"] = _cache(zip_samples(samples, Path(work) / f"{title}-voice-samples.zip"))
    return batch


def publish_samples(batch, audio, rows):
    if not batch or (batch["audio"], batch["rows"]) != (audio, rows):
        return gr.skip()
    choices = voice_editor.sample_choices(batch)
    count = len(choices)
    message = "Built **1 voice sample**." if count == 1 else f"Built **{count} voice samples**."
    return (batch, gr.update(choices=choices, value=choices[0][1]),
            gr.update(value=batch["archive"], visible=count > 1), message, gr.update(visible=True))


def preview_sample(batch, choice, backend, trim, preview):
    if not batch or choice not in batch["voices"]:
        return None
    raw = batch["voices"][choice]["raw"]
    prepared = preview(raw, None, backend, trim)
    seconds = sf.info(prepared).duration
    model = SERVICES[backend].name if backend in SERVICES else "PlayDiffusion"
    note = f"{model} preview · {seconds:.2f} s"
    if backend in SERVICES and seconds < 1:
        note += " · Choose at least one second of speech to convert with this model."
    elif backend in SERVICES and batch["voices"][choice]["seconds"] > _limit(backend):
        note += f" · Model limit {_limit(backend)} s."
    return (choice, backend, trim), prepared, note


def publish_preview(staged, batch, choice, backend, trim):
    if not staged or not batch or choice not in batch["voices"] or staged[0] != (choice, backend, trim):
        return gr.skip()
    return *staged[1:], gr.update(visible=True)


def controls(modes, extract, find_sentences, preview):
    """Build the Voice Samples tab. Bind the conversion controls after they exist."""
    gr.Markdown("Upload the recording **supplying the voices**. Analyze it, check the lines you want, "
                "then build one WAV per speaker. Use the samples directly in **Voice Conversion** "
                "during this session or download them for later.")
    with gr.Row():
        audio = gr.Audio(label="Recording to extract voices from", sources=["upload", "microphone"],
                         type="filepath", format=None, elem_id="sample-audio")
        with gr.Column():
            movie, binding, _ = inpaint_media.video_input(audio, extract, prefix="sample")
            copy = gr.Button("Copy recording from Voice Conversion", size="sm", elem_id="sample-copy")
    with gr.Row():
        recognizer = gr.Radio(["Local Whisper", QWEN_BACKEND], value="Local Whisper",
                              label="Reference ASR", elem_id="sample-asr")
        model = gr.Dropdown(["tiny", "base", "small", "medium", "large", "turbo"], value="tiny",
                            label="Reference Whisper model", elem_id="sample-whisper")
        count = gr.Number(label="Reference speaker count", info="0 detects automatically", value=0,
                          precision=0, minimum=0)
    recognizer.change(lambda value: gr.update(visible=value == "Local Whisper"), recognizer, model,
                      queue=False, api_name=False)
    with gr.Row():
        reuse = gr.Checkbox(label="Reuse cached reference transcript", value=True)
        analyze = gr.Button("Analyze reference", elem_id="sample-analyze")
    status = gr.Markdown(elem_id="sample-progress")
    plan, staged, built, batch = gr.State(), gr.State(), gr.State(), gr.State()
    with gr.Column(visible=False, elem_id="sample-editor") as editor:
        gr.Markdown("Check lines from as many speakers as you want. Each gets a separate WAV. "
                    "Assign **Uncertain** lines before selecting them. Avoid music and overlapping voices.")
        with gr.Row():
            select_all = gr.Button("Select all", size="sm", elem_id="sample-select-all")
            invert = gr.Button("Invert selection", size="sm", elem_id="sample-invert")
            clear = gr.Button("Uncheck all", size="sm", elem_id="sample-clear")
            auto = gr.Button("Suggest for all speakers", size="sm", elem_id="sample-suggest-all")
        with gr.Row():
            speaker = gr.Dropdown(label="Reference speaker", choices=[], interactive=True, elem_id="sample-speaker")
            with gr.Column(scale=2):
                gr.Markdown("Suggestions favor longer lines that fit the model selected in **Voice Conversion**.")
                with gr.Row():
                    all_lines = gr.Button("Select speaker", size="sm", elem_id="sample-all")
                    remove = gr.Button("Uncheck speaker", size="sm", elem_id="sample-remove")
                    suggest = gr.Button("Suggest lines", size="sm", elem_id="sample-suggest")
        with gr.Accordion("Edit reference speakers", open=False):
            with gr.Row():
                name = gr.Textbox(label="Name", placeholder="Leave blank to auto-name a new speaker")
                add = gr.Button("Add reference speaker", size="sm")
                rename = gr.Button("Rename reference speaker", size="sm")
        rows = gr.Textbox(value="", interactive=True, show_label=False, container=False, elem_id="sample-line-values")
        table = gr.HTML(elem_id="sample-sentences")
        build = gr.Button("Build voice samples", variant="primary", elem_id="sample-build")
        building = gr.Markdown(elem_id="sample-build-progress")
        with gr.Column(visible=False) as result:
            @gr.render(inputs=batch, triggers=[batch.change], show_progress="hidden")
            def sample_downloads(current):
                if current:
                    with gr.Row(elem_id="sample-downloads"):
                        for i, (key, voice) in enumerate(current["voices"].items()):
                            gr.DownloadButton(f"Download {voice['name']} (WAV) · {voice['seconds']:.2f} s",
                                              value=voice["raw"], elem_id=f"sample-download-{i}", key=key)

            with gr.Row():
                choice = gr.Dropdown(label="Sample to preview", choices=[], interactive=True, elem_id="sample-choice")
                archive = gr.DownloadButton("Download all samples (ZIP)", visible=False, elem_id="sample-archive")
            with gr.Column(visible=False) as listen:
                note = gr.Markdown(elem_id="sample-note")
                player = gr.Audio(label="Prepared model reference", interactive=False, format=None, elem_id="sample-preview")
            gr.Markdown("The preview uses the model and silence settings from **Voice Conversion**. "
                        "Each WAV includes all checked lines for its speaker. "
                        "In **Voice Conversion**, choose a sample for each speaker and click **Use sample**.")
            convert = gr.Button("Open Voice Conversion", variant="primary", elem_id="sample-open-conversion")
            convert.click(None, outputs=modes, queue=False, api_name=False, js="""() => {
                window.scrollTo({top: 0, behavior: "instant"});
                return [{__type__: "update", selected: "voice-replace"}];
            }""")

    outputs = [plan, rows, table, speaker, editor]
    ready = [batch, choice, archive, building, result]
    draft = [batch, audio, rows]
    inputs = [audio, movie, binding, recognizer, model, count, reuse]

    @_errors
    def recognize(path, video, pair, method, size, number, cached, progress=gr.Progress()):
        if not path or (video and pair != (video, path)):
            raise ValueError("Load a reference recording and wait for its waveform first.")
        if method not in ("Local Whisper", QWEN_BACKEND):
            raise ValueError("Choose a local reference ASR model.")
        progress(.01, desc="Looking for a cached transcript")
        hit = bool(cached and lookup_asr(path, method, size))
        index, _, message = find_sentences(path, method, size, "", hit, progress=progress)
        progress(.85, desc="Identifying reference speakers")
        try:
            current = voice_editor.detect_cast(index, number)
            message += " · " + current["detection_note"]
        except ValueError as exc:
            current = voice_cast.new_cast(index)
            message += f" · {exc} Add speakers manually or try again."
        return ((path, video, pair, method, size, number, cached), current, message), gr.skip()

    def publish(stamp, *values):
        if not stamp or stamp[0] != values:
            return gr.skip()
        return *_new(stamp[1]), stamp[2]

    job = analyze.click(recognize, inputs, [staged, status], show_progress_on=status, api_name=False)
    job.success(publish, [staged, *inputs], [*outputs, status], show_progress="hidden", api_name=False)
    gr.on([audio.input, audio.clear, movie.upload, movie.clear, recognizer.input, model.input],
          lambda: (*_controls(), ""), outputs=[*outputs, status], queue=False, api_name=False,
          show_progress="hidden", cancels=[job])

    def bind(source, source_plan, selection, backend, trim):
        copy.click(copy_source, [source, source_plan, selection], [audio, movie, binding, *outputs, status],
                   api_name=False, cancels=[job])
        for action, button in (("all", select_all), ("invert", invert), ("none", clear),
                               ("speaker", all_lines), ("remove-speaker", remove)):
            button.click(None, speaker, js=f"(who) => window.playDiffusionLines.selectSamples('{action}', who)",
                         queue=False, api_name=False)
        for action, button in (("suggest", suggest), ("suggest-all", auto),
                               ("add", add), ("rename", rename)):
            button.click(edit, [gr.State(action), plan, rows, speaker, name, backend], [*outputs, name],
                         show_progress="hidden", api_name=False, concurrency_id="edit-reference", concurrency_limit=1)

        @_errors
        def prepare(current, checked, path, progress=gr.Progress()):
            return assemble(current, checked, path, progress), gr.skip()

        task = build.click(prepare, [plan, rows, audio], [built, building], api_name=False,
                           show_progress_on=building, concurrency_id="edit-reference")
        task.success(publish_samples, [built, audio, rows], ready, show_progress="hidden", api_name=False)

        # Queued callbacks notify the dynamic speaker cards when their sample list changes.
        def reset():
            return (None, gr.update(choices=[], value=None), gr.update(value=None, visible=False),
                    "", gr.update(visible=False))

        gr.on([audio.change, rows.change], reset, outputs=ready, show_progress="hidden", api_name=False)

        pending = gr.State()
        live = [batch, choice, backend, trim]
        switch = gr.on([choice.change, backend.change, trim.change],
                       lambda: (None, gr.update(visible=False)), outputs=[player, listen], queue=False,
                       show_progress="hidden", api_name=False)
        load = switch.then(lambda *args: preview_sample(*args, preview), live, pending, api_name=False,
                           trigger_mode="always_last", concurrency_id="sample-preview", concurrency_limit=1)
        load.success(publish_preview, [pending, *live], [player, note, listen],
                     api_name=False, show_progress="hidden")

    return draft, bind, {"voice.sample_asr": recognizer, "voice.sample_whisper": model, "voice.sample_reuse": reuse}
