"""Transcript-driven dubbing controls. Only edited words and choices come from the browser."""

import json
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

import gradio as gr
from gradio_client.utils import strip_invalid_filename_characters

from . import tts_workflow, video_analysis, video_clip, video_project as project
from .qwen_asr_backend import QWEN_BACKEND
from .video_tab import _cache, _errors, _movie_output
from .voice_segments import _timestamp
from .voice_speakers import UNCERTAIN

_MODELS = [(label, key) for key, label in project.MODELS.items()]
_MODEL_HELP = {
    "cosyvoice": "Keep the original words and performance. Choose a target voice of at least one second.",
    "cineforge": "Uses the picture. Supply 3–10 seconds of the target voice. English or Chinese.",
    "cinedub": "English dialogue guided by the picture. Optional 3-second reference. Requires gated model access.",
    "dramabox": "English dialogue with delivery instructions. A 3–30 second reference is optional.",
    "wangp": tts_workflow.SERVICES["wangp"].hint + " A voice sample of at least 2 seconds is optional.",
}


def _model_help(backend):
    hint = _MODEL_HELP[backend]
    if backend != "wangp":
        hint += f" Start with `docker compose up -d --build {backend}`."
    return hint


def _selection_controls(plan=None, key=None):
    if key is None:
        actions = [("Select all", True), ("Deselect all", False), ("Invert selection", "invert")]
    else:
        assigned = [row for row in plan["rows"] if row["speaker"] == key]
        count = sum(row["selected"] for row in assigned)
        gr.HTML(f'<strong data-dub-speaker="{escape(key)}" aria-live="polite">'
                f'{count} of {len(assigned)} lines selected</strong>')
        actions = [("Select speaker", True), ("Deselect speaker", False),
                   ("Invert lines", "invert"), ("Only this speaker", "only")]
    with gr.Row():
        for label, action in actions:
            identity = (plan["id"], key, label) if key is not None else None
            gr.Button(label, size="sm", min_width=112, key=identity).click(
                None, js=f"() => window.playDiffusionDubbing.select({json.dumps(action)}, {json.dumps(key)})",
                queue=False, api_name=False)


def _table(plan):
    names = {key: speaker["name"] for key, speaker in plan["speakers"].items()}
    names[UNCERTAIN] = UNCERTAIN
    output = [f'<div class="sentence-scroll" data-recording="{plan["id"]}" data-version="{plan["version"]}">',
              '<table><thead><tr><th>Line</th><th>Original dialogue</th><th>Speaker</th>'
              '<th>New dialogue</th><th>Dub</th></tr></thead><tbody>']
    for number, row in enumerate(plan["rows"], 1):
        choices = "".join(
            f'<option value="{escape(key)}"{" selected" if key == row["speaker"] else ""}>{escape(name)}</option>'
            for key, name in names.items())
        times = f'{_timestamp(row["start"])}–{_timestamp(row["end"])}'
        output.append(
            f'<tr data-id="{escape(row["id"])}"><td>#{number} <button type="button" data-dub="true" class="sentence-play" '
            f'data-number="{number}" data-start="{row["start"]}" data-end="{row["end"]}" '
            f'aria-label="Play sentence {number}">▶ Play</button></td>'
            f'<td><small>{times}</small><div>{escape(row["original"])}</div></td>'
            f'<td><select aria-label="Speaker for line {number}">{choices}</select></td>'
            f'<td><textarea rows="2" aria-label="New dialogue for line {number}">{escape(row["text"])}</textarea></td>'
            f'<td><input type="checkbox" aria-label="Dub line {number}"'
            f'{" checked" if row["selected"] else ""}{" disabled" if row["speaker"] == UNCERTAIN else ""}></td></tr>')
    count = sum(row["selected"] for row in plan["rows"])
    unknown = sum(row["speaker"] == UNCERTAIN for row in plan["rows"])
    note = f"{unknown} uncertain line{'s' if unknown != 1 else ''} will keep original audio." if unknown else ""
    output.append('</tbody></table></div><div class="sentence-status" role="status"></div>')
    return (f'<strong id="dub-count" aria-live="polite">{count} of {len(plan["rows"])} lines selected</strong> '
            f'<span id="dub-unassigned" aria-live="polite">{note}</span>' + "".join(output))


def _line_names(plan):
    return [f'#{i} · {_timestamp(row["start"])} · {row["original"][:90]}'
            for i, row in enumerate(plan["rows"], 1)]


def _structure(plan, focus=None):
    if not plan:
        return None, "", "", gr.update(choices=[], value=None)
    choices = [(name, row["id"]) for name, row in zip(_line_names(plan), plan["rows"])]
    return plan, plan["version"], _table(plan), gr.update(choices=choices, value=focus or choices[0][1])


def _word_choices(plan, row_id):
    row = next((r for r in plan["rows"] if r["id"] == row_id), None) if plan else None
    choices = [(f"{i} · {w['word']}", i) for i, w in enumerate(row["words"][:-1], 1)] if row else []
    return gr.update(choices=choices, value=None)


def _review(takes, key):
    take = (takes or {}).get(key)
    if not take:
        return "", None, None, None, None
    return (take["status"], take["original"], take["preview"], take["raw"], take["mixed"])


def _clear_review(takes=None):
    return takes or {}, "", gr.update(choices=[], value=None), *_review(None, None), None


def _clear():
    return *_structure(None), *_clear_review(), None, "", gr.update(visible=False)


def analyze(path, recognizer, size, language, detect, count, reuse, backend, progress=gr.Progress()):
    if not path:
        raise ValueError("Upload a video first.")
    progress(.02, desc="Extracting the full soundtrack")
    with TemporaryDirectory() as work:
        track = _cache(video_clip.extract_track(path, Path(work) / "soundtrack.wav"))
    rows, names, message = video_analysis.analyze_track(
        track, recognizer, size, language, detect=detect, count=count, reuse=reuse, progress=progress)
    plan = project.new_project(path, track, video_clip.probe_video(path), rows, names, backend)
    return plan, message


def _analyze_upload(path, workflow, automatic, current, *settings, progress):
    if not path or workflow != "transcript" or not automatic or (current and current["path"] == path):
        return None
    return analyze(path, *settings, progress=progress)


def _publish_analysis(result, path):
    # A slow recognizer can finish after the user has replaced the video.
    if not result or result[0]["path"] != path:
        return gr.skip()
    plan, message = result
    return *_structure(plan), *_clear_review(), plan["track"], message, gr.update(visible=True)


def _speaker_card(plan, slot, key, speaker, review_outputs):
    identity = (plan["id"], key)
    with gr.Row(key=(*identity, "card"), elem_classes=["voice-speaker-row"]):
        with gr.Column(key=(*identity, "settings")):
            with gr.Row():
                name = gr.Textbox(label="Speaker name", value=speaker["name"], key=(*identity, "name"),
                                  elem_id=f"dub-name-{slot}", interactive=True)
                model = gr.Dropdown(_MODELS, label="Model", value=speaker["backend"], key=(*identity, "model"),
                                    elem_id=f"dub-model-{slot}", interactive=True)
            help_text = gr.Markdown(_model_help(speaker["backend"]))
            model.change(_model_help, model, help_text, queue=False, show_progress="hidden", api_name=False)
            direction = gr.Textbox(label="Delivery for scripted models", value=speaker["direction"],
                                   placeholder="English, softly and with surprise", key=(*identity, "direction"))
            _selection_controls(plan, key)
        with gr.Column(key=(*identity, "voice")):
            mode = gr.Radio([("Upload reference", "upload"), ("Source sentences", "sentences")],
                            label="Target voice", value=speaker["mode"], key=(*identity, "mode"))
            upload = gr.Audio(label="Reference voice", type="filepath", format=None, interactive=True,
                              visible=speaker["mode"] == "upload", value=speaker["upload"],
                              key=(*identity, "audio"), elem_id=f"dub-reference-{slot}")
            # Hide the prior voice's review and download, retaining cached takes
            # for unchanged speakers when the next set of jobs is built.
            upload.input(lambda: _clear_review()[1:], outputs=review_outputs,
                         api_name=False, queue=False, show_progress="hidden")
            with gr.Group(visible=speaker["mode"] == "sentences") as picker:
                gr.Markdown("Choose a clean single voice. Leave the last line empty for one sentence.")
                labels = _line_names(plan)

                def choose(label, field, boundary):
                    choices = [(line, row[boundary]) for line, row in zip(labels, plan["rows"])]
                    value = speaker[field]
                    if value is not None and value not in dict(choices).values():
                        choices.append((f"Previous boundary · {_timestamp(value)}", value))
                    return gr.Dropdown(choices, label=label, interactive=True, value=value,
                                       key=(plan["version"], key, field))

                first = choose("First reference sentence", "first", "start")
                last = choose("Last reference sentence", "last", "end")
            mode.change(lambda choice: (gr.update(visible=choice == "upload"),
                                        gr.update(visible=choice == "sentences")), mode, [upload, picker],
                        queue=False, api_name=False)
    return [name, model, direction, mode, upload, first, last]


def _notice(message, *, clear_download=False):
    # Keep the text, review players and completed takes when validation fails.
    return (*((gr.skip(),) * 5), f'<strong role="status">{escape(message)}</strong>', *((gr.skip(),) * 6),
            None if clear_download else gr.skip())


def _publish_results(staged, current):
    version, results = staged
    if not current or current["version"] != version:
        return gr.skip()
    return results


def _export(plan, jobs, takes, *, partial=False):
    stem = strip_invalid_filename_characters(Path(plan["path"]).stem, max_bytes=110).strip(" .") or "video"
    tag = "partial-dub" if partial else "dubbed"
    with TemporaryDirectory() as work:
        output = Path(work) / f"{stem}-{tag}-{len(jobs)}-takes.mp4"
        return _cache(project.export(plan, jobs, takes, output))


def _build_movie(plan, jobs, takes, report, progress):
    # A long sentence can span several takes. If any part failed, keep
    # that entire sentence in the original voice in the partial MP4.
    missing = {key for job in jobs if job["error"] or not takes.get(job["key"], {}).get("mixed")
               for key in job["ids"]}
    ready = [job for job in jobs if missing.isdisjoint(job["ids"])]
    if not ready:
        report.append(" No MP4 was created. No complete selected lines were ready.")
        return None
    progress(.97, desc=f"Building MP4 with {len(ready)} takes")
    try:
        download = _export(plan, ready, takes, partial=bool(missing))
    except (ValueError, RuntimeError, OSError) as exc:
        # Preserve the expensive results for review and another export.
        report.append(f" <strong>MP4 export failed.</strong> {escape(str(exc))} Completed takes are saved in this tab.")
        return None
    if missing:
        numbers = ", ".join(f"#{i}" for i, row in enumerate(plan["rows"], 1) if row["id"] in missing)
        report.append(f" <strong>Partial MP4.</strong> Kept original audio for {numbers}. "
                      "Resolve the issues below and generate again to reuse completed takes.")
    else:
        report.append(" <strong>MP4 ready.</strong> All selected lines were dubbed.")
    kept = sum(not row["selected"] for row in plan["rows"])
    if kept:
        report.append(f" Kept {kept} unchecked line{'s' if kept != 1 else ''} in the original audio.")
    return download


def _update(action, plan, path, edits, focus, after, backend, takes, seed, skip, match, stereo, diagnostics, backup,
            confirmed, *cards, progress):
    if confirmed == "cancel":
        return _notice("Cancelled. No H3 download or dialogue generation was started.")
    plan = project.edited_project(plan, path, edits, cards)
    if action in ("split", "merge", "add"):
        index = next((i for i, row in enumerate(plan["rows"]) if row["id"] == focus), 0)
        plan = project.restructure(plan, action, focus, after, backend)
        return *_structure(plan, plan["rows"][index]["id"]), *_clear_review(takes)

    options = dict(skip_silence=skip, match_levels=match, stereo_room=stereo)
    jobs = project.jobs_for(plan, options, backup=backup)
    if action == "export":
        progress(.05, desc=f"Exporting {len(jobs)} take(s) in one soundtrack")
        return *((gr.skip(),) * 12), _export(plan, jobs, takes)
    if action == "redo" and not focus:
        raise ValueError("Choose a checked sentence to regenerate.")
    previous = takes or {}
    capture = project.DubDiagnostics(plan, options) if diagnostics else None
    takes, messages, preferred = project.generate(
        plan, jobs, takes, seed, options, confirmed == "confirmed", _cache, progress,
        redo=focus if action == "redo" else None, diagnostics=capture)
    ready = sum(bool(takes.get(j["key"], {}).get("mixed")) for j in jobs)
    choices = [(j["label"], j["key"]) for j in jobs if j["key"] in takes]
    key = preferred or (choices[0][1] if choices else None)
    report = [f"<strong>{ready} of {len(jobs)} takes ready for export.</strong>"]
    generated = sum(takes[j["key"]] is not previous.get(j["key"]) for j in jobs if j["key"] in takes)
    if not generated and not messages:
        report.append(" Reused all matching takes. Choose a checked sentence and click "
                      "<strong>Regenerate chosen sentence</strong> for a new performance.")
    elif generated:
        report.append(f" Generated {generated} new take(s).")
    download = _build_movie(plan, jobs, takes, report, progress) if action == "build" else None
    if capture:
        report.append(f"<p>{escape(capture.summary())}</p>")
    converted = [j["label"] for j in jobs if j.get("fallback_from") and takes.get(j["key"], {}).get("mixed")]
    if converted:
        report.append(f"<details><summary>Short replies using {escape(project.MODELS[backup])} · "
                      f"{len(converted)}</summary>" + "<br>".join(map(escape, converted)) + "</details>")
    if messages:
        report.append("<ul>" + "".join(f"<li>{escape(label)} · {escape(msg)}</li>"
                                      for label, msg in messages) + "</ul>")
    return (*((gr.skip(),) * 4), takes, "".join(report), gr.update(choices=choices, value=key),
            *_review(takes, key), download)


def build_editor(source, mode, diagnostics):
    gr.Markdown("Upload a video, set a target voice for each speaker, then click **Generate dubbed MP4**. "
                "All assigned lines start selected. Uncheck any lines you want to keep.")
    automatic = gr.Checkbox(value=True, label="Analyze on upload", elem_id="dub-auto")
    with gr.Row():
        recognizer = gr.Radio(["Local Whisper", QWEN_BACKEND], value="Local Whisper", label="Speech recognition")
        with gr.Group() as whisper_fields:
            size = gr.Dropdown(list(tts_workflow.WHISPER_MODELS), value="medium", label="Whisper model")
            language = gr.Radio([("Detect language", "auto"), ("English", "en")], value="auto",
                                label="Spoken language")
        qwen_note = gr.Markdown("Qwen3-ASR uses English word alignment.", visible=False)
        backend = gr.Dropdown(_MODELS, value="cineforge", label="Model for new speakers", interactive=True,
                              info="After analysis, change each existing speaker's model on their card.")
    recognizer.change(lambda value: (gr.update(visible=value != QWEN_BACKEND), gr.update(visible=value == QWEN_BACKEND)),
                      recognizer, [whisper_fields, qwen_note], queue=False, api_name=False)
    with gr.Row():
        reuse = gr.Checkbox(value=True, label="Reuse cached ASR")
        detect = gr.Checkbox(value=True, label="Detect speakers automatically")
        count = gr.Number(label="Speaker count", value=0, minimum=0, precision=0, info="0 estimates the count.")
        run = gr.Button("Analyze video")
    gr.Markdown("Analyze again to apply different recognition settings. This resets speaker assignments and takes.")
    analysis = gr.Markdown(elem_id="dub-analysis")
    plan, version, takes = gr.State(), gr.State(), gr.State({})
    edits, consent = gr.Textbox(visible=False), gr.Textbox(visible=False)
    with gr.Group(visible=False, elem_id="dub-editor") as editor:
        player = gr.Audio(label="Original soundtrack · analysis copy", format=None, interactive=False, elem_id="dub-track")
        with gr.Group(elem_id="dub-speakers"):
            with gr.Row():
                gr.Markdown("### Speakers")
                add = gr.Button("Add speaker", size="sm", scale=0)

            @gr.render(inputs=plan, triggers=[version.change], show_progress="hidden")
            def roster(current):
                if not current:
                    return
                fields = []
                for i, (key, speaker) in enumerate(current["speakers"].items()):
                    fields.extend(_speaker_card(current, i, key, speaker, results[1:]))
                common = [plan, source, edits, focus, after, backend, takes, seed, skip, match, stereo,
                          diagnostics, backup, consent]
                controls = [*common, *fields]
                keys = json.dumps(list(current["speakers"]))

                def bind(button, action):
                    def submit(progress=gr.Progress(), *args):
                        try:
                            return _update(action, *args, progress=progress)
                        except (ValueError, RuntimeError, OSError) as exc:
                            gr.Warning(str(exc))
                            return _notice(str(exc), clear_download=action in ("export", "build"))

                    js = (f"(...args) => window.playDiffusionDubbing.request(args, {len(common)}, "
                          f"{keys}, {json.dumps(action)})")
                    event = dict(js=js, api_name=False, concurrency_id="video-editor", concurrency_limit=1)
                    if action in ("split", "merge", "add"):
                        button.click(submit, controls, [*structure, *results], show_progress="hidden", **event)
                        return

                    # Gradio 5 resets show_progress_on when redrawing the speaker
                    # cards. Make the status the only visible output of the slow
                    # request so the players and transcript remain usable.
                    def stage(progress=gr.Progress(), *args):
                        result = submit(progress, *args)
                        return (current["version"], result[4:]), gr.skip()

                    staged = gr.State()
                    job = button.click(stage, controls, [staged, report], show_progress_on=report, **event)
                    job.success(_publish_results, [staged, plan], results,
                                show_progress="hidden", queue=False, api_name=False)

                for item, operation in ((add, "add"), (split, "split"), (merge, "merge"), (generate, "generate"),
                                        (build, "build"), (redo, "redo"), (export, "export")):
                    bind(item, operation)

        backup = gr.Dropdown([("No backup", "off"), *[(label, key) for label, key in _MODELS if key != "cineforge"]],
                             value="cosyvoice", label="Backup model for short lines", elem_id="dub-backup",
                             interactive=True, info="Uses the same target voice when a line is too short for its model. "
                             "CosyVoice 3 keeps the original words. For edits, choose a scripted backup.")
        backup_hint = gr.Markdown(_model_help("cosyvoice"))
        backup.change(lambda model: _model_help(model) if model != "off" else "", backup, backup_hint,
                      queue=False, show_progress="hidden", api_name=False)
        build = gr.Button("Generate dubbed MP4", variant="primary", elem_id="dub-build")
        gr.Markdown("Generates all checked lines and assembles the movie. If a line fails, a partial MP4 "
                    "keeps its original audio and lists the affected lines.")
        report = gr.HTML(elem_id="dub-report")
        download = _movie_output("dub-batch", "Exported MP4 · original video and one AAC soundtrack")
        with gr.Group(elem_id="dub-dialogue"):
            gr.Markdown("### Dialogue")
            gr.Markdown("Uncertain lines stay unchecked until you assign a speaker. "
                        "Uncheck overlapping speech to keep the original mix.")
            _selection_controls()
            table = gr.HTML(elem_id="dub-lines")
            with gr.Row():
                focus = gr.Dropdown(label="Sentence to edit or regenerate", choices=[], interactive=True,
                                    elem_id="dub-focus", scale=2)
                after = gr.Dropdown(label="Split after word", choices=[], interactive=True)
                split = gr.Button("Split sentence", size="sm", scale=0)
                merge = gr.Button("Merge with next", size="sm", scale=0)
            focus.change(_word_choices, [plan, focus], after, queue=False, show_progress="hidden", api_name=False)
        with gr.Row():
            seed = gr.Number(label="Seed for new takes", value=42, minimum=0, maximum=2147483647, precision=0)
            skip = gr.Checkbox(value=True, label="Skip silence in references")
            match = gr.Checkbox(value=True, label="Match original level")
            stereo = gr.Checkbox(value=True, label="Keep quiet stereo ambience")
        gr.Markdown("Generate fills missing takes and reuses matching ones. A short line can share a take "
                    "with a nearby line from the same speaker. Regenerating a sentence replaces its whole take.")
        with gr.Row():
            generate = gr.Button("Generate selected dialogue", elem_id="dub-generate")
            redo = gr.Button("Regenerate chosen sentence", elem_id="dub-redo")
        choice = gr.Dropdown(label="Review generated take", choices=[], interactive=True, elem_id="dub-takes")
        detail = gr.Markdown()
        with gr.Row():
            original = gr.Video(label="Original scene", interactive=False)
            preview = gr.Video(label="Dubbed scene", interactive=False)
        with gr.Row():
            raw = gr.Audio(label="Raw speech", interactive=False, format=None)
            mixed = gr.Audio(label="Fitted take", interactive=False, format=None)
        export = gr.Button("Export selected dialogue to MP4")
    structure = [plan, version, table, focus]
    players = [detail, original, preview, raw, mixed]
    results = [takes, report, choice, *players, download]
    all_outputs = [*structure, *results, player, analysis, editor]
    choice.input(_review, [takes, choice], players, show_progress="hidden", api_name=False)
    recognized = gr.State()
    settings = [recognizer, size, language, detect, count, reuse, backend]

    @_errors
    def recognize(progress=gr.Progress(), *args):
        return analyze(*args, progress=progress), gr.skip()

    @_errors
    def on_upload(progress=gr.Progress(), *args):
        return _analyze_upload(*args, progress=progress), gr.skip()

    reset = source.change(_clear, outputs=all_outputs, queue=False, show_progress="hidden", api_name=False)
    upload_inputs = [source, mode, automatic, plan, *settings]
    for trigger, handler, inputs in ((reset.success, on_upload, upload_inputs), (mode.input, on_upload, upload_inputs),
                                     (run.click, recognize, [source, *settings])):
        job = trigger(handler, inputs, [recognized, analysis], show_progress_on=[analysis], api_name=False,
                      concurrency_id="video-editor", concurrency_limit=1, trigger_mode="always_last")
        # The queued callback emits the State.change event that builds the speaker cards.
        job.success(_publish_analysis, [recognized, source], all_outputs,
                    api_name=False, show_progress="hidden")
    return {"dub.auto": automatic, "dub.asr": recognizer, "dub.whisper": size, "dub.language": language, "dub.reuse": reuse,
            "dub.detect": detect, "dub.count": count, "dub.backend": backend, "dub.skip": skip,
            "dub.match": match, "dub.stereo": stereo, "dub.seed": seed, "dub.backup": backup}
