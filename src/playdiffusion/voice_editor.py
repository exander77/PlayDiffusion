"""Gradio callbacks for reviewing the transcript and assigning target voices."""

from collections import Counter
from html import escape
import json
from pathlib import Path
from uuid import uuid4

import gradio as gr

from . import voice_cast as cast
from . import voice_speakers
from .voice_segments import _timestamp
from .voice_speakers import UNCERTAIN


def _choices(plan):
    return [(f'{plan["labels"][key]} · {line}', key) for key, (line, _) in plan["sentences"].items()]


def read_lines(plan, value):
    """Apply browser edits only to known sentence IDs and server-held speaker references."""
    if not isinstance(value, str):
        return plan, value or []
    if not value and not plan:
        return None, []
    try:
        version, rows = json.loads(value)
        cast.check_cast(plan, version)
        if not isinstance(rows, list) or len(rows) != len(plan["sentences"]):
            raise ValueError
        labels = {}
        selected = []
        speakers = set(plan["speakers"]) | {UNCERTAIN}
        for key, row in zip(plan["sentences"], rows, strict=True):
            speaker, checked = row
            if speaker not in speakers or not isinstance(checked, bool):
                raise ValueError
            labels[key] = speaker
            if checked:
                selected.append(key)
    except (ValueError, TypeError) as error:
        raise ValueError("The speaker assignments changed. Review the current sentences and try again.") from error
    return {**plan, "labels": labels}, selected


def _sentence_table(plan, selected):
    if not plan:
        return "", ""
    selected = set(selected)
    rows, values = [], []
    names = [*plan["speakers"], UNCERTAIN]
    for i, (key, (line, (start, end))) in enumerate(plan["sentences"].items(), 1):
        times, _, text = line.partition(" · ")
        name = plan["labels"][key]
        current = name if name in plan["speakers"] else UNCERTAIN
        values.append([current, key in selected])
        options = "".join(
            f'<option value="{escape(s)}"{" selected" if s == current else ""}'
            f'{" data-convert" if s in plan["targets"] and s not in plan.get("kept", ()) else ""}>{escape(s)}</option>'
            for s in names
        )
        rows.append(
            f'<tr><td><button type="button" class="sentence-play" data-number="{i}" data-start="{start}" '
            f'data-end="{end}" aria-label="Play sentence {i}">▶ Play</button></td>'
            f'<td><small>{escape(times)}</small><div>{escape(text)}</div></td>'
            f'<td><select aria-label="Speaker for sentence {i}">{options}</select></td>'
            f'<td><input type="checkbox" aria-label="Convert sentence {i}"{" checked" if key in selected else ""}></td></tr>'
        )
    table = (f'<div class="sentence-scroll" data-recording="{plan["roster_id"]}" data-version="{plan["version"]}">'
             '<table aria-label="Sentences to convert"><thead><tr><th>Original</th><th>Sentence</th>'
             '<th>Speaker</th><th>Convert</th></tr></thead><tbody>' + "".join(rows) + '</tbody></table></div>'
             '<div role="status" class="sentence-status"></div>')
    return json.dumps([plan["version"], values], ensure_ascii=False, separators=(",", ":")), table


def _controls(plan, selected=(), speaker=None, lines=()):
    choices = _choices(plan) if plan else []
    names = plan["speakers"] if plan else []
    if plan and "roster_id" not in plan:
        plan = {**plan, "roster_id": uuid4().hex}
    roster = (plan["roster_id"], names) if plan else None
    value, table = _sentence_table(plan, selected)
    return (plan, plan["version"] if plan else "", value,
            gr.update(choices=[*names, UNCERTAIN], value=speaker or (names[0] if names else UNCERTAIN)),
            gr.update(choices=choices, value=list(lines)), roster, table)


def empty_transcript():
    return (*_controls(None), "", None, "", gr.update(visible=False))


def detect_cast(index, count):
    try:
        labels = voice_speakers.detect_speakers(index, count)
        plan = cast.new_cast(index, labels)
        speakers = len(plan["speakers"])
        uncertain = sum(label == UNCERTAIN for label in labels.values())
        noun = "speaker" if speakers == 1 else "speakers"
        note = f"Detected **{speakers} {noun}**."
        if uncertain:
            note += f" **{uncertain} of {len(labels)}** lines marked uncertain."
        plan["detection_note"] = note
        return plan
    except ValueError as error:
        raise ValueError(f"Speaker detection failed. {error}") from error
    except Exception as error:
        # A first-time model download or an unsupported audio device should
        # never prevent manual review of an otherwise valid transcript.
        raise ValueError("Speaker detection is unavailable. Check the WeSpeaker model cache "
                         "or add speakers manually.") from error


def transcript_controls(index, status, automatic, count):
    plan = cast.new_cast(index)
    if automatic:
        try:
            plan = detect_cast(index, count)
        except ValueError as error:
            gr.Warning(str(error))
            plan["detection_note"] = "Speaker detection failed. You can retry or assign speakers manually."
    else:
        plan["detection_note"] = "Automatic speaker detection was off when this transcript loaded."
    return (*_controls(plan), index["text"], index["words"], status, gr.update(visible=True))


def edit_cast(action, plan, version, selected, speaker, lines, name, reference, mode, start, end, count):
    try:
        cast.check_cast(plan, version)
        plan, selected = read_lines(plan, selected)
        if action == "detect":
            # A fresh cast must also get new upload controls even for the same recording.
            original = {key: plan[key] for key in ("source", "text", "words", "sentences")}
            return _controls(detect_cast(original, count))
        if action == "add":
            updated = cast.add_speaker(plan, name)
            return _controls(updated, selected, updated["speakers"][-1], lines or ())
        kept = set(plan.get("kept", ()))
        if action == "assign":
            updated, selected = cast.move_lines(plan, selected, lines, speaker)
            if speaker in kept:
                selected = [key for key in selected if key not in lines]
        elif action == "rename":
            updated = cast.rename_speaker(plan, speaker, name)
            renamed = updated["speakers"][plan["speakers"].index(speaker)]
            if speaker in kept:
                kept.remove(speaker)
                kept.add(renamed)
            speaker = renamed
        elif action == "keep":
            updated = {**plan, "version": uuid4().hex}
            selected = [key for key in selected if plan["labels"][key] != speaker]
            kept.add(speaker)
        elif action in ("upload", "convert", "default"):
            if action == "upload":
                previous = plan["targets"].get(speaker)
                if previous == (reference, None) or (not previous and not reference):
                    return gr.skip()
            clear = action == "upload" and not reference
            if action == "convert" and speaker in plan["targets"]:
                reference, interval = plan["targets"][speaker]
                mode = "upload"
                if interval:
                    mode = "source"
                    start, end = interval
            updated, selected = cast.set_speaker_target(
                plan, selected, speaker, not clear, reference, mode, start, end,
            )
            kept.discard(speaker)
        else:
            raise ValueError("Unknown speaker action.")
        pending = () if action == "assign" else (lines or ())
        return _controls({**updated, "kept": sorted(kept)}, selected, speaker, pending)
    except (ValueError, RuntimeError, OSError) as error:
        raise gr.Error(str(error)) from error


def _target_name(target):
    path, interval = target
    if interval:
        return f"Source {interval[0]:.2f}–{interval[1]:.2f} s"
    return Path(path).name


def summary(plan, selected):
    if not plan:
        return ""
    try:
        plan, selected = read_lines(plan, selected)
    except ValueError:
        return gr.skip()
    labels = plan["labels"]
    total = Counter(labels.values())
    checked = Counter(labels[key] for key in set(selected or ()) if key in labels)
    rows = []
    for speaker in dict.fromkeys([*plan["speakers"], *total]):
        target = plan["targets"].get(speaker)
        voice = _target_name(target) if target else ("Default target" if checked[speaker] else "Original voice")
        rows.append(f"<tr><td>{escape(speaker)}</td><td>{escape(voice)}</td>"
                    f"<td>{checked[speaker]}</td><td>{total[speaker] - checked[speaker]}</td></tr>")
    return ('<table aria-label="Speaker assignments"><thead><tr><th>Speaker</th><th>Assigned voice</th>'
            f'<th>Convert</th><th>Keep</th></tr></thead><tbody>{"".join(rows)}</tbody></table>')


def playback_comparison(report):
    """Show the current line's scores without rerunning the speaker encoder."""
    if not report:
        return ""
    number, attempts = report["selected"], report["candidates"]
    first = attempts[0]["target_similarity"]
    best = attempts[number - 1]["target_similarity"]
    original = report.get("original_vs_target")

    def score(value):
        return f"{value:.3f}" if value is not None else "unscored"

    parts = ["Voice similarity to target"]
    if original is not None:
        parts.append(f"Original {score(original)}")
    delta = f" ({best - first:+.3f})" if best is not None and first is not None else ""
    parts.append(f"<strong>Default {score(first)} → Best fit {score(best)}{delta}</strong>")
    parts.append(f"Take {number:d}/{len(attempts)}")
    if report.get("balanced"):
        parts.append("Balanced")
        words = attempts[number - 1].get("word_accuracy")
        if report.get("word_check_used") and words is not None:
            parts.append(f"Word agreement {words:.0%}")
    if report.get("short_clip"):
        parts.append("Short clip")
    return '<p aria-live="polite">' + " · ".join(parts) + "</p>"


def _take_details(report):
    if not report:
        return ""
    number, attempts = report["selected"], report["candidates"]
    chosen = escape(attempts[number - 1]["description"])
    items = []
    for candidate in attempts:
        similarity = candidate["target_similarity"]
        score = f"{similarity:.3f}" if similarity is not None else "unscored"
        count = candidate["level_outlier_windows"]
        metrics = [escape(candidate["description"]), f"Voice {score}",
                   f'{count} large level {"change" if count == 1 else "changes"}']
        if "balanced_score" in candidate:
            metrics.append(f'Rank score {candidate["balanced_score"]:.3f}')
            for key, label, fmt, unit in (
                ("rhythm_similarity", "Rhythm", ".2f", ""),
                ("pitch_error_semitones", "Pitch error", ".1f", " semitones"),
                ("voicing_error_fraction", "Voicing mismatch", ".0%", ""),
                ("spectral_outlier_fraction", "Harsh frames", ".0%", ""),
                ("word_accuracy", "Word agreement", ".0%", ""),
            ):
                if candidate.get(key) is not None:
                    metrics.append(f"{label} {candidate[key]:{fmt}}{unit}")
        items.append(f'<li>{" · ".join(metrics)}</li>')
    return (f'<details><summary>Take {number}/{len(attempts)} · {chosen}</summary>'
            f'<ol>{"".join(items)}</ol></details>')


def similarity_table(lines, results, take_reports):
    """Keep short or unmeasurable lines in transcript order, without inventing scores."""
    rows = []
    paired = any(span in take_reports for span in results)
    balanced = any(take_reports.get(span, {}).get("balanced") for span in results)
    ranking = ('<p>Balanced ranking also checks the delivery and sound. Expand a take for details. '
               'Compare rank scores only within the same line. Word agreement uses local ASR.</p>'
               if balanced else "")
    headers = "<th>Default</th><th>Best fit</th><th>vs. default</th>" if paired else "<th>Converted</th>"
    for (start, end), score in sorted(results.items()):
        line = lines[start, end]
        notes = [f"{_timestamp(start)}–{_timestamp(end)}"]
        if line.preview:
            notes.append("Preview")
        report = take_reports.get((start, end))
        takes = _take_details(report)
        if isinstance(score, str):
            cells = f'<td colspan="{5 if paired else 3}">{escape(score)}</td>'
        else:
            before, after = score["original_vs_target"], score["final_vs_target"]
            if score["short_clip"]:
                notes.append("Short clip")
            if end - start > score["analyzed_seconds"] + .001:
                notes.append(f'First {score["analyzed_seconds"]:g} s')
            cells = f'<td>{before:.3f}</td>'
            if paired:
                # The default and winning files share PCM for single takes and first-take wins.
                first = report["candidates"][0]["target_similarity"] if report and report["selected"] != 1 else after
                cells += f'<td>{first:.3f}</td>' if first is not None else '<td>—</td>'
            cells += f'<td><strong>{after:.3f}</strong></td>'
            if paired:
                cells += f'<td>{after - first:+.3f}</td>' if first is not None else '<td>—</td>'
            cells += f'<td>{after - before:+.3f}</td>'
        rows.append(f'<tr><td><small>{" · ".join(notes)}</small><div>{escape(line.text)}</div>{takes}</td>'
                    f'<td>{escape(line.speaker)}</td>{cells}</tr>')
    return (
        '<h3>Voice similarity to target</h3>'
        '<p>Higher scores mean a closer voice match. Changes are relative to the indicated take. '
        'Scores are less reliable when either clip is under two seconds.</p>'
        f'{ranking}'
        '<div class="similarity-scroll"><table aria-label="Voice similarity to target"><thead><tr>'
        f'<th>Selection</th><th>Speaker</th><th>Original</th>{headers}<th>vs. original</th>'
        f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
        '<small>WeSpeaker cosine similarity ranges from −1 to 1. Listen separately for clarity and naturalness.</small>'
    )


def sentence_reference(plan, first, last=None):
    if not plan:
        raise ValueError("Load a transcript under Selected sentences before choosing a reference sentence.")
    choices = plan["sentences"]
    if not first:
        raise ValueError("Choose the first reference sentence.")
    if first not in choices or (last and last not in choices):
        raise ValueError("Choose reference sentences from the current recording.")
    start = choices[first][1][0]
    end = choices[last or first][1][1]
    if end <= start:
        raise ValueError("The last reference sentence must be at or after the first.")
    return start, end


def reference_picker(plan=None, key=None):
    choices = [(label, ident) for ident, (label, _) in plan["sentences"].items()] if plan else []
    first = gr.Dropdown(label="First sentence", choices=choices, interactive=True,
                        key=(*key, "first") if key else None)
    last = gr.Dropdown(label="Last sentence", choices=choices, interactive=True,
                       info="Leave empty for a single sentence.", key=(*key, "last") if key else None)
    return first, last


def reference_options(plan, first, last):
    # Speaker names and references can change without changing this timeline.
    choices = [(label, ident) for ident, (label, _) in plan["sentences"].items()] if plan else []
    return tuple(gr.update(choices=choices, value=key if plan and key in plan["sentences"] else None)
                 for key in (first, last))


def _speaker_preview(plan, key, backend, skip_silence, preview_reference):
    roster, slot = key
    if not plan or plan.get("roster_id") != roster or slot >= len(plan["speakers"]):
        return gr.skip()
    target = plan["targets"].get(plan["speakers"][slot])
    if not target:
        raise gr.Error("Assign a reference to this speaker first. For the default target, "
                       "use the Listen button at the top of the tab.")
    path, interval = target
    try:
        prepared = preview_reference(plan["source"] if interval else path, interval, backend, skip_silence)
    except (ValueError, RuntimeError, OSError) as error:
        raise gr.Error(str(error)) from error
    return gr.update(value=prepared, visible=True)


def sample_choices(batch):
    choices = []
    for key, voice in batch["voices"].items():
        count = voice["count"]
        lines = "1 line" if count == 1 else f"{count} lines"
        choices.append((f"{voice['name']} · {lines} · {voice['seconds']:.2f} s", key))
    return choices


def sample_path(batch, audio, rows, choice):
    if not batch or (batch["audio"], batch["rows"]) != (audio, rows):
        raise gr.Error("Build voice samples from the current lines first.")
    if not isinstance(choice, str) or choice not in batch["voices"]:
        raise gr.Error("Choose a built voice sample first.")
    return batch["voices"][choice]["raw"]


def sample_picker(batch, key, slot):
    """Offer the same voices for the default and for individual speakers."""
    choices = sample_choices(batch)
    samples_key = (*key, "samples", batch["id"])
    with gr.Row(key=samples_key):
        choice = gr.Dropdown(choices, label="Built voice sample", interactive=True,
                             value=choices[0][1] if len(choices) == 1 else None,
                             key=(*samples_key, "choice"), elem_id=f"speaker-sample-{slot}")
        caption = "Use sample as default" if slot == "default" else "Use sample"
        use = gr.Button(caption, size="sm", scale=0, key=(*samples_key, "apply"), elem_id=f"use-sample-{slot}")
    return choice, use


def default_sample(sample_inputs, reference, mode):
    batch = sample_inputs[0]

    @gr.render(inputs=batch, triggers=[batch.change], show_progress="hidden")
    def render_default(current):
        if current:
            choice, use = sample_picker(current, ("default",), "default")
            use.click(lambda *args: (sample_path(*args), "upload"), [*sample_inputs, choice], [reference, mode],
                      api_name=False)


def speaker_card(plan, slot, person, outputs, defaults, cache_excerpt, backend, skip_silence, preview_reference,
                 sample_inputs, batch):
    """Use a stable key for each speaker slot, independent of their editable name."""
    key = (plan["roster_id"], slot)
    index, version, selection, _, lines = outputs[:5]
    with gr.Row(key=(*key, "row"), elem_classes=["voice-speaker-row"]):
        with gr.Column(key=(*key, "settings")):
            with gr.Row(key=(*key, "identity")):
                name = gr.Textbox(label="Speaker name", value=person, key=(*key, "name"), interactive=True)
                rename = gr.Button("Rename", size="sm", scale=0, key=(*key, "rename"))
            with gr.Row(key=(*key, "actions")):
                convert = gr.Button("Convert all", size="sm", key=(*key, "convert"))
                keep = gr.Button("Keep original", size="sm", key=(*key, "keep"))
                default = gr.Button("Use default", size="sm", key=(*key, "default"))
            if batch:
                # Speaker names and numbering in separate recordings are unrelated.
                choice, sample = sample_picker(batch, key, slot)
            with gr.Accordion("Reference from sentences", open=False, key=(*key, "chooser")):
                first, last = reference_picker(plan, key)
                assign = gr.Button("Use sentences", size="sm", key=(*key, "bind"))
        with gr.Column(key=(*key, "reference")):
            audio = gr.Audio(label="Reference voice", sources=["upload", "microphone"], format=None,
                             type="filepath", interactive=True, key=(*key, "audio"),
                             elem_id=f"speaker-reference-{slot}")
            listen = gr.Button("Listen to prepared reference", size="sm", key=(*key, "listen"))
            prepared = gr.Audio(label="Prepared reference", format=None, interactive=False, visible=False,
                                key=(*key, "prepared"), elem_id=f"speaker-prepared-{slot}")

    def preview(current, model, trim):
        return _speaker_preview(current, key, model, trim, preview_reference)

    # Serialize with uploads and assignment changes so a slow preview cannot
    # repopulate the player after the target or processing settings change.
    listen.click(preview, [index, backend, skip_silence], prepared, api_name=False,
                 concurrency_id="edit-voice-cast", concurrency_limit=1)
    gr.on([audio.change, backend.change, skip_silence.change],
          lambda: gr.update(value=None, visible=False), outputs=prepared,
          api_name=False, show_progress="hidden", concurrency_id="edit-voice-cast", concurrency_limit=1)

    def bind(triggers, action):
        def edit(current, stamp, checked, pending, title, uploaded, shared, mode, start, end, begin, finish,
                 shared_first, shared_last):
            if not current or current.get("roster_id") != key[0]:
                return gr.skip()
            selected_name = current["speakers"][slot]
            reference = uploaded
            if action == "default":
                reference = shared
                begin, finish = shared_first, shared_last
            else:
                mode = "sentences" if action == "sentences" else "upload"
            if mode == "sentences":
                try:
                    start, end = sentence_reference(current, begin, finish)
                except ValueError as error:
                    raise gr.Error(str(error)) from error
                mode = "source"
            result = edit_cast("default" if action == "sentences" else action, current, stamp, checked,
                               selected_name, pending, title, reference, mode, start, end, 0)
            if action in ("default", "sentences"):
                path, interval = result[0]["targets"][selected_name]
                if interval:
                    path = cache_excerpt(current["source"], interval, 0, f"speaker-{slot + 1}-reference.wav")
                return *result, gr.update(value=path)
            return result

        shared, mode, start, end, shared_first, shared_last = defaults
        gr.on(triggers, edit, [index, version, selection, lines, name, audio, shared, mode, start, end,
                               first, last, shared_first, shared_last],
              [*outputs, audio] if action in ("default", "sentences") else outputs,
              api_name=False, show_progress="hidden", concurrency_id="edit-voice-cast", concurrency_limit=1)

    bind([rename.click, name.submit], "rename")
    bind([audio.input], "upload")
    bind([convert.click], "convert")
    bind([keep.click], "keep")
    bind([default.click], "default")
    bind([assign.click], "sentences")

    def apply_sample(current, stamp, checked, pending, *values):
        if not current or current.get("roster_id") != key[0]:
            return gr.skip()
        path = sample_path(*values)
        result = edit_cast("default", current, stamp, checked, current["speakers"][slot],
                           pending, None, path, "upload", None, None, 0)
        return *result, gr.update(value=path)

    if batch:
        sample.click(apply_sample, [index, version, selection, lines, *sample_inputs, choice], [*outputs, audio],
                     concurrency_id="edit-voice-cast", concurrency_limit=1, api_name=False, show_progress="hidden")
