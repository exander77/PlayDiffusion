import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from uuid import uuid4

import gradio as gr
from openai import OpenAI

from playdiffusion import PlayDiffusion, InpaintInput, TTSInput, RVCInput
from playdiffusion.asr_cache import is_cacheable_transcript, lookup_asr, store_asr
from playdiffusion.audio_format import sample_dtype, wav_subtype
from playdiffusion.local_asr import has_repetition_loop, transcribe_local
from playdiffusion.qwen_asr_backend import QWEN_BACKEND, transcribe_qwen
import whisper_timestamped as whisper

inpainter = None
_inpainter_lock = Lock()
_edit_order_lock = Lock()


def get_inpainter():
    global inpainter
    with _inpainter_lock:
        if inpainter is None:
            inpainter = PlayDiffusion()
        return inpainter

def run_asr(audio, backend_choice="Local Whisper", local_model="tiny", api_key=""):
    if audio is None:
        raise gr.Error("Please upload or record an audio file before running ASR.")
    if backend_choice == "OpenAI Whisper API":
        if not api_key or not api_key.strip():
            raise gr.Error("OpenAI API key is required and cannot be empty.")
        try:
            whisper_client = OpenAI(api_key=api_key.strip())
            with open(audio, "rb") as audio_file:
                transcript = whisper_client.audio.transcriptions.create(
                    file=audio_file,
                    model="whisper-1",
                    response_format="verbose_json",
                    timestamp_granularities=["word"]
                )
            word_times = [{
                "word": word.word,
                "start": word.start,
                "end": word.end
            } for word in transcript.words]
            transcript_text = transcript.text
        except Exception as e:
            raise gr.Error(f"Failed to call OpenAI Whisper API: {e}")
    elif backend_choice == QWEN_BACKEND:
        try:
            transcript_text, word_times = transcribe_qwen(audio)
        except Exception as error:
            raise gr.Error(f"Qwen transcription or word alignment failed: {error}") from error
        if not transcript_text.strip():
            gr.Warning("Qwen found no speech in this recording.")
            return "", "", []
        if not is_cacheable_transcript(QWEN_BACKEND, transcript_text, word_times):
            raise gr.Error("Qwen returned a repeated passage or unusable word timings. Try Local Whisper for this recording.")
    elif backend_choice == "Local Whisper":
        transcript_text, word_times = transcribe_local(whisper, audio, local_model)
        if has_repetition_loop(transcript_text, word_times):
            gr.Warning("Whisper returned a long repeated passage. Review it against the audio or try "
                       "another local model. Skipped saving this result to the ASR cache.")
            return transcript_text, transcript_text, word_times
    else:
        raise gr.Error(f"Unknown ASR backend: {backend_choice}")
    store_asr(audio, backend_choice, local_model, transcript_text, word_times)
    return transcript_text, transcript_text, word_times


def cache_offer(audio, backend_choice, local_model):
    found = audio is not None and lookup_asr(audio, backend_choice, local_model) is not None
    return gr.update(visible=found)


def use_cached_asr(audio, backend_choice, local_model):
    cached = lookup_asr(audio, backend_choice, local_model) if audio else None
    if cached is None:
        raise gr.Error("No cached transcript matches this recording and ASR model.")
    text, word_times = cached
    return text, text, word_times


def repair_word_choices(audio, transcript, word_times):
    if not audio or not transcript or not word_times:
        return []
    words = transcript.split()
    if len(words) != len(word_times):
        return []
    # Bind choices to this upload and alignment. A previous selection may
    # still be in the browser while an updated ASR result is in flight.
    key = hashlib.sha256(json.dumps([str(audio), transcript, word_times], sort_keys=True).encode()).hexdigest()[:16]
    choices = []
    for index, (word, entry) in enumerate(zip(words, word_times)):
        start = entry.get("start") if isinstance(entry, dict) else None
        if not isinstance(start, (int, float)) or not math.isfinite(start) or start < 0:
            return []
        minutes, seconds = divmod(round(start, 2), 60)
        choices.append((f"{word} · {int(minutes)}:{seconds:05.2f} · word {index + 1}", f"{key}:{index}"))
    return choices


def update_repair_choices(audio, transcript, times, previous_alignment):
    choices = repair_word_choices(audio, transcript, times)
    alignment = choices[0][1].partition(":")[0] if choices else None
    row = gr.update(visible=bool(audio and transcript))
    if alignment == previous_alignment:
        return row, gr.skip(), gr.skip(), gr.skip()
    return (row, gr.update(choices=choices, value=None, interactive=bool(choices)),
            gr.update(choices=choices, value=None, interactive=False), alignment)


def selected_repair_range(audio, transcript, times, first_word, last_word):
    choices = [value for _, value in repair_word_choices(audio, transcript, times)]
    if not choices:
        raise gr.Error("Run ASR or load a cached transcript with a timestamp for each word.")
    if first_word is None:
        raise gr.Error("Choose the first word to regenerate or change the desired output text.")
    if first_word not in choices or (last_word is not None and last_word not in choices):
        raise gr.Error("The word selection belongs to a previous transcription. Select the words again.")
    start = choices.index(first_word)
    last = start if last_word is None else choices.index(last_word)
    if last < start:
        raise gr.Error("The last word must be at or after the first word.")
    return start, last + 1


def accept_edit_revision(edit_order, revision, *, clear=False):
    # Each browser supplies the same revision for a selection change and an
    # immediate Run click. Their callbacks may arrive in either order.
    if edit_order is None or not revision:
        return True
    with _edit_order_lock:
        if revision < edit_order["latest"] or (clear and revision == edit_order["latest"]):
            return False
        edit_order["latest"] = revision
        edit_order["review_id"] = None
        return True


def clear_edit_result(revision, edit_order):
    if not accept_edit_revision(edit_order, revision, clear=True):
        return gr.skip()
    return (None, None, "", gr.update(choices=[], value=None, visible=False),
            *(gr.update(value=None, visible=False) for _ in range(3)))


def is_current_edit(edit_order, revision):
    return edit_order is None or not revision or revision == edit_order["latest"]


def run_inpainter(input_text, output_text, word_times, audio, num_steps, init_temp, init_diversity,
                  guidance, rescale, topk, use_manual_ratio, audio_token_syllable_ratio,
                  local_edit=True, audio_diagnostics=False, preserve_neighbor_words=True,
                  inpaint_backend="playdiffusion", first_word=None, last_word=None, f5_steps=32,
                  revision=0, edit_order=None, keep_video_sync=True):
    import soundfile as sf

    if not accept_edit_revision(edit_order, revision):
        return gr.skip()
    if inpaint_backend == "f5-tts":
        if not audio or not input_text or not word_times:
            raise gr.Error("Upload audio and run ASR or load a cached transcript with word times before using F5-TTS.")
        if not output_text or not output_text.strip():
            raise gr.Error("Enter the desired output text before using F5-TTS.")
    repair_range = None
    same_text = input_text and input_text.split() == (output_text or "").split()
    if first_word is not None or last_word is not None or (same_text and inpaint_backend == "f5-tts"):
        repair_range = selected_repair_range(audio, input_text, word_times, first_word, last_word)
    elif same_text:
        gr.Info("The transcript is unchanged. Choose a first word to regenerate its pronunciation.")
    common = dict(input_text=input_text, output_text=output_text, input_word_times=word_times, audio=audio,
                  preserve_neighbor_words=preserve_neighbor_words, inpaint_backend=inpaint_backend,
                  regenerate_word_range=repair_range)
    if inpaint_backend == "f5-tts":
        from playdiffusion.local_inpaint import inpaint_f5_with_spans

        try:
            result, spans = inpaint_f5_with_spans(InpaintInput(
                **common, num_steps=f5_steps, audio_diagnostics=audio_diagnostics,
            ))
        except (ValueError, RuntimeError, OSError, ImportError) as error:
            raise gr.Error(f"F5-TTS could not render this edit: {error}") from error
    elif inpaint_backend == "playdiffusion":
        try:
            result, spans = get_inpainter().inpaint_with_spans(InpaintInput(
                **common, num_steps=num_steps, init_temp=init_temp, init_diversity=init_diversity,
                guidance=guidance, rescale=rescale, topk=topk,
                audio_token_syllable_ratio=audio_token_syllable_ratio if use_manual_ratio else None,
                local_edit=local_edit, allow_full_fallback=False, audio_diagnostics=local_edit and audio_diagnostics,
                keep_video_sync=local_edit and keep_video_sync,
            ))
        except ValueError as error:
            raise gr.Error(f"PlayDiffusion could not render this edit: {error}") from error
    else:
        raise gr.Error(f"Unknown inpainting model: {inpaint_backend}")
    ranges = [(s.input_start, s.input_end, s.output_start, s.output_end) for s in spans]
    review_id = uuid4().hex
    choices = [
        (f"{i + 1} · Input {a:.2f}–{b:.2f} s · Output {c:.2f}–{d:.2f} s", f"{review_id}:{i}")
        for i, (a, b, c, d) in enumerate(ranges)
    ]
    source_info = sf.info(audio)
    rate, samples = result
    local = inpaint_backend == "f5-tts" or local_edit
    subtype = wav_subtype(source_info.subtype) if local else "PCM_16"
    rendered_path = cache_wav("edited.wav", samples, rate, subtype)
    review = (ranges, rendered_path)
    if not is_current_edit(edit_order, revision):
        return gr.skip()
    files = [save_edited_sample(rendered_path, interval[2:], index) for index, interval in enumerate(ranges)]
    previews = preview_edit(0 if ranges else None, review, audio)
    if edit_order is not None:
        with _edit_order_lock:
            if not is_current_edit(edit_order, revision):
                return gr.skip()
            edit_order["review_id"] = review_id
    return (rendered_path, review, waveform_highlights(ranges, source_info.duration, len(samples) / rate),
            gr.update(choices=choices, value=choices[0][1] if choices else None, visible=bool(choices)), *previews,
            gr.update(value=files or None, visible=bool(files)))


def waveform_highlights(ranges, input_duration, output_duration):
    # Times refer to the full input/output files; WaveSurfer can display only a
    # small, scrolled section of either file at a time.
    # Identical edits can have the same ranges and output file on a fresh run.
    data = {"run": uuid4().hex, "ranges": ranges, "durations": [input_duration, output_duration]}
    return f"<span hidden data-wave-marks='{json.dumps(data, allow_nan=False)}'></span>"


def compare_words(source, target):
    from html import escape
    import jiwer

    if not source or source == target:
        return ""
    diff = jiwer.process_words(source, target or "")
    rows = []
    for change in diff.alignments[0]:
        if change.type == "equal":
            continue
        before = escape(" ".join(diff.references[0][change.ref_start_idx:change.ref_end_idx]))
        after = escape(" ".join(diff.hypotheses[0][change.hyp_start_idx:change.hyp_end_idx]))
        original = f'<del style="background:rgba(227,139,34,.24)">{before}</del>' if before else "—"
        replacement = f'<ins style="background:rgba(47,150,114,.24)">{after}</ins>' if after else "—"
        rows.append(f"<tr><td>{original}</td><td>{replacement}</td></tr>")
    if not rows:
        return ""
    heading = '<thead><tr><th>Original words</th><th>Replacement words</th></tr></thead>'
    return f'<table aria-label="Changed words">{heading}<tbody>{"".join(rows)}</tbody></table>'


def cache_wav(name, samples, rate, subtype):
    import soundfile as sf
    from gradio.processing_utils import save_file_to_cache
    from gradio.utils import get_upload_folder

    with TemporaryDirectory() as directory:
        path = Path(directory) / name
        sf.write(path, samples, rate, subtype=subtype)
        return save_file_to_cache(str(path), cache_dir=get_upload_folder())


def cache_excerpt(path, interval, context, name):
    import soundfile as sf

    start, end = interval
    with sf.SoundFile(path) as sound:
        first = min(len(sound), max(0, round((start - context) * sound.samplerate)))
        last = max(first, min(len(sound), round((end + context) * sound.samplerate)))
        sound.seek(first)
        subtype = wav_subtype(sound.subtype)
        samples = sound.read(last - first, dtype=sample_dtype(subtype))
        return cache_wav(name, samples, sound.samplerate, subtype)


def save_edited_sample(output, interval, index):
    start, end = interval
    name = f"edited-region-{index + 1:02d}-{start:.3f}s-{end:.3f}s.wav"
    return cache_excerpt(output, interval, 3.0, name)


def preview_edit(index, review, source, revision=0, edit_order=None, selection_event=0):
    if not is_current_edit(edit_order, revision):
        return gr.skip()
    review_id = edit_order.get("review_id") if edit_order is not None else None
    if isinstance(index, str):
        review_id, _, number = index.partition(":")
        if not number.isdecimal() or (edit_order is not None and review_id != edit_order.get("review_id")):
            return gr.skip()
        index = int(number)
    if selection_event and edit_order is not None:
        with _edit_order_lock:
            if selection_event < edit_order.get("last_selection", 0):
                return gr.skip()
            edit_order["last_selection"] = selection_event
    if index is None or not source or not review or not (0 <= index < len(review[0])):
        return gr.update(value=None, visible=False), gr.update(value=None, visible=False)
    ranges, output = review
    previews = []
    for label, path, interval in (("original", source, ranges[index][:2]), ("edited", output, ranges[index][2:])):
        # Include the seams and a little surrounding speech for A/B listening.
        preview = cache_excerpt(path, interval, 0.25, f"{label}-preview.wav")
        previews.append(gr.update(value=preview, visible=True))
    if not is_current_edit(edit_order, revision):
        return gr.skip()
    if edit_order is not None and (edit_order.get("review_id") != review_id or
                                   (selection_event and edit_order.get("last_selection") != selection_event)):
        return gr.skip()
    return tuple(previews)

def run_inpainter_tts(input_text, voice_audio, num_steps, init_temp, init_diversity, guidance, rescale, topk, use_manual_ratio, audio_token_syllable_ratio):
    if not use_manual_ratio:
        audio_token_syllable_ratio = None
    return get_inpainter().tts(TTSInput(output_text=input_text, voice=voice_audio, num_steps=num_steps, init_temp=init_temp,
                                  init_diversity=init_diversity, guidance=guidance, rescale=rescale, topk=topk,
                                  audio_token_syllable_ratio=audio_token_syllable_ratio))

def toggle_ratio_input(use_manual):
    return gr.update(visible=use_manual, interactive=use_manual)

def create_advanced_options_accordion():
    with gr.Accordion("Advanced options", open=False):
        num_steps_slider = gr.Slider(1, 100, 30, step=1, label="number of sampling steps codebook")
        init_temp_slider = gr.Slider(0.5, 10, 1, step=0.1, label="Initial temperature")
        init_diversity_slider = gr.Slider(0, 10, 1, step=0.1, label="Initial diversity")
        guidance_slider = gr.Slider(0, 10, 0.5, step=0.1, label="guidance")
        rescale_slider = gr.Slider(0, 1, 0.7, step=0.1, label="guidance rescale factor")
        topk_slider = gr.Slider(1, 10000, 25, step=1, label="sampling from top-k logits")

        gr.Markdown("#### Audio Token Syllable Ratio")
        gr.Markdown("*Automatic calculation (recommended) provides the best results in most cases.*")
        use_manual_ratio = gr.Checkbox(label="Use manual audio token syllable ratio", value=False)
        audio_token_syllable_ratio = gr.Number(
            label="Audio token syllable ratio (manual)",
            value=12.5, precision=2, minimum=5.0, maximum=25.0,
            visible=False, interactive=False
        )
        use_manual_ratio.change(
            toggle_ratio_input,
            inputs=[use_manual_ratio],
            outputs=[audio_token_syllable_ratio]
        )

    return (num_steps_slider, init_temp_slider, init_diversity_slider,
            guidance_slider, rescale_slider, topk_slider,
            use_manual_ratio, audio_token_syllable_ratio)


def speech_rvc(rvc_source_speech, rvc_target_voice):
    return get_inpainter().rvc(RVCInput(source_speech=rvc_source_speech, target_voice=rvc_target_voice))



def remember_settings(demo, modes, settings):
    fields = []
    for name, component in settings.items():
        field = {"name": name, "initial": component.value}
        if isinstance(component, (gr.Radio, gr.Dropdown)):
            field["choices"] = [value for _, value in component.choices]
        elif isinstance(component, (gr.Slider, gr.Number)):
            field.update(minimum=component.minimum, maximum=component.maximum)
        fields.append(field)
        event = component.select if isinstance(component, gr.Checkbox) else component.input
        event(None, inputs=component, js=f"(value) => window.playDiffusionPreferences.save({json.dumps(name)}, value)",
              queue=False, api_name=False)
    modes.change(None, js="() => window.playDiffusionPreferences.saveMode()", queue=False, api_name=False)
    demo.load(None, outputs=[modes, *settings.values()],
              js=f"() => window.playDiffusionPreferences.restore({json.dumps(fields)})",
              queue=False, api_name=False)


def build_modes(demo):
    with gr.Tabs(selected="inpaint") as modes:
        with gr.Tab("Inpaint", id="inpaint", elem_id="inpaint"):
            gr.Markdown("### Upload an audio file and run ASR to get the text.")
            gr.Markdown("### Edit the desired output text. You can also select a word or phrase to regenerate.")
            gr.Markdown("### Run the inpainter to generate the modified audio.")
            gr.Markdown("### Note: The model and demo are currently targeted for English.")

            with gr.Row():
                asr_backend = gr.Radio(
                    ["Local Whisper", QWEN_BACKEND, "OpenAI Whisper API"], value="Local Whisper", label="ASR Backend"
                )

                openai_api_key = gr.Textbox(
                    label="OpenAI API Key",
                    type="password",
                    placeholder="Enter your OpenAI API key here",
                    visible=False
                )

                whisper_model = gr.Dropdown(
                    ["tiny", "base", "small", "medium", "large", "turbo"],
                    value="tiny",
                    label="Local Whisper Model",
                    interactive=True
                )

            with gr.Row():
                audio_input = gr.Audio(label="Upload audio to be modified", sources=["upload", "microphone"],
                                       type="filepath", format=None, elem_id="edit-input-audio")

            with gr.Row():
                asr_submit = gr.Button("Run ASR")
                cached_asr = gr.Button("Use cached transcript", visible=False)

            with gr.Row():
                with gr.Column():
                    text_input = gr.Textbox(label="Input text from ASR", interactive=False)
                    text_output = gr.Textbox(label="Desired output text")
                    changed_words = gr.HTML()
                with gr.Column():
                    word_times = gr.JSON(label="Word times from ASR")

            inpaint_backend = gr.Radio(
                [("PlayDiffusion", "playdiffusion"), ("F5-TTS", "f5-tts")],
                label="Inpainting model", value="playdiffusion",
            )
            repair_alignment = gr.State(None)
            with gr.Row(visible=False) as repair_options:
                first_word = gr.Dropdown(label="First word to regenerate", choices=[], value=None,
                                         interactive=False, info="Regenerate this occurrence along with any edits in the desired text.")
                last_word = gr.Dropdown(label="Last word to regenerate", choices=[], value=None,
                                        interactive=False, info="For a phrase, choose its last word. Leave empty for a single word.")
                clear_words = gr.Button("Clear word selection", size="sm", scale=0, visible=False)
            with gr.Group() as playdiffusion_options:
                inpaint_advanced_options = create_advanced_options_accordion()
            with gr.Group(visible=False) as f5_options:
                with gr.Accordion("F5-TTS options", open=False):
                    f5_steps = gr.Slider(1, 100, value=32, step=1, label="Sampling steps")

            with gr.Row():
                local_edit = gr.Checkbox(label="Edit only near changed words", value=True,
                                         info="Uncheck to resynthesize the full recording.")
                keep_video_sync = gr.Checkbox(label="Keep video sync", value=True,
                                              info="Fit each edit to its original duration so later speech stays in sync. Overrides the manual syllable ratio.")
                preserve_neighbors = gr.Checkbox(label="Preserve neighboring words", value=True,
                                                 info="Keep words around the edited word or phrase. Uncheck to let the model regenerate nearby words too.")
                audio_diagnostics = gr.Checkbox(
                    label="Save edit diagnostics", value=False,
                    info="Save local edit excerpts, text, timings, and audio levels on the server.",
                )
                inpainter_submit = gr.Button("Run Inpainter")

            with gr.Row():
                audio_output = gr.Audio(label="Output audio", type="filepath", format=None, elem_id="edit-output-audio",
                                        interactive=False)

            edit_review = gr.State(None)
            edit_order = gr.State({"latest": 0})
            edit_revision = gr.Number(value=0, precision=0, visible=False)
            edit_marks = gr.HTML(elem_id="edit-wave-marks")
            selection_event = gr.Number(value=0, precision=0, visible=False)
            with gr.Row():
                edit_selector = gr.Dropdown(label="Listen to an edited region", choices=[], visible=False,
                                            interactive=True)
                region_downloads = gr.File(file_count="multiple", label="Download edited regions (WAV)",
                                           interactive=False, visible=False)
            with gr.Row():
                input_preview = gr.Audio(label="Original excerpt", type="filepath", format=None, interactive=False, visible=False)
                output_preview = gr.Audio(label="Edited excerpt", type="filepath", format=None, interactive=False, visible=False)
            edit_outputs = [audio_output, edit_review, edit_marks, edit_selector, input_preview, output_preview, region_downloads]

            # Show/hide OpenAI key or local model selection
            def toggle_asr_inputs(backend_choice):
                return {
                    openai_api_key: gr.update(visible=(backend_choice == "OpenAI Whisper API"),interactive=(backend_choice == "OpenAI Whisper API")),
                    whisper_model: gr.update(visible=(backend_choice == "Local Whisper"),interactive=(backend_choice == "Local Whisper")),
                }

            asr_selection = [audio_input, asr_backend, whisper_model]
            transcript_outputs = [text_input, text_output, word_times]
            cached_event = cached_asr.click(
                use_cached_asr, inputs=asr_selection, outputs=transcript_outputs,
            )
            asr_event = asr_submit.click(
                run_asr,
                inputs=[audio_input, asr_backend, whisper_model,openai_api_key],
                outputs=transcript_outputs,
            )
            asr_event.success(
                cache_offer, inputs=asr_selection, outputs=cached_asr,
                show_progress="hidden", api_name=False,
            )
            gr.on(
                triggers=[audio_input.change, asr_backend.change, whisper_model.change],
                fn=cache_offer, inputs=asr_selection, outputs=cached_asr,
                trigger_mode="always_last", show_progress="hidden", api_name=False,
                cancels=[asr_event, cached_event],
            )
            audio_input.change(
                lambda: ("", "", None), inputs=[], outputs=transcript_outputs,
                queue=False, api_name=False,
            )
            gr.on([local_edit.change, inpaint_backend.change, first_word.change], None,
                  inputs=[inpaint_backend, local_edit, audio_diagnostics, first_word],
                  outputs=[playdiffusion_options, f5_options, local_edit, audio_diagnostics, preserve_neighbors, keep_video_sync],
                  js="""(model, local, current, firstWord) => window.playDiffusionPreferences.inpaintControls(model, local, current, firstWord)""",
                  queue=False, api_name=False)
            gr.on([text_input.change, word_times.change, audio_input.change],
                  update_repair_choices, inputs=[audio_input, text_input, word_times, repair_alignment],
                  outputs=[repair_options, first_word, last_word, repair_alignment],
                  trigger_mode="always_last", show_progress="hidden", api_name=False)
            first_word.change(None, inputs=first_word, outputs=[last_word, clear_words],
                              js="""first => [first == null ? {__type__: "update", interactive: false, value: null}
                                                            : {__type__: "update", interactive: true},
                                              {__type__: "update", visible: first != null}]""",
                              queue=False, api_name=False)
            clear_words.click(None, outputs=[first_word, last_word], js="() => [null, null]", queue=False, api_name=False)
            render_inputs = [text_input, text_output, word_times, audio_input, *inpaint_advanced_options,
                             local_edit, audio_diagnostics, preserve_neighbors, inpaint_backend, first_word, last_word, f5_steps]
            form_inputs = [*render_inputs, keep_video_sync]
            # Gradio appends the current output values to the JS arguments.
            # Only the actual inputs identify a particular edit.
            gr.on([component.change for component in form_inputs], None, inputs=form_inputs, outputs=edit_revision,
                  js=f"(...args) => [window.playDiffusionPreferences.editRevision(args.slice(0, {len(form_inputs)}))]",
                  queue=False, api_name=False)
            edit_revision.change(clear_edit_result, inputs=[edit_revision, edit_order], outputs=edit_outputs,
                                 queue=False, show_progress="hidden", api_name=False)
            inpainter_submit.click(run_inpainter, inputs=[*render_inputs, edit_revision, edit_order, keep_video_sync],
                                   outputs=edit_outputs,
                                   js=f"(...args) => window.playDiffusionPreferences.renderRequest(args, {len(render_inputs)})")
            inpainter_submit.click(None, outputs=region_downloads, js='() => [{__type__: "update", value: null, visible: false}]',
                                   queue=False, api_name=False)
            edit_selector.input(preview_edit, inputs=[edit_selector, edit_review, audio_input, edit_revision, edit_order, selection_event],
                                outputs=[input_preview, output_preview], trigger_mode="multiple", concurrency_limit=None,
                                js="""(index, review, source, revision) => {
                                    window.playDiffusionSelection = (window.playDiffusionSelection || 0) + 1;
                                    return [index, null, source, revision, null, window.playDiffusionSelection];
                                }""")

            gr.on([text_input.change, text_output.change], compare_words, [text_input, text_output],
                  changed_words, show_progress="hidden")

            asr_backend.change(
                toggle_asr_inputs,
                inputs=[asr_backend],
                outputs=[openai_api_key,whisper_model]
            )

        with gr.Tab("Text to Speech", id="tts", elem_id="tts"):
            gr.Markdown("### Text to Speech")
            tts_advanced_options = create_advanced_options_accordion()

            tts_text = gr.Textbox(label="TTS Input", placeholder="Enter text to convert to speech", lines=2)
            tts_voice =  gr.Audio(label="Voice to use for TTS",
                sources=["upload", "microphone"], type="filepath",
            )
            tts_submit = gr.Button("Convert to Speech")
            tts_output = gr.Audio(label="Generated Speech")

            tts_submit.click(
                run_inpainter_tts,
                inputs=[tts_text, tts_voice] + list(tts_advanced_options),
                outputs=[tts_output]
            )

        with gr.Tab("Voice Conversion", id="rvc", elem_id="rvc"):
            gr.Markdown("### Real Time Voice Conversion (works best for english)")
            rvc_source_speech =  gr.Audio(label="Source Conversion Speech",
                sources=["upload", "microphone"], type="filepath",
            )
            rvc_target_voice =  gr.Audio(label="Target Voice",
                sources=["upload", "microphone"], type="filepath",
            )
            rvc_submit = gr.Button("Real time Voice Conversion")
            rvc_output = gr.Audio(label="Converted Speech")

            rvc_submit.click(
                speech_rvc,
                inputs=[rvc_source_speech, rvc_target_voice],
                outputs=[rvc_output]
            )

    settings = {"asr_backend": asr_backend, "whisper_model": whisper_model,
                "inpaint_backend": inpaint_backend, "f5.steps": f5_steps,
                "local_edit": local_edit, "audio_diagnostics": audio_diagnostics,
                "preserve_neighbor_words": preserve_neighbors, "keep_video_sync": keep_video_sync}
    advanced_names = ("steps", "temperature", "diversity", "guidance", "rescale", "topk", "manual_ratio", "ratio")
    for mode, components in (("inpaint", inpaint_advanced_options), ("tts", tts_advanced_options)):
        settings.update((f"{mode}.{name}", component) for name, component in zip(advanced_names, components, strict=True))
    remember_settings(demo, modes, settings)


if __name__ == '__main__':
    scripts = [Path(__file__).with_name(name).read_text(encoding="utf-8")
               for name in ("browser_preferences.js", "waveform_marks.js")]
    startup = "() => {" + "\n".join(f"({script})();" for script in scripts) + "}"
    with gr.Blocks(analytics_enabled=False, title="PlayDiffusion", js=startup) as demo:
        gr.Markdown("## PlayDiffusion")
        build_modes(demo)
    demo.launch(share=os.getenv("GRADIO_SHARE", "True").lower() == "true")
