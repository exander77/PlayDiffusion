import json
import os
from pathlib import Path
from uuid import uuid4

import gradio as gr
from openai import OpenAI

from playdiffusion import PlayDiffusion, InpaintInput, TTSInput, RVCInput
from playdiffusion.asr_cache import lookup_asr, store_asr
from playdiffusion.local_asr import has_repetition_loop, transcribe_local
import whisper_timestamped as whisper

inpainter = PlayDiffusion()

def get_whisper_client(backend_choice,api_key):
    if backend_choice == "OpenAI Whisper API":
        if not api_key or not api_key.strip():
            raise gr.Error("OpenAI API key is required and cannot be empty.")
        else:
            _whisper_client = OpenAI(api_key=api_key.strip())
    else:
        _whisper_client = whisper

    return _whisper_client

def run_asr(audio, backend_choice="Local Whisper", local_model="tiny",api_key=""):
    if audio is None:
        raise gr.Error("Please upload or record an audio file before running ASR.")
    whisper_client = get_whisper_client(backend_choice,api_key)

    if backend_choice == "OpenAI Whisper API":
        try:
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
    else:
        transcript_text, word_times = transcribe_local(whisper_client, audio, local_model)
        if has_repetition_loop(transcript_text, word_times):
            gr.Warning("Whisper returned a long repeated passage. Review it against the audio or try "
                       "another local model. Skipped saving this result to the ASR cache.")
            return transcript_text, transcript_text, word_times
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

def run_inpainter(input_text, output_text, word_times, audio, num_steps, init_temp, init_diversity,
                  guidance, rescale, topk, use_manual_ratio, audio_token_syllable_ratio,
                  local_edit=True, audio_diagnostics=False, preserve_neighbor_words=True):
    import soundfile as sf
    from gradio.processing_utils import save_audio_to_cache
    from gradio.utils import get_upload_folder

    if not use_manual_ratio:
        audio_token_syllable_ratio = None
    result, spans = inpainter.inpaint_with_spans(InpaintInput(
        input_text=input_text, output_text=output_text, input_word_times=word_times, audio=audio,
        num_steps=num_steps, init_temp=init_temp, init_diversity=init_diversity, guidance=guidance,
        rescale=rescale, topk=topk, audio_token_syllable_ratio=audio_token_syllable_ratio,
        local_edit=local_edit, audio_diagnostics=local_edit and audio_diagnostics,
        preserve_neighbor_words=preserve_neighbor_words,
    ))
    ranges = [(s.input_start, s.input_end, s.output_start, s.output_end) for s in spans]
    choices = [
        (f"{i + 1} · Input {a:.2f}–{b:.2f} s · Output {c:.2f}–{d:.2f} s", i)
        for i, (a, b, c, d) in enumerate(ranges)
    ]
    # Share one cached WAV between the player and the server-side excerpt reader.
    rendered_path = save_audio_to_cache(result[1], result[0], format="wav", cache_dir=get_upload_folder())
    return (rendered_path, (ranges, rendered_path), waveform_highlights(ranges, sf.info(audio).duration, len(result[1]) / result[0]),
            gr.update(choices=choices, value=None, visible=bool(choices)),
            gr.update(value=None, visible=False), gr.update(value=None, visible=False))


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


def preview_edit(index, review, source):
    import numpy as np
    import soundfile as sf

    if index is None or not source or not review or not (0 <= index < len(review[0])):
        return gr.update(value=None, visible=False), gr.update(value=None, visible=False)
    ranges, output = review
    previews = []
    for path, (start, end) in zip((source, output), (ranges[index][:2], ranges[index][2:])):
        # Include the seams and a little surrounding speech for A/B listening.
        with sf.SoundFile(path) as sound:
            first = min(len(sound), max(0, round((start - 0.25) * sound.samplerate)))
            last = max(first, min(len(sound), round((end + 0.25) * sound.samplerate)))
            sound.seek(first)
            samples = np.clip(np.rint(sound.read(last - first, dtype="float32") * 32768),
                              -32768, 32767).astype(np.int16)
            previews.append(gr.update(value=(sound.samplerate, samples), visible=True))
    return tuple(previews)

def run_inpainter_tts(input_text, voice_audio, num_steps, init_temp, init_diversity, guidance, rescale, topk, use_manual_ratio, audio_token_syllable_ratio):
    if not use_manual_ratio:
        audio_token_syllable_ratio = None
    return inpainter.tts(TTSInput(output_text=input_text, voice=voice_audio, num_steps=num_steps, init_temp=init_temp,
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
    return inpainter.rvc(RVCInput(source_speech=rvc_source_speech, target_voice=rvc_target_voice))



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
            gr.Markdown("### Then, specify the desired output text.")
            gr.Markdown("### Run the inpainter to generate the modified audio.")
            gr.Markdown("### Note: The model and demo are currently targeted for English.")

            inpaint_advanced_options = create_advanced_options_accordion()

            with gr.Row():
                asr_backend = gr.Radio(
                    ["Local Whisper", "OpenAI Whisper API"], value="Local Whisper", label="ASR Backend"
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
                                       type="filepath", elem_id="edit-input-audio")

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

            with gr.Row():
                local_edit = gr.Checkbox(label="Edit only near changed words", value=True,
                                         info="Uncheck to resynthesize the full recording.")
                preserve_neighbors = gr.Checkbox(label="Preserve neighboring words", value=True,
                                                 info="Use the original surrounding speech as context for single-word replacements.")
                audio_diagnostics = gr.Checkbox(
                    label="Save edit diagnostics", value=False,
                    info="Save local edit excerpts, text, timings, and audio levels on the server.",
                )
                inpainter_submit = gr.Button("Run Inpainter")

            with gr.Row():
                audio_output = gr.Audio(label="Output audio", type="filepath", elem_id="edit-output-audio",
                                        interactive=False)

            edit_review = gr.State(None)
            edit_marks = gr.HTML(elem_id="edit-wave-marks")
            edit_selector = gr.Dropdown(label="Listen to an edited region", choices=[], visible=False,
                                        interactive=True)
            with gr.Row():
                input_preview = gr.Audio(label="Original excerpt", interactive=False, visible=False)
                output_preview = gr.Audio(label="Edited excerpt", interactive=False, visible=False)
            edit_outputs = [audio_output, edit_review, edit_marks, edit_selector, input_preview, output_preview]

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
            local_edit.change(None, inputs=local_edit, outputs=[audio_diagnostics, preserve_neighbors],
                              js="""(enabled, current) => [
                                  window.playDiffusionPreferences.diagnostics(enabled, current),
                                  {__type__: "update", interactive: enabled}
                              ]""",
                              queue=False, api_name=False)
            render_event = inpainter_submit.click(
                run_inpainter,
                inputs=[text_input, text_output, word_times, audio_input, *inpaint_advanced_options,
                        local_edit, audio_diagnostics, preserve_neighbors],
                outputs=edit_outputs)
            preview_event = edit_selector.input(preview_edit, inputs=[edit_selector, edit_review, audio_input],
                                                outputs=[input_preview, output_preview], trigger_mode="always_last")

            gr.on([text_input.change, text_output.change], compare_words, [text_input, text_output],
                  changed_words, show_progress="hidden")

            def clear_edit_result():
                return (None, None, "", gr.update(choices=[], value=None, visible=False),
                        gr.update(value=None, visible=False), gr.update(value=None, visible=False))

            render_inputs = [audio_input, text_input, text_output, word_times, local_edit, preserve_neighbors, *inpaint_advanced_options]
            gr.on([component.change for component in render_inputs], clear_edit_result, outputs=edit_outputs,
                  show_progress="hidden", cancels=[render_event, preview_event], api_name=False)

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
                "local_edit": local_edit, "audio_diagnostics": audio_diagnostics,
                "preserve_neighbor_words": preserve_neighbors}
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
