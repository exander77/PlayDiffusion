import hashlib
import inspect
import json
import math
import os
from functools import wraps
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from uuid import uuid4

import gradio as gr
from openai import OpenAI
from starlette.datastructures import Headers
from starlette.middleware import Middleware
from starlette.responses import JSONResponse

from playdiffusion import PlayDiffusion, InpaintInput, TTSInput
from playdiffusion.asr_cache import is_cacheable_transcript, lookup_asr, store_asr
from playdiffusion.audio_diagnostics import new_capture_directory, save_voice_capture
from playdiffusion.audio_format import sample_dtype, wav_subtype
from playdiffusion.edit_spans import preview_edits
from playdiffusion.inpaint_services import WORKERS as INPAINT_WORKERS
from playdiffusion.local_asr import has_repetition_loop, transcribe_local
from playdiffusion.qwen_asr_backend import QWEN_BACKEND, transcribe_qwen
from playdiffusion import tts_workflow as tts
from playdiffusion import inpaint_media, sample_editor, voice_cast, voice_editor, voice_media, voice_similarity
from playdiffusion.voice_reference import prepare_reference
from playdiffusion.voice_service import SERVICES
from playdiffusion.voice_workflow import convert_selection, selected_ranges, sentence_index, time_range
from playdiffusion.voice_cleanup import MODELS as CLEANUP_MODELS
from playdiffusion.word_markup import escape_brackets, parse_brackets, source_ranges
import whisper_timestamped as whisper

inpainter = None
_inpainter_lock = Lock()
_edit_order_lock = Lock()


class PageVersion:
    """Keep a previous Gradio page's numeric event IDs out of the new registry."""

    def __init__(self, app, page):
        self.app, self.page = app, page

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["method"] == "POST":
            # The Python API and other non-UI clients don't send this header.
            page = Headers(scope=scope).get("x-playdiffusion-page")
            if page is not None and page != self.page:
                response = JSONResponse({"error": "PlayDiffusion restarted. Reload the page before continuing."},
                                        status_code=409, headers={"X-PlayDiffusion-Reload": "1"})
                return await response(scope, receive, send)
        return await self.app(scope, receive, send)


def get_inpainter():
    global inpainter
    with _inpainter_lock:
        if inpainter is None:
            inpainter = PlayDiffusion()
        return inpainter


def run_asr(audio, backend_choice="Local Whisper", local_model="tiny", api_key="", progress=gr.Progress()):
    if audio is None:
        raise gr.Error("Please upload or record an audio file before running ASR.")

    def report(fraction, desc):
        progress(.85 * fraction, desc=desc)

    progress(0, desc=f"{backend_choice} · Preparing transcription")
    if backend_choice == "OpenAI Whisper API":
        if not api_key or not api_key.strip():
            raise gr.Error("OpenAI API key is required and cannot be empty.")
        try:
            report(.15, "OpenAI Whisper · Sending audio and waiting for word times")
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
            } for word in (transcript.words or [])]
            transcript_text = transcript.text
        except Exception as e:
            raise gr.Error(f"Failed to call OpenAI Whisper API: {e}")
    elif backend_choice == QWEN_BACKEND:
        try:
            transcript_text, word_times = transcribe_qwen(audio, report)
        except Exception as error:
            raise gr.Error(f"Qwen transcription or word alignment failed: {error}") from error
        if not transcript_text.strip():
            gr.Warning("Qwen found no speech in this recording.")
            return "", "", []
    elif backend_choice == "Local Whisper":
        transcript_text, word_times = transcribe_local(whisper, audio, local_model, report)
        if has_repetition_loop(transcript_text, word_times):
            gr.Warning("Whisper returned a long repeated passage. Review it against the audio or try "
                       "another local model. Skipped saving this result to the ASR cache.")
            return transcript_text, escape_brackets(transcript_text), word_times
    else:
        raise gr.Error(f"Unknown ASR backend: {backend_choice}")
    progress(.88, desc="Checking transcript and word times")
    if not is_cacheable_transcript(backend_choice, transcript_text, word_times, audio_path=audio):
        if backend_choice == QWEN_BACKEND:
            raise gr.Error("Qwen returned a repeated passage or unusable word timings. Try Local Whisper for this recording.")
        if transcript_text.strip():
            gr.Warning(f"{backend_choice} returned unusable word timings. The text is available for review. "
                       "Try another ASR model to enable timed local edits. Skipped caching this result.")
        else:
            gr.Warning(f"{backend_choice} found no speech in this recording.")
        return transcript_text, escape_brackets(transcript_text), []
    progress(.95, desc="Saving transcript and word times to the ASR cache")
    store_asr(audio, backend_choice, local_model, transcript_text, word_times)
    return transcript_text, escape_brackets(transcript_text), word_times


def cache_offer(audio, backend_choice, local_model):
    found = audio is not None and lookup_asr(audio, backend_choice, local_model) is not None
    return gr.update(visible=found)


def use_cached_asr(audio, backend_choice, local_model, progress=gr.Progress()):
    progress(.1, desc="Reading cached transcript and word times")
    cached = lookup_asr(audio, backend_choice, local_model) if audio else None
    if cached is None:
        raise gr.Error("No cached transcript matches this recording and ASR model.")
    text, word_times = cached
    return text, escape_brackets(text), word_times


def publish_asr(staged, audio, backend, model):
    """Never publish a slow transcript onto a different recording or model."""
    if not staged or staged[0] != (audio, backend, model):
        return gr.skip()
    return staged[1]


def bind_asr(button, handler, inputs, outputs, status):
    # Gradio 5 can reset show_progress_on when dynamic speaker cards render.
    # Give the queued job only one visible output and publish results silently.
    # Direct API calls keep their existing arguments and result tuples.
    gr.on([], handler, inputs, outputs)
    staged = gr.State()

    def stage(progress=gr.Progress(), *args):
        result = handler(*args, progress=progress)
        progress(1., desc="Displaying transcript")
        if status not in outputs:
            text, _, times = result
            message = f"Transcript ready · {len(times)} timed words" if times else (
                "Transcript ready without word times." if text.strip() else "No speech found.")
            result = (*result, message)
        return (args[:3], result), gr.skip()

    job = button.click(stage, inputs, [staged, status], show_progress_on=status,
                       api_name=False, concurrency_id=handler.__name__)
    job.success(publish_asr, [staged, *inputs[:3]], outputs if status in outputs else [*outputs, status],
                show_progress="hidden", api_name=False)
    return job


def repair_key(audio, transcript, word_times):
    if not audio or not transcript or not word_times:
        return None
    if len(transcript.split()) != len(word_times):
        return None
    for entry in word_times:
        start = entry.get("start") if isinstance(entry, dict) else None
        if not isinstance(start, (int, float)) or not math.isfinite(start) or start < 0:
            return None
    # Bind choices to this upload and alignment. A previous selection may
    # still be in the browser while an updated ASR result is in flight.
    return hashlib.sha256(json.dumps([str(audio), transcript, word_times], sort_keys=True).encode()).hexdigest()[:16]


def word_timestamp(entry):
    minutes, seconds = divmod(round(entry["start"], 2), 60)
    return f"{int(minutes)}:{seconds:05.2f}"


def repair_word_choices(audio, transcript, word_times):
    key = repair_key(audio, transcript, word_times)
    if not key:
        return []
    choices = []
    for index, (word, entry) in enumerate(zip(transcript.split(), word_times)):
        choices.append((f"{word} · {word_timestamp(entry)} · word {index + 1}", f"{key}:{index}"))
    return choices


def update_repair_choices(audio, transcript, times, previous_alignment):
    choices = repair_word_choices(audio, transcript, times)
    alignment = choices[0][1].partition(":")[0] if choices else None
    row = gr.update(visible=bool(audio and transcript))
    if alignment == previous_alignment:
        return row, gr.skip(), gr.skip(), gr.skip(), gr.skip()
    return (row, gr.update(choices=choices, value=None, interactive=bool(choices)),
            gr.update(choices=choices, value=None, interactive=False), alignment,
            gr.update(choices=[], value=[], visible=False))


def manual_ranges(key, count, first_word, last_word, added):
    if not added and first_word is None and last_word is None:
        return []
    if not key:
        raise ValueError("Run ASR or load a cached transcript with a timestamp for each word.")
    indices = {f"{key}:{i}": i for i in range(count)}
    pairs = []
    for value in added or ():
        if not isinstance(value, str):
            raise ValueError("Select the words again.")
        first, _, last = value.partition("|")
        pairs.append((first, last))
    if first_word is not None or last_word is not None:
        pairs.append((first_word, last_word if last_word is not None else first_word))
    ranges = set()
    for first, last in pairs:
        if not isinstance(first, str) or not isinstance(last, str) or first not in indices or last not in indices:
            raise ValueError("The selection belongs to a previous transcription. Select the words again.")
        if indices[last] < indices[first]:
            raise ValueError("The last word must be at or after the first word.")
        ranges.add((indices[first], indices[last] + 1))
    return sorted(ranges)


def word_numbers(start, stop):
    return f"word {start + 1}" if stop == start + 1 else f"words {start + 1}–{stop}"


def add_repair_selection(audio, transcript, times, first_word, last_word, added):
    if first_word is None:
        raise gr.Error("Choose the first word to regenerate.")
    words = transcript.split()
    key = repair_key(audio, transcript, times)
    try:
        ranges = manual_ranges(key, len(words), first_word, last_word, added)
    except ValueError as error:
        raise gr.Error(str(error)) from error
    choices = []
    for start, stop in ranges:
        phrase = " ".join(words[start:stop])
        if len(phrase) > 65:
            phrase = phrase[:62] + "…"
        label = f"{phrase} · {word_timestamp(times[start])} · {word_numbers(start, stop)}"
        choices.append((label, f"{key}:{start}|{key}:{stop - 1}"))
    return (None, gr.update(value=None, interactive=False),
            gr.update(choices=choices, value=[value for _, value in choices], visible=True))


def clear_repair_selections(target):
    try:
        clean, _ = parse_brackets(target or "")
        desired = escape_brackets(clean)
    except ValueError:
        # Leave unfinished typing intact while clearing the timestamp selectors.
        desired = gr.skip()
    return None, gr.update(value=None, interactive=False), gr.update(choices=[], value=[], visible=False), desired


def prepare_edits(source, target, key, first_word, last_word, added):
    import jiwer

    clean, marked = parse_brackets(target or "")
    words = (source or "").split()
    selections = manual_ranges(key, len(words), first_word, last_word, added)
    if not words:
        if marked:
            raise ValueError("Run ASR or load a cached transcript before selecting words.")
        return clean, [], None
    alignment = jiwer.process_words(" ".join(words), " ".join(clean.split()))
    selections.extend(source_ranges(alignment, marked))
    return clean, sorted(set(selections)), alignment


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
                  revision=0, edit_order=None, keep_video_sync=True, reference_context="both",
                  added_selections=None, video=None):
    import soundfile as sf

    if not accept_edit_revision(edit_order, revision):
        return gr.skip()
    worker = INPAINT_WORKERS.get(inpaint_backend)
    if worker or inpaint_backend == "f5-tts":
        name = worker or "F5-TTS"
        if not audio or not input_text or not word_times:
            raise gr.Error(f"Upload audio and run ASR or load a cached transcript with word times before using {name}.")
        if not output_text or not output_text.strip():
            raise gr.Error(f"Enter the desired output text before using {name}.")
    key = repair_key(audio, input_text, word_times)
    try:
        output_text, selections, _ = prepare_edits(input_text, output_text, key, first_word, last_word, added_selections)
    except ValueError as error:
        raise gr.Error(str(error)) from error
    if selections and not key:
        raise gr.Error("Run ASR or load a cached transcript with a timestamp for each word.")
    if not selections and input_text and input_text.split() == output_text.split():
        message = "The transcript is unchanged. Put [brackets] around words to regenerate or select them by timestamp."
        if worker or inpaint_backend == "f5-tts":
            raise gr.Error(message)
        gr.Info(message)
    common = dict(input_text=input_text, output_text=output_text, input_word_times=word_times, audio=audio,
                  preserve_neighbor_words=preserve_neighbor_words, inpaint_backend=inpaint_backend,
                  regenerate_word_ranges=selections)
    local = inpaint_backend != "playdiffusion" or local_edit
    if local:
        common["reference_context"] = reference_context
    if worker:
        from playdiffusion.local_inpaint import inpaint_local

        try:
            request = InpaintInput(**common, audio_diagnostics=audio_diagnostics,
                                   keep_video_sync=True, allow_full_fallback=False)
            spans = []
            gr.Info(f"Rendering with {worker}. The first edit may download and load model weights.")
            result = inpaint_local(None, request, spans)
        except (ValueError, RuntimeError, OSError, ImportError) as error:
            raise gr.Error(f"{worker} could not render this edit: {error}") from error
    elif inpaint_backend == "f5-tts":
        from playdiffusion.local_inpaint import inpaint_f5_with_spans

        try:
            result, spans = inpaint_f5_with_spans(InpaintInput(
                **common, num_steps=f5_steps, audio_diagnostics=audio_diagnostics,
            ))
        except (ValueError, RuntimeError, OSError, ImportError) as error:
            raise gr.Error(f"F5-TTS could not render this edit: {error}") from error
    elif inpaint_backend == "playdiffusion":
        use_ratio = use_manual_ratio and not (local_edit and keep_video_sync)
        try:
            result, spans = get_inpainter().inpaint_with_spans(InpaintInput(
                **common, num_steps=num_steps, init_temp=init_temp, init_diversity=init_diversity,
                guidance=guidance, rescale=rescale, topk=topk,
                audio_token_syllable_ratio=audio_token_syllable_ratio if use_ratio else None,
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
    subtype = wav_subtype(source_info.subtype) if local else "PCM_16"
    name = edited_filename(audio, inpaint_backend, spans)
    rendered_path = cache_wav(name, samples, rate, subtype)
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
            edit_order["media"] = (audio, video, rendered_path)
    return (rendered_path, review, waveform_highlights(ranges, source_info.duration, len(samples) / rate),
            gr.update(choices=choices, value=choices[0][1] if choices else None, visible=bool(choices)), *previews,
            gr.update(value=files or None, visible=bool(files)))


def waveform_highlights(ranges, input_duration, output_duration):
    # Times refer to the full input/output files; WaveSurfer can display only a
    # small, scrolled section of either file at a time.
    # Identical edits can have the same ranges and output file on a fresh run.
    data = {"run": uuid4().hex, "ranges": ranges, "durations": [input_duration, output_duration]}
    return f"<span hidden data-wave-marks='{json.dumps(data, allow_nan=False)}'></span>"


def compare_words(source, target, key=None, first_word=None, last_word=None, added_selections=None):
    from html import escape

    if not source:
        return ""
    try:
        _, ranges, diff = prepare_edits(source, target, key, first_word, last_word, added_selections)
    except ValueError as error:
        return f'<p role="alert">{escape(str(error))}</p>'
    if not diff:
        return ""
    rows = []
    for change in preview_edits(diff, ranges):
        start, stop = change.ref_start_idx, change.ref_end_idx
        before = escape(" ".join(diff.references[0][start:stop]))
        after = escape(" ".join(diff.hypotheses[0][change.hyp_start_idx:change.hyp_end_idx]))
        if before == after:
            original = before
            replacement = f'<span style="background:rgba(69,139,230,.22)">{after}</span><br><small>Regenerate</small>'
        else:
            original = f'<del style="background:rgba(227,139,34,.24)">{before}</del>' if before else "—"
            replacement = f'<ins style="background:rgba(47,150,114,.24)">{after}</ins>' if after else "—"
        if before:
            original += f"<br><small>{word_numbers(start, stop)}</small>"
        rows.append(f"<tr><td>{original}</td><td>{replacement}</td></tr>")
    if not rows:
        return ""
    heading = '<thead><tr><th>Original words</th><th>Replacement words</th></tr></thead>'
    return f'<table aria-label="Changed words">{heading}<tbody>{"".join(rows)}</tbody></table>'


def edited_filename(audio, backend, spans):
    if spans:
        count = f"-{len(spans)}-regions" if len(spans) > 1 else ""
        suffix = f"-edited-{backend}{count}-{spans[0].output_start:.3f}s-{spans[-1].output_end:.3f}s"
    else:
        suffix = f"-render-{backend}"
    return output_filename(audio, suffix)


def output_filename(audio, suffix):
    from gradio_client.utils import strip_invalid_filename_characters

    # Gradio truncates the stem at 200 bytes. Reserve space for the edit details.
    source = Path(str(audio).replace("\\", "/")).stem
    wav = strip_invalid_filename_characters(source + ".wav", max_bytes=200 - len(suffix.encode()))
    stem = wav.removesuffix(".wav").strip(" .") or "recording"
    return f"{stem}{suffix}.wav"


def load_video_audio(path):
    from gradio.processing_utils import save_file_to_cache
    from gradio.utils import get_upload_folder
    from playdiffusion.video_import import extract_edit_audio

    try:
        with TemporaryDirectory() as work:
            wav = extract_edit_audio(path, Path(work) / output_filename(path, ""))
            return save_file_to_cache(str(wav), cache_dir=get_upload_folder())
    except (ValueError, RuntimeError, OSError) as exc:
        raise gr.Error(str(exc)) from exc


def cache_wav(name, samples, rate, subtype, *, patches=None):
    import soundfile as sf
    from gradio.processing_utils import save_file_to_cache
    from gradio.utils import get_upload_folder

    with TemporaryDirectory() as directory:
        path = Path(directory) / name
        sf.write(path, samples, rate, subtype=subtype)
        if patches:
            with sf.SoundFile(path, "r+") as output:
                for start, pcm in patches.items():
                    output.seek(start)
                    output.write(pcm)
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

def tts_transcript(voice, backend, model, language, progress=gr.Progress()):
    try:
        tts.check_reference(voice, backend)
        return tts.transcribe_reference(voice, whisper, model, language, progress=progress)
    except (ValueError, RuntimeError, OSError, ImportError) as error:
        raise gr.Error(f"Reference transcription failed. {error}") from error


def render_tts(input_text, voice_audio, tts_backend, reference_text, whisper_model, reference_language,
               qwen_language, voice_only, firered_language, xtts_language, mtl_language, f5_steps, speed, duration,
               num_steps, init_temp, init_diversity, guidance, rescale, topk, use_manual_ratio,
               audio_token_syllable_ratio, cosy_mode="Auto", drama_direction="", drama_duration=0, drama_seed=42,
               wangp_second=None, wangp_third=None, wangp_limit=30, wangp_seed=42, territory_confirmed=False):
    if tts_backend == "wangp" and territory_confirmed is not True:
        return gr.skip()
    text = (input_text or "").strip()
    if not text:
        raise gr.Error("Enter the text you want spoken.")
    try:
        tts.check_reference(voice_audio, tts_backend)
        if tts_backend == "playdiffusion":
            request = TTSInput(output_text=text, voice=voice_audio, num_steps=num_steps, init_temp=init_temp,
                               init_diversity=init_diversity, guidance=guidance, rescale=rescale, topk=topk,
                               audio_token_syllable_ratio=audio_token_syllable_ratio if use_manual_ratio else None)
            rate, samples = get_inpainter().tts(request)
            subtype = "PCM_16"
        else:
            transcript = ""
            if tts.needs_transcript(tts_backend, voice_only, cosy_mode):
                transcript = (reference_text or "").strip() or tts_transcript(
                    voice_audio, tts_backend, whisper_model, reference_language, progress=None)
            if tts_backend == "f5-tts":
                from playdiffusion.f5_tts_backend import synthesize_f5

                rate, samples = synthesize_f5(text, voice_audio, transcript, steps=f5_steps,
                                              speed=speed, duration=duration or None)
            else:
                languages = {"qwen-tts": qwen_language, "firered": firered_language,
                             "xtts": xtts_language, "chatterbox-mtl": mtl_language}
                if tts_backend in tts.COSYVOICE_BACKENDS:
                    languages[tts_backend] = cosy_mode
                options = {}
                if tts_backend == "dramabox":
                    options = dict(direction=drama_direction, duration=drama_duration or 0, seed=drama_seed)
                elif tts_backend == "wangp":
                    languages[tts_backend] = "Auto"
                    options = dict(reference_b=wangp_second, reference_c=wangp_third,
                                   duration=wangp_limit, seed=wangp_seed, territory_confirmed=territory_confirmed)
                rate, samples = tts.synthesize_service(tts_backend, text, voice_audio, transcript,
                                                       languages.get(tts_backend, "English"), **options)
            subtype = "FLOAT"
        return cache_wav(output_filename(voice_audio or "speech", f"-tts-{tts_backend}"), samples, rate, subtype)
    except (ValueError, RuntimeError, OSError, ImportError) as error:
        raise gr.Error(f"Speech synthesis failed. {error}") from error

def toggle_ratio_input(use_manual):
    return gr.update(visible=use_manual, interactive=use_manual)


def render_request_js(callback):
    names = json.dumps(list(inspect.signature(callback).parameters))
    return f"(...args) => window.playDiffusionPreferences.renderRequest(args, {names})"


def create_advanced_options_accordion():
    with gr.Accordion("Advanced options", open=False):
        num_steps_slider = gr.Slider(1, 100, 30, step=1, label="number of sampling steps codebook")
        init_temp_slider = gr.Slider(0, 1, 1, step=0.1, label="Initial temperature")
        init_diversity_slider = gr.Slider(0, 1, 1, step=0.1, label="Initial diversity")
        guidance_slider = gr.Slider(0, 1, 0.5, step=0.1, label="guidance")
        rescale_slider = gr.Slider(0, 1, 0.7, step=0.1, label="guidance rescale factor")
        topk_slider = gr.Slider(1, 100, 25, step=1, label="sampling from top-k logits")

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


def tts_controls(backend, voice_only, cosy_mode="Auto"):
    service = tts.SERVICES.get(backend)
    hint = service.hint if service else ""
    if service and backend != "wangp":
        hint += f" Start with `docker compose --profile {backend} up -d --build`."
    transcript = tts.needs_transcript(backend, voice_only, cosy_mode)
    groups = ("playdiffusion", "f5-tts", "qwen-tts", "firered", "xtts", "chatterbox-mtl", "dramabox", "wangp")
    return (*(gr.update(visible=backend == name) for name in groups),
            gr.update(visible=backend in tts.COSYVOICE_BACKENDS),
            gr.update(visible=transcript), gr.update(visible=bool(service), value=hint))


def build_tts_tab(inpaint_audio):
    backend = gr.Radio([(label, name) for name, label in tts.LABELS.items()], label="Speech model",
                       value="playdiffusion", elem_id="tts-model")
    hint = gr.Markdown(visible=False)
    with gr.Row():
        with gr.Column():
            text = gr.Textbox(label="Text to speak", lines=5, placeholder="Enter text to convert to speech",
                              elem_id="tts-text")
            with gr.Group() as native:
                advanced = create_advanced_options_accordion()
            with gr.Group(visible=False) as f5:
                gr.Markdown("English or Mandarin. Use 1–12 seconds of reference speech.")
                steps = gr.Slider(1, 100, value=32, step=1, label="F5 sampling steps")
                speed = gr.Slider(.5, 2, value=1, step=.05, label="Speed")
                duration = gr.Number(label="Target duration (s)", value=0, minimum=0, maximum=30, step=.1,
                                     info="Use 0 for automatic timing or 0.1–30 seconds to override speed.")
            with gr.Group(visible=False) as qwen:
                qwen_language = gr.Dropdown(list(tts.QWEN_LANGUAGES), value="Auto", label="Qwen output language")
                voice_only = gr.Checkbox(label="Use speaker embedding only (skip transcription)", value=False)
            with gr.Group(visible=False) as cosy_options:
                cosy_mode = gr.Radio([("Clone with reference transcript", "Auto"),
                                      ("Cross-lingual · voice only", "Cross-lingual")], value="Auto",
                                     interactive=True, label="CosyVoice synthesis", elem_id="tts-cosy-mode")
            with gr.Group(visible=False, elem_id="tts-drama-options") as drama_options:
                drama_direction = gr.Textbox(label="Voice and delivery", lines=2,
                                             placeholder="A woman speaks quietly, with playful suspicion.",
                                             info="Enter plain dialogue above, or quote the spoken words and put "
                                                  "actions outside the quotes, such as “Hello.” She sighs. “Again?”")
                with gr.Row():
                    drama_duration = gr.Number(label="Target duration (s)", value=0, minimum=0, maximum=45,
                                               info="0 for automatic timing or 1–45 seconds. Timing is approximate.")
                    drama_seed = gr.Number(label="DramaBox seed", value=42, minimum=0, maximum=2147483647,
                                           precision=0, info="Change this to try a different performance.")
            fire_language = gr.Dropdown(list(tts.FIRERED_LANGUAGES), value="English", visible=False,
                                        interactive=True, label="FireRed output language")
            xtts_language = gr.Dropdown(list(tts.XTTS_LANGUAGES), value="English", visible=False,
                                        interactive=True, label="XTTS output language")
            mtl_language = gr.Dropdown(list(tts.CHATTERBOX_LANGUAGES), value="English", visible=False,
                                       interactive=True, label="Chatterbox output language")
        with gr.Column():
            voice = gr.Audio(label="Reference voice · 6–10 seconds of clean speech recommended", type="filepath",
                             sources=["upload", "microphone"], format=None, interactive=True, elem_id="tts-reference")
            with gr.Group(visible=False, elem_id="tts-wangp-options") as wangp_options:
                gr.Markdown("Use the voice above for speaker 1. References are optional, 2–15 seconds each. "
                            "WanGP splits a 15 second budget evenly when needed. For dialogue, use this format.\n\n"
                            "```text\nSpeaker 1:\n[English, softly] Hello.\n\nSpeaker 2:\n[English, surprised] Is that you?\n```")
                wangp_second = gr.Audio(label="Speaker 2 · optional", type="filepath", format=None, interactive=True)
                wangp_third = gr.Audio(label="Speaker 3 · optional", type="filepath", format=None, interactive=True)
                with gr.Row():
                    wangp_limit = gr.Number(label="Audio limit (s)", value=30, minimum=4, maximum=300, precision=0,
                                            info="Maximum total length. Allow at least 4 seconds per turn plus gaps.")
                    wangp_seed = gr.Number(label="WanGP seed", value=42, minimum=0, maximum=2147483647, precision=0)
            territory_confirmed = gr.Checkbox(value=False, visible=False)
            with gr.Accordion("Use a reference from Inpaint", open=False):
                with gr.Row():
                    start = gr.Number(label="Start (s)", value=0, minimum=0)
                    end = gr.Number(label="End (s)", value=0, minimum=0, info="0 uses the rest of the recording.")
                copy = gr.Button("Use Inpaint excerpt")
            with gr.Group(visible=False) as prompt:
                transcript = gr.Textbox(label="Reference transcript", lines=2, interactive=True,
                                        placeholder="Enter the exact words in the clip or leave blank for local Whisper.")
                with gr.Row():
                    whisper_model = gr.Dropdown(list(tts.WHISPER_MODELS), value="small", label="Local Whisper model")
                    ref_language = gr.Dropdown([("Auto detect", "auto"), ("English", "en"), ("Czech", "cs"),
                                                ("Chinese", "zh")], value="auto", label="Reference language")
                    transcribe = gr.Button("Transcribe reference")
                gr.Markdown("Transcription reuses a matching cached result. You can correct the transcript before synthesis.")
    submit = gr.Button("Convert to Speech", variant="primary")
    output = gr.Audio(label="Generated speech", interactive=False, format=None, elem_id="tts-output")
    copy.click(listen_reference, [inpaint_audio, start, end], voice)
    transcription = transcribe.click(tts_transcript, [voice, backend, whisper_model, ref_language], transcript)
    voice.change(lambda: "", outputs=transcript, cancels=[transcription], queue=False)
    gr.on([backend.change, voice_only.change, cosy_mode.change], tts_controls, [backend, voice_only, cosy_mode],
          [native, f5, qwen, fire_language, xtts_language, mtl_language, drama_options, wangp_options,
           cosy_options, prompt, hint],
          queue=False)
    duration.change(lambda seconds: gr.update(interactive=not seconds), duration, speed, queue=False)
    inputs = [text, voice, backend, transcript, whisper_model, ref_language, qwen_language, voice_only,
              fire_language, xtts_language, mtl_language, steps, speed, duration, *advanced, cosy_mode,
              drama_direction, drama_duration, drama_seed, wangp_second, wangp_third, wangp_limit, wangp_seed,
              territory_confirmed]
    render = submit.click(render_tts, inputs, output, js=render_request_js(render_tts))
    gr.on([item.change for item in inputs], lambda: None, outputs=output,
          cancels=[render], queue=False, show_progress="hidden")
    return advanced, {"tts.backend": backend, "tts.qwen_language": qwen_language, "tts.cosy_mode": cosy_mode,
                      "tts.voice_only": voice_only, "tts.fire_language": fire_language,
                      "tts.xtts_language": xtts_language, "tts.mtl_language": mtl_language,
                      "tts.whisper": whisper_model, "tts.ref_language": ref_language,
                      "tts.f5_steps": steps, "tts.speed": speed, "tts.drama_seed": drama_seed,
                      "tts.wangp_limit": wangp_limit, "tts.wangp_seed": wangp_seed}


def voice_transcript(source, text, words, status):
    try:
        index = sentence_index(source, text, words)
    except (ValueError, RuntimeError, OSError) as error:
        raise gr.Error(str(error)) from error
    index.update(text=text, words=words)
    options = [(label, token) for token, (label, _) in index["sentences"].items()]
    return index, gr.update(choices=options, value=[]), f"{status} · {len(options)} sentences"


def find_voice_sentences(source, backend, model, key, reuse, progress=gr.Progress()):
    if not source:
        raise gr.Error("Upload a source recording first.")
    if reuse:
        text, _, words = use_cached_asr(source, backend, model, progress=progress)
    else:
        text, _, words = run_asr(source, backend, model, key,
                                 progress=lambda fraction, desc: progress(.78 * fraction, desc=desc))
        if not is_cacheable_transcript(backend, text, words, audio_path=source):
            raise gr.Error("The transcript needs reliable word times. Try another ASR model or use Time range.")
    progress(.8, desc="Splitting transcript into timed sentences")
    return voice_transcript(source, text, words, "Loaded cached transcript" if reuse else "Transcribed recording")


def load_voice_transcript(source, backend, model, key, reuse, automatic, count, progress=gr.Progress()):
    index, _, status = find_voice_sentences(source, backend, model, key, reuse, progress=progress)
    if automatic:
        progress(.85, desc=f"Detecting speakers across {len(index['sentences'])} sentences")
    else:
        progress(.95, desc="Preparing sentence controls")
    return voice_editor.transcript_controls(index, status, automatic, count)


def use_inpaint(audio, recognizer, size, source_text, times, alignment, automatic, count):
    if not audio:
        raise gr.Error("Upload a recording under Inpaint first.")
    if alignment and alignment == repair_key(audio, source_text, times):
        status = "Using Inpaint transcript"
    else:
        cached = lookup_asr(audio, recognizer, size)
        if not cached:
            return audio, recognizer, size, *voice_editor.empty_transcript()
        source_text, times = cached
        status = "Loaded cached transcript"
    index, _, status = voice_transcript(audio, source_text, times, status)
    return audio, recognizer, size, *voice_editor.transcript_controls(index, status, automatic, count)


def copy_inpaint_media(audio, recognizer, size, source_text, times, alignment, automatic, count,
                       movie, binding, codec):
    picture = voice_media.attached_movie(audio, movie, binding, codec)
    return (*use_inpaint(audio, recognizer, size, source_text, times, alignment, automatic, count), *picture)


def preview_choices(index, selected, mode="sentences", current=None):
    if mode != "sentences":
        return gr.update(choices=[], value=None, visible=False)
    try:
        index, selected = voice_editor.read_lines(index, selected)
    except ValueError:
        return gr.skip()
    choices = index["sentences"] if index else {}
    labels = index.get("labels", {}) if index else {}
    checked = set(selected)
    items = []
    for number, (key, (line, _)) in enumerate(choices.items(), 1):
        if key in checked:
            speaker = f"{labels[key]} · " if key in labels else ""
            items.append((f"{number}. {speaker}{line}", key))
    value = current if current in checked and current in choices else (items[0][1] if items else None)
    return gr.update(choices=items, value=value, visible=bool(items))


def preview_reference(path, interval, backend, skip_silence):
    """Audition the same target excerpt that will be sent to the converter."""
    if not path:
        raise gr.Error("Upload a target voice first.")
    try:
        limit = SERVICES[backend].reference_seconds if backend in SERVICES else None
        with TemporaryDirectory() as tmp:
            target = prepare_reference(path, Path(tmp) / "target.wav", interval=interval, limit=limit,
                                       skip_silence=skip_silence)
            return cache_excerpt(target, time_range(target, 0, None), 0, "prepared-target.wav")
    except (ValueError, RuntimeError, OSError) as error:
        raise gr.Error(str(error)) from error


def listen_reference(source, start, end, mode="source", index=None, first=None, last=None,
                     reference=None, backend=None, skip_silence=True):
    if mode == "upload":
        return preview_reference(reference, None, backend, skip_silence)
    if not source:
        raise gr.Error("Upload a source recording first.")
    try:
        if mode == "sentences":
            start, end = voice_editor.sentence_reference(index, first, last)
        interval = time_range(source, start, end or None)
        if backend is not None:
            return preview_reference(source, interval, backend, skip_silence)
        return cache_excerpt(source, interval, 0, "target-voice.wav")
    except (ValueError, RuntimeError, OSError) as error:
        raise gr.Error(str(error)) from error


def clear_voice_result(revision, order):
    if not accept_edit_revision(order, revision, clear=True):
        return gr.skip()
    order.pop("converted", None)
    return (*(gr.update(value=None, visible=False) for _ in range(4)), gr.update(interactive=False), "",
            gr.update(value=None, visible=False), *voice_playback(None, None))


def voice_playback(review, span, *, switching=False):
    """Keep the extra player, scores and downloads on the same saved take."""
    default, comparison, pair = None, "", None
    kind = "WAV"
    if review:
        default = review["default_excerpts"].get(span)
        comparison = voice_editor.playback_comparison(review["take_reports"].get(span))
        pair = review.get("recordings")
        if default and span in review["previews"]:
            pair = default, review["previews"][span]
            kind = "preview"
    excerpt = gr.update(value=default, visible=bool(default))
    scores = gr.update(value=comparison, visible=bool(comparison))
    if switching and review and not review["previews"]:
        # The full downloads stay the same for every sentence. Avoid passing
        # both long recordings through Gradio's file cache on each switch.
        return excerpt, scores, gr.skip(), gr.skip()
    return (excerpt, scores, gr.update(value=pair[0] if pair else None, visible=bool(pair),
                                      label=f"Download default {kind}"),
            gr.update(value=pair[1] if pair else None, visible=bool(pair), label=f"Download best fit {kind}"))


def converted_player(path, paired, kind):
    label = "Best fit" if paired else "Converted"
    return gr.update(value=path, visible=True, label=f"{label} {kind}")


def measure_voice_similarity(revision, order, progress=gr.Progress()):
    """Compare the latest rendered takes without re-running conversion or reading diagnostics."""
    review = order.get("converted")
    if not is_current_edit(order, revision) or not review or review["revision"] != revision:
        return gr.skip()
    try:
        progress(0, desc="Loading WeSpeaker for voice comparison")
        results = voice_similarity.measure_lines(
            review["source"], review["lines"], limit=review["reference_limit"],
            skip_silence=review["skip_silence"], progress=progress,
        )
    except (OSError, ImportError, RuntimeError, ValueError) as error:
        if order.get("converted") is not review or not is_current_edit(order, revision):
            return gr.skip()
        raise gr.Error(f"Could not measure voice similarity. {error}") from error
    if order.get("converted") is not review or not is_current_edit(order, revision):
        return gr.skip()
    return voice_editor.similarity_table(review["lines"], results, review["take_reports"])


def listen_voice_sentence(key, revision, order):
    """A different audition invalidates the excerpt, but the full mix is still valid."""
    if revision < order["latest"]:
        return gr.skip()
    order["audition"] = (revision, key)
    review = order.get("converted")
    if review and review["revision"] == revision and key in review["regions"]:
        interval, path = review["regions"][key]
        original = cache_excerpt(review["source"], interval, 3, "original-voice-preview.wav")
        if (order.get("audition") != (revision, key) or not is_current_edit(order, revision)
                or order.get("converted") is not review):
            return gr.skip()
        paired = interval in review["default_excerpts"]
        return gr.update(value=original, visible=True), converted_player(path, paired, "excerpt")
    return gr.update(value=None, visible=False), gr.update(value=None, visible=False)


def audition_voice_controls(key, revision, order):
    result = listen_voice_sentence(key, revision, order)
    if not isinstance(result, tuple):
        return gr.skip()
    review = order.get("converted")
    if not review or review["revision"] != revision:
        return *result, *voice_playback(None, None)
    span = review["regions"].get(key, (None,))[0]
    return *result, *voice_playback(review, span, switching=True)


def render_voice(source, reference, reference_mode, ref_start, ref_end, mode, start, end, selected,
                 backend, steps, similarity, audition, index, preview, revision, order, version=None,
                 ref_first=None, ref_last=None, skip_silence=True, voice_diagnostics=False,
                 intelligibility=0., mix_mode="auto", group_short=True, seed=-1, mio_context=False, take_count=1,
                 ranking="classic", cosy_mode="standard", cosy_guidance=.7, cosy_steps=10, humaneness_seed=0,
                 movie=None, movie_binding=None, cleanup="off", progress=gr.Progress()):
    import soundfile as sf

    if not accept_edit_revision(order, revision):
        return gr.skip()
    model_name = SERVICES[backend].name if backend in SERVICES else "PlayDiffusion"
    progress(0, desc=f"{model_name} · Checking selections and target voices")
    try:
        if movie and movie_binding != (movie, source):
            raise ValueError("Wait for the video soundtrack to load or upload a recording.")
        if mode == "sentences":
            index, selected = voice_editor.read_lines(index, selected)
        intervals, listen = selected_ranges(source, mode, start, end or None, index, selected, audition)
        source_reference = (ref_start, ref_end or None) if reference_mode == "source" else None
        targets = {}
        if mode == "sentences" and "version" in index:
            voice_cast.check_cast(index, version)
            targets = voice_cast.sentence_targets(index, selected)
        if reference_mode == "sentences" and any(span not in targets for span in intervals):
            if not index or index["source"] != source:
                raise ValueError("Load a transcript for this recording under Selected sentences.")
            source_reference = voice_editor.sentence_reference(index, ref_first, ref_last)
        signature = (revision, source, movie, source_reference or reference, backend, steps, similarity, intervals, targets,
                     skip_silence, intelligibility, mix_mode, group_short, seed, mio_context, take_count,
                     ranking, cosy_mode, cosy_guidance, cosy_steps, humaneness_seed, cleanup)
        review = (order or {}).get("converted")
        if not review or review["signature"] != signature:
            review = {"signature": signature, "revision": revision, "source": source, "regions": {}, "previews": {},
                      "skip_silence": skip_silence, "lines": {}, "take_reports": {}, "default_excerpts": {},
                      "reference_limit": SERVICES[backend].reference_seconds if backend in SERVICES else None}
        else:
            # A new take can replace the last one without changing any settings.
            # Keep the published review stable until the new audio is ready.
            review = {**review, "regions": review["regions"].copy(), "previews": review["previews"].copy(),
                      "lines": review["lines"].copy(), "take_reports": review["take_reports"].copy(),
                      "default_excerpts": review["default_excerpts"].copy()}
        render_intervals = [listen] if preview else intervals
        if backend in SERVICES:
            service = SERVICES[backend]
            for path, bounds in {targets.get(span, (reference, source_reference)) for span in render_intervals}:
                if bounds:
                    a, b = time_range(source, *bounds)
                    duration = b - a
                elif path:
                    duration = sf.info(path).duration
                else:
                    continue
                if duration > service.reference_seconds:
                    gr.Info(f"{service.name} uses up to {service.reference_seconds} seconds per prepared target voice.")
                    break
        directory = new_capture_directory() if voice_diagnostics else None
        saved = 0
        default_patches = {} if take_count > 1 else None
        # A preview reused in the full mix keeps its original take selection.
        for span in render_intervals:
            if preview or span not in review["previews"]:
                review["take_reports"].pop(span, None)

        def capture(number, **turn):
            nonlocal saved
            if save_voice_capture(directory, number, **turn):
                saved += 1

        (rate, samples), spans = convert_selection(
            source, render_intervals, backend, get_inpainter, reference,
            source_reference=source_reference, preview=preview, steps=steps, similarity=similarity,
            intelligibility=intelligibility, mix_mode=mix_mode, group_short=group_short,
            seed=seed, mio_context=mio_context,
            take_count=take_count, take_reports=review["take_reports"],
            ranking=ranking, cosy_mode=cosy_mode, cosy_guidance=cosy_guidance, cosy_steps=cosy_steps,
            humaneness_seed=humaneness_seed, cleanup=cleanup,
            default_patches=default_patches, default_previews=review["default_excerpts"],
            preview_files=review["previews"], targets=targets,
            scope={"entire": "the recording", "range": "the selected range"}.get(mode),
            progress=lambda fraction, desc: progress(.02 + .88 * fraction, desc=desc),
            capture=capture if directory is not None else None, skip_silence=skip_silence,
        )
        if not is_current_edit(order, revision):
            return gr.skip()
        if voice_diagnostics:
            if saved == len(render_intervals):
                gr.Info(f"Saved conversion diagnostics in {directory.name}/")
            else:
                gr.Warning(f"Saved diagnostics for {saved} of {len(render_intervals)} selections. "
                           "Check the app logs and diagnostics folder permissions.")
        subtype = wav_subtype(sf.info(source).subtype)
        suffix = f"-voice-{backend}"
        if preview:
            suffix += f"-preview-{listen[0]:.3f}s-{listen[1]:.3f}s"
        else:
            if len(spans) > 1:
                suffix += f"-{len(spans)}-regions"
            suffix += f"-{spans[0].output_start:.3f}s-{spans[-1].output_end:.3f}s"
        progress(.91, desc=f"{model_name} · Saving {'preview' if preview else 'recording'}")
        paired = any(span in review["take_reports"] for span in render_intervals)
        path = cache_wav(output_filename(source, suffix + ("-best-fit" if paired else "")), samples, rate, subtype)
        if paired:
            baseline = cache_wav(output_filename(source, suffix + "-default"), samples, rate, subtype,
                                 patches=default_patches)
        review["last_preview"] = listen if preview else None
        review["listen"] = listen
        if preview:
            if paired:
                review["default_excerpts"][listen] = baseline
            else:
                review["default_excerpts"].pop(listen, None)
        else:
            review["recordings"] = (baseline, path) if paired else None
            review.update(full_path=path, full_id=uuid4().hex, movie=movie)
            review["default_excerpts"].clear()
        review["lines"].update(voice_similarity.rendered_lines(
            render_intervals, path, preview, mode, index, targets, (reference, source_reference),
        ))
        if mode == "entire":
            # The source player and full WAV already cover the entire range.
            if not is_current_edit(order, revision):
                return gr.skip()
            if order is not None:
                order["converted"] = review
            hide = gr.update(visible=False, value=None)
            return hide, hide, converted_player(path, paired, "recording"), hide
        if preview:
            # Diffusion is stochastic. Reuse the take the listener heard for
            # the next full conversion, excluding its unmodified context.
            review["previews"][listen] = path
            if mode == "sentences":
                for key in selected:
                    if index["sentences"][key][1] == listen:
                        review["regions"][key] = (listen, path)
            converted, full, downloads = path, gr.skip(), gr.skip()
        else:
            regions, clips = [], []
            for i, interval in enumerate(intervals, 1):
                progress(.92 + .08 * (i - 1) / len(intervals),
                         desc=f"{model_name} · Saving clip {i} of {len(intervals)}")
                name = f"voice-region-{i:02d}-{interval[0]:.3f}s-{interval[1]:.3f}s"
                if paired:
                    clips.append(cache_excerpt(baseline, interval, 3, name + "-default.wav"))
                    review["default_excerpts"][interval] = clips[-1]
                regions.append(cache_excerpt(path, interval, 3, name + ("-best-fit.wav" if paired else ".wav")))
                clips.append(regions[-1])
            full = converted_player(path, paired, "recording")
            downloads = gr.update(value=clips, visible=True)
            review["previews"].clear()
            if mode == "sentences" and order is not None and is_current_edit(order, revision):
                by_interval = dict(zip(intervals, regions, strict=True))
                by_key = {}
                for key in selected:
                    span = index["sentences"][key][1]
                    by_key[key] = (span, by_interval[span])
                review["regions"] = by_key
                # The user may have picked a different line during a long render.
                active_revision, active = order.get("audition", (None, None))
                if active_revision == revision and active in by_key:
                    audition = active
                    listen = by_key[active][0]
                    review["listen"] = listen
            converted = regions[intervals.index(listen)]
        if order is not None and is_current_edit(order, revision):
            order["converted"] = review
        original = cache_excerpt(source, listen, 3, "original-voice-preview.wav")
        if not is_current_edit(order, revision):
            return gr.skip()
        active_revision, active = (order or {}).get("audition", (None, None))
        if mode == "sentences" and active_revision == revision and active != audition:
            return gr.skip(), gr.skip(), full, downloads
        original = gr.update(value=original, visible=True)
        return original, converted_player(converted, paired, "excerpt"), full, downloads
    except (ValueError, RuntimeError, OSError, ImportError) as error:
        raise gr.Error(f"Voice conversion failed. {error}") from error


@wraps(render_voice)
def voice_job(*args, **kwargs):
    """Keep the live progress panel attached to the request, even with no audio yet."""
    settings = inspect.signature(render_voice).bind(*args, **kwargs).arguments
    result = render_voice(*args, **kwargs)
    if not isinstance(result, tuple):
        return gr.skip()
    backend = settings["backend"]
    model = SERVICES[backend].name if backend in SERVICES else "PlayDiffusion"
    action = "Preview" if settings["preview"] else "Conversion"
    status = f"**{model}** · {action} complete."
    if settings.get("cleanup") in CLEANUP_MODELS:
        status += f" Cleaned with **{CLEANUP_MODELS[settings['cleanup']][0]}**."
    if settings.get("take_count", 1) > 1:
        review = (settings["order"] or {}).get("converted") or {}
        reports = review.get("take_reports", {})
        if settings["preview"]:
            span = review.get("last_preview")
            reports = {span: reports[span]} if span in reports else {}
        if reports:
            changed = sum(report["selected"] != 1 for report in reports.values())
            if changed and len(reports) == 1:
                status += f" Best fit uses take {next(iter(reports.values()))['selected']}."
            elif changed:
                status += f" Best fit uses a later take for {changed} of {len(reports)} compared selections."
            else:
                status += " The first take won throughout. Both downloads contain the same audio."
            if settings.get("ranking") == "words":
                checked = sum(bool(report.get("word_check_used")) for report in reports.values())
                status += f" Whisper compared words for {checked} of {len(reports)} selections."
                if checked < len(reports):
                    status += " Other selections used acoustic checks only. Check the local Whisper cache if needed."
            status += " Use **Measure similarity** for details."
        else:
            status += " Only one take was available. Try a spoken selection up to 15 seconds long."
    return *result, status


@wraps(render_voice)
def stage_voice_job(*args, **kwargs):
    """Keep the progress panel as the only visible output of the long job."""
    settings = inspect.signature(render_voice).bind(*args, **kwargs).arguments
    result = voice_job(*args, **kwargs)
    if not isinstance(result, tuple):
        return None, gr.skip()
    audition = settings["order"].get("audition") if settings["mode"] == "sentences" else None
    return (settings["revision"], audition, result[:4]), result[4]


def publish_voice_job(staged, order):
    """Recheck the selection in case it changed between completion and display."""
    if staged is None:
        return gr.skip()
    revision, audition, results = staged
    if not is_current_edit(order, revision):
        return gr.skip()
    active = order.get("audition")
    if active and active[0] == revision and active != audition:
        return gr.skip(), gr.skip(), *results[2:]
    return results


def publish_voice_controls(staged, order):
    results = publish_voice_job(staged, order)
    if not isinstance(results, tuple):
        return gr.skip()
    review = order["converted"]
    span = review["listen"]
    active = order.get("audition")
    if active and active[0] == staged[0]:
        # A listener can switch sentences while a preview is rendering.
        span = review["regions"].get(active[1], (None,))[0]
    recordings = review.get("recordings")
    default_full = gr.skip() if review["last_preview"] else gr.update(
        value=recordings[0] if recordings else None, visible=bool(recordings))
    return *results, gr.update(interactive=True), "", default_full, *voice_playback(review, span)


def transcription_controls():
    with gr.Row():
        backend = gr.Radio(["Local Whisper", QWEN_BACKEND, "OpenAI Whisper API"],
                           value="Local Whisper", label="ASR Backend")
        key = gr.Textbox(label="OpenAI API Key", type="password",
                         placeholder="Enter your OpenAI API key here", visible=False)
        model = gr.Dropdown(["tiny", "base", "small", "medium", "large", "turbo"],
                            value="tiny", label="Local Whisper Model", interactive=True)
    backend.change(lambda choice: (gr.update(visible=choice == "Local Whisper"),
                                   gr.update(visible=choice == "OpenAI Whisper API")),
                   backend, [model, key], queue=False, api_name=False)
    return backend, model, key


def build_voice_tab(tab, inpaint_audio, inpaint_asr, inpaint_model, inpaint_text, inpaint_times, inpaint_alignment,
                    inpaint_video, inpaint_binding, inpaint_codec, sample_inputs, bind_samples):
    gr.Markdown("Upload the **recording to edit** here. Use **Voice Samples** to extract voices from another "
                "recording. You can also upload a reference WAV directly. "
                "Timing stays fixed. Music and overlapping voices inside a selection can change.")
    skip_silence = gr.Checkbox(
        label="Skip silence in voice references", value=True,
        info="Trim quiet ends and shorten long pauses before the model's time limit. "
             "Applies to all target voices. The source timeline stays unchanged.",
    )
    with gr.Row():
        with gr.Column():
            source = gr.Audio(label="Recording to edit", sources=["upload", "microphone"],
                              type="filepath", format=None, elem_id="voice-source")
            video, binding, source_codec = inpaint_media.video_input(source, load_video_audio, prefix="voice")
            copy = gr.Button("Use Inpaint recording", size="sm")
            gr.Markdown("Copies the original recording, video if present, transcript and word times.")
        with gr.Column():
            gr.Markdown("**Default target** for whole recordings, time ranges, or checked sentences "
                        "without their own speaker reference.")
            reference_mode = gr.Radio([("Upload reference", "upload"), ("Source range", "source"),
                                       ("Source sentences", "sentences")],
                                      label="Default voice from", value="upload")
            reference = gr.Audio(label="Default target voice", sources=["upload", "microphone"],
                                 type="filepath", format=None, elem_id="voice-target")
            voice_editor.default_sample(sample_inputs, reference, reference_mode)
            with gr.Group(visible=False) as ref_group:
                with gr.Row():
                    ref_start = gr.Number(label="Reference start (s)", value=0, minimum=0)
                    ref_end = gr.Number(label="Reference end (s)", value=0, minimum=0,
                                        info="0 uses the rest of the recording.")
            with gr.Group(visible=False) as ref_sentences:
                gr.Markdown("Load a transcript under **Selected sentences** to choose a reference.")
                ref_first, ref_last = voice_editor.reference_picker()
            listen = gr.Button("Listen to prepared reference", size="sm")
            ref_player = gr.Audio(label="Prepared default reference", interactive=False, format=None, visible=False)
    mode = gr.Radio([("Entire recording", "entire"), ("Selected sentences", "sentences"), ("Time range", "range")],
                    label="Convert voice in", value="sentences", elem_id="voice-mode")
    with gr.Group() as sentences:
        asr, model, key = transcription_controls()
        with gr.Row():
            find = gr.Button("Run ASR")
            cached = gr.Button("Use cached transcript", visible=False)
        with gr.Row():
            automatic = gr.Checkbox(label="Detect speakers automatically", value=True,
                                    info="Groups sentences locally. Review short lines and overlapping speech.")
            count = gr.Number(label="Speaker count", value=0, minimum=0, precision=0,
                              info="0 estimates the number of speakers.")
        status = gr.Markdown(elem_id="voice-asr-progress")
        index = gr.State()
        version = gr.Textbox(value="", visible=False)
        with gr.Group(visible=False) as editor:
            with gr.Row():
                transcript_text = gr.Textbox(label="Input text from ASR", interactive=False, max_lines=6)
                with gr.Accordion("Word times from ASR", open=False):
                    transcript_times = gr.JSON(label="Word times from ASR")
            roster = gr.State()
            selection = gr.Textbox(value="", elem_id="voice-line-values", interactive=True,
                                   show_label=False, container=False)
            with gr.Group(elem_id="voice-speakers"):
                gr.Markdown("### Speakers")
                gr.Markdown("For each speaker, upload a voice or choose a **Built voice sample** and click **Use sample**. "
                            "**Keep original** unchecks the speaker’s lines. **Use default** copies the default target.")
                with gr.Row():
                    add_speaker = gr.Button("Add speaker", size="sm")
                    detect = gr.Button("Detect speakers", size="sm")
                gr.Markdown("Detecting again resets speaker names, references and selections.")

                sample_batch = sample_inputs[0]

                @gr.render(inputs=[index, sample_batch], triggers=[roster.change, sample_batch.change],
                           show_progress="hidden")
                def render_speakers(plan, batch):
                    if not plan:
                        return
                    if plan.get("detection_note"):
                        gr.Markdown(plan["detection_note"])
                    if not plan["speakers"]:
                        gr.Markdown("No speakers assigned yet. Add a speaker, then choose them beside a sentence.")
                    for slot, person in enumerate(plan["speakers"]):
                        voice_editor.speaker_card(plan, slot, person, cast_outputs,
                                                  [reference, reference_mode, ref_start, ref_end, ref_first, ref_last],
                                                  cache_excerpt, backend, skip_silence, preview_reference,
                                                  sample_inputs, batch)

                with gr.Accordion("Review assignments", open=False):
                    summary = gr.HTML(elem_id="voice-cast")
            with gr.Group(elem_id="voice-sentence-block"):
                gr.Markdown("### Sentences")
                gr.Markdown("Play the original line, choose its speaker and check **Convert** to change the voice. "
                            "Choosing **Uncertain** unchecks the line.")
                with gr.Row():
                    select_all = gr.Button("Select all", size="sm", elem_id="voice-check-all")
                    keep_all = gr.Button("Keep all", size="sm", elem_id="voice-keep-all")
                table = gr.HTML(elem_id="voice-sentences")
                with gr.Accordion("Assign several sentences", open=False):
                    lines = gr.Dropdown(label="Sentences to reassign", choices=[], multiselect=True, value=[],
                                        interactive=True, elem_id="voice-reassign")
                    with gr.Row():
                        speaker = gr.Dropdown(label="Speaker", choices=[], interactive=True, elem_id="voice-speaker")
                        assign = gr.Button("Assign sentences")
    with gr.Row(visible=False) as manual:
        start = gr.Number(label="Start (s)", value=0, minimum=0)
        end = gr.Number(label="End (s)", value=0, minimum=0, info="0 uses the rest of the recording.")
    models = [("PlayDiffusion", "playdiffusion"), *((service.name, key) for key, service in SERVICES.items())]
    backend = gr.Radio(models, label="Conversion model", value="playdiffusion", elem_id="voice-model")
    def model_help(key):
        if key == "playdiffusion":
            return "Try 20–30 seconds of clean speech per target. Avoid music and overlapping voices."
        if key not in SERVICES:
            return "Choose a conversion model."
        description = {
            "seed-vc": "Transfers timbre only. If speech sounds rough or breaks up, try **Gentle**. "
                       "More steps and higher guidance can make distortion worse.",
            "chatterbox": "Applies the Chatterbox watermark. Include a short quiet lead-in when possible.",
            "cosyvoice": "Qwen Audio’s speech converter uses the original speech tokens and a separate target voice.",
            "humaneness": "LAION’s experimental Chatterbox model uses the source delivery and the target's "
                          "vocal characteristics. Alternate takes vary the random seed.",
            "miocodec": "The effect can be subtle with similar voices. Repeating the same inputs gives the same "
                        "take. Try a different dry reference or compare with CosyVoice 3.",
            "vevo2": "Uses the acoustic model only, with pitch shifting disabled to keep the original delivery.",
        }
        return (f"{description[key]} Try 8–10 seconds of clean speech (limit {SERVICES[key].reference_seconds} s). "
                f"Start with `docker compose --profile {key} up -d --build`. The first run downloads weights.")

    model_info = gr.Markdown(model_help("playdiffusion"))
    humaneness_seed = gr.Number(label="Humaneness starting seed", value=0, minimum=0, maximum=2147483647,
                                precision=0, visible=False, interactive=True, elem_id="voice-humaneness-seed",
                                info="Each extra take uses the next seed.")
    with gr.Group(visible=False) as cosy_options:
        cosy_mode = gr.Radio([("Advanced", "advanced"), ("Reference excerpts", "references"),
                              ("Acoustic settings", "acoustic"), ("Original padding", "standard")],
                             label="CosyVoice takes", value="advanced", elem_id="voice-cosy-mode",
                             info="Advanced varies guidance and flow steps, then tries a clean target excerpt "
                                  "for take three. Original padding keeps the previous settings and adds silence.")
        with gr.Row() as cosy_tuning:
            cosy_guidance = gr.Slider(0, 2, value=.7, step=.05, label="Acoustic guidance", elem_id="voice-cosy-guidance",
                                      info="Start at 0.7. Stronger guidance may exaggerate the sound.")
            cosy_steps = gr.Slider(5, 30, value=10, step=1, label="Flow steps", elem_id="voice-cosy-steps",
                                   info="Start at 10. More steps take longer.")
    cosy_mode.change(lambda value: gr.update(visible=value != "standard"), cosy_mode, cosy_tuning,
                     queue=False, show_progress="hidden")
    mio_context = gr.Checkbox(value=False, visible=False, label="Use reference context (experimental)",
                              info="Give the decoder up to two seconds of target speech on each side. "
                                   "Only the selected line is kept. Compare both takes, especially on short lines.")
    group_short = gr.Checkbox(value=True, label="Group short lines for context",
                              info="Combine brief selected lines that share a target. "
                                   "Previews are always individual takes.")
    with gr.Group(visible=False) as seed_options:
        with gr.Row():
            gentle = gr.Button("Gentle", size="sm")
            standard = gr.Button("Restore Seed-VC defaults", size="sm")
        with gr.Row():
            steps = gr.Slider(1, 100, value=30, step=1, label="Diffusion steps")
            similarity = gr.Slider(0, 1, value=.7, step=.05, label="Voice similarity guidance",
                                   info="At 0 the model still uses your target voice.")
            intelligibility = gr.Slider(0, 1, value=0, step=.05, label="Intelligibility guidance",
                                        info="Start at 0. Increase gradually if words are unclear.")
        for button, strength in ((gentle, 0), (standard, similarity.value)):
            button.click(None, outputs=[steps, similarity, intelligibility],
                         js=f"() => window.playDiffusionPreferences.seedPreset({steps.value}, {strength}, 0)",
                         queue=False, api_name=False)
        seed = gr.Number(label="Random seed", value=-1, minimum=-1, maximum=2147483647, precision=0,
                         info="Use −1 for a fresh take. Enter a fixed number to compare settings with the same "
                              "starting noise. Keep the selection and grouping the same.")
    mix_mode = gr.Radio([("Automatic", "auto"), ("Close", "close"), ("Standard", "standard")],
                        value="auto", label="Dialogue mix", elem_id="voice-mix",
                        info="Close follows changes in volume every 20 ms and softens harsh peaks. "
                             "Automatic uses Close for Seed-VC and MioCodec, Standard for the other models.")
    cleanup = gr.Radio([("Off", "off"), *((name, key) for key, (name, _, _) in CLEANUP_MODELS.items())],
                       value="off", label="Voice cleanup", elem_id="voice-cleanup",
                       info="Clean each converted take before matching volume and blending. "
                            "Try DeepFilterNet3 for noise or Resemble Enhance for muffled speech.")
    cleanup_help = gr.Markdown(visible=False)

    def cleanup_hint(model):
        if model not in CLEANUP_MODELS:
            return gr.update(visible=False)
        return gr.update(visible=True, value=f"Start the cleanup worker once on the server with "
                                             f"`docker compose up -d --build {model}`.")

    cleanup.change(cleanup_hint, cleanup, cleanup_help, queue=False, show_progress="hidden", api_name=False)
    take_count = gr.Radio([("One take", 1), ("Best of 2", 2), ("Best of 3", 3)],
                          label="Take selection", value=1, elem_id="voice-takes",
                          info="Compare voice match and level changes per line. Download both your first take "
                               "and the best fit. Up to 3× slower. MioCodec tries two versions. "
                               "Selections longer than 15 seconds use one take.")
    ranking = gr.Radio([("Balanced", "balanced"), ("Balanced + Whisper", "words"),
                        ("Similarity and levels", "classic")], label="How to choose the best fit",
                       value="balanced", visible=False, interactive=True, elem_id="voice-ranking",
                       info="Balanced checks voice match, pitch movement, rhythm, level changes and harsh tones. "
                            "Whisper adds a slower word check using a cached small, base or tiny model. "
                            "Similarity and levels keeps the original ranking.")
    take_count.change(lambda value: gr.update(visible=value > 1), take_count, ranking,
                      queue=False, show_progress="hidden")
    diagnostics = gr.Checkbox(
        label="Save conversion diagnostics", value=False,
        info="Save original, converted, cleaned (if enabled) and mixed speech. Enable before previewing to include raw audio. "
             "With WeSpeaker cached, also compare voices to the target without saving its recording.",
    )
    audition = gr.Dropdown(label="Sentence to preview or play", choices=[], interactive=True, visible=False,
                           elem_id="voice-audition", info="Choose a checked sentence from any speaker. "
                           "After conversion, switch sentences here to hear the saved excerpts.")
    with gr.Row():
        preview = gr.Button("Preview")
        convert = gr.Button("Convert selection", variant="primary")
        measure = gr.Button("Measure similarity", interactive=False, elem_id="voice-measure")
    job_status = gr.Markdown("Choose a model and preview a line or convert the selection.", elem_id="voice-progress")
    preview_hint = gr.Markdown("The next conversion uses your latest preview for each line. Changing the selection "
                               "or settings clears these takes.")
    comparison = gr.HTML(visible=False, elem_id="voice-comparison")
    with gr.Row(elem_id="voice-excerpts"):
        original = gr.Audio(label="Original excerpt", interactive=False, format=None, visible=False, elem_id="voice-original")
        default_excerpt = gr.Audio(label="Default excerpt", interactive=False, format=None, visible=False,
                                   elem_id="voice-default-preview")
        converted = gr.Audio(label="Converted excerpt", interactive=False, format=None, visible=False, elem_id="voice-preview")
    with gr.Row():
        default_full = gr.Audio(label="Default recording", interactive=False, format=None, visible=False,
                                elem_id="voice-default-output")
        full = gr.Audio(label="Converted recording", interactive=False, format=None, visible=False, elem_id="voice-output")
    with gr.Row():
        download_default = gr.DownloadButton("Download default WAV", visible=False, elem_id="voice-default-download")
        download_best = gr.DownloadButton("Download best fit WAV", visible=False, elem_id="voice-best-download")
    scores = gr.HTML(elem_id="voice-similarity")
    files = gr.File(label="Download converted regions (WAV)", file_count="multiple", interactive=False, visible=False)

    def show_first(value, first, second):
        return gr.update(visible=value == first), gr.update(visible=value == second)

    cast_outputs = [index, version, selection, speaker, lines, roster, table]
    bind_samples(source, index, selection, backend, skip_silence)
    transcript_outputs = [*cast_outputs, transcript_text, transcript_times, status, editor]
    copy_event = copy.click(copy_inpaint_media, [inpaint_audio, inpaint_asr, inpaint_model, inpaint_text,
                                                inpaint_times, inpaint_alignment, automatic, count,
                                                inpaint_video, inpaint_binding, inpaint_codec],
                            [source, asr, model, *transcript_outputs, video, binding, source_codec])
    reference_mode.change(lambda value: (*show_first(value, "upload", "source"), gr.update(visible=value == "sentences")),
                          reference_mode, [reference, ref_group, ref_sentences], queue=False)
    roster.change(voice_editor.reference_options, [index, ref_first, ref_last], [ref_first, ref_last],
                  show_progress="hidden", preprocess=False, api_name=False)
    inputs = [source, ref_start, ref_end, reference_mode, index, ref_first, ref_last, reference, backend, skip_silence]
    listen.click(lambda *args: gr.update(value=listen_reference(*args), visible=True), inputs, ref_player)
    gr.on([c.change for c in inputs if c is not index],
          lambda: gr.update(value=None, visible=False), outputs=ref_player, queue=False)
    def show_mode(value):
        partial = value != "entire"
        return (*show_first(value, "sentences", "range"), gr.update(visible=partial), gr.update(visible=partial),
                gr.update(value="Convert selection" if partial else "Convert recording"))

    mode.change(show_mode, mode, [sentences, manual, preview, preview_hint, convert], queue=False)
    backend.change(lambda value: (gr.update(visible=value == "seed-vc"), model_help(value),
                                  gr.update(visible=value in ("playdiffusion", "seed-vc")),
                                  gr.update(visible=value == "miocodec"), gr.update(visible=value == "cosyvoice"),
                                  gr.update(visible=value == "humaneness")), backend,
                   [seed_options, model_info, group_short, mio_context, cosy_options, humaneness_seed], queue=False)
    asr_inputs = [source, asr, model]
    gr.on([tab.select, source.change, asr.change, model.change], cache_offer, asr_inputs, cached,
          trigger_mode="always_last", show_progress="hidden", api_name=False)
    loads = [copy_event]
    for button, reuse in ((find, False), (cached, True)):
        event = bind_asr(button, load_voice_transcript, [*asr_inputs, key, gr.State(reuse), automatic, count],
                         transcript_outputs, status)
        event.success(cache_offer, asr_inputs, cached, show_progress="hidden", api_name=False)
        loads.append(event)
    for button, action in ((add_speaker, "add"), (assign, "assign"), (detect, "detect")):
        event = button.click(voice_editor.edit_cast,
                             [gr.State(action), index, version, selection, speaker, lines, gr.State(None),
                              reference, reference_mode, ref_start, ref_end, count], cast_outputs, api_name=False,
                             concurrency_id="edit-voice-cast", concurrency_limit=1,
                             show_progress="minimal" if action == "detect" else "hidden")
        loads.append(event)
    gr.on([source.input, source.clear, video.upload, video.clear, asr.input, model.input], voice_editor.empty_transcript,
          outputs=transcript_outputs, queue=False, cancels=loads, api_name=False, show_progress="hidden")
    gr.on([selection.change, version.change], voice_editor.summary, [index, selection], summary,
          trigger_mode="always_last", preprocess=False, api_name=False, show_progress="hidden")
    select_all.click(None, js="() => window.playDiffusionLines.checkAll(true)", queue=False, api_name=False)
    keep_all.click(None, js="() => window.playDiffusionLines.checkAll(false)", queue=False, api_name=False)
    gr.on([selection.change, version.change, mode.change], preview_choices, [index, selection, mode, audition], audition,
          queue=False, preprocess=False, trigger_mode="always_last", show_progress="hidden")
    form = [source, reference, reference_mode, ref_start, ref_end, mode, start, end, selection, backend, steps, similarity]
    results = [original, converted, full, files]
    revision, order = gr.Number(0, precision=0, visible=False), gr.State({"latest": 0})
    playback = [default_excerpt, comparison, download_default, download_best]
    switch = audition.input(audition_voice_controls, [audition, revision, order], [original, converted, *playback],
                             js="(...args) => window.playDiffusionLines.switchSentence(...args)",
                             queue=False, trigger_mode="always_last", show_progress="hidden")
    switch.then(None, js="() => window.playDiffusionLines.sentenceReady()", queue=False)
    extras = [version, ref_first, ref_last, skip_silence]
    mix_controls = [intelligibility, mix_mode, group_short, seed, mio_context, take_count,
                    ranking, cosy_mode, cosy_guidance, cosy_steps, humaneness_seed, video, binding, cleanup]
    controls = [*form, *extras, *mix_controls]
    gr.on([c.change for c in controls], None, controls, revision, queue=False,
          js=f"(...args) => [window.playDiffusionPreferences.voiceRevision(args.slice(0, {len(controls)}))]")
    review_outputs = [*results, measure, scores, default_full, *playback]
    revision.change(clear_voice_result, [revision, order], review_outputs, queue=False, show_progress="hidden")
    measure.click(measure_voice_similarity, [revision, order], scores, concurrency_id="voice-replace",
                  concurrency_limit=1, api_name=False)
    for button, preview_only in ((preview, True), (convert, False)):
        preview_flag = gr.State(preview_only)
        request = [*form, audition, index, preview_flag, revision, order, *extras, diagnostics, *mix_controls]
        # Direct API calls still return all four results and the status in one response.
        gr.on([], voice_job, request, [*results, job_status], concurrency_id="voice-replace", concurrency_limit=1)
        # Gradio 5 resets show_progress_on to all outputs when the speaker
        # cards re-render. Publish the players and downloads in a silent step.
        staged = gr.State()
        job = button.click(stage_voice_job, request, [staged, job_status], api_name=False,
                           js=f"(...args) => window.playDiffusionPreferences.voiceRequest(args, {len(form)}, {len(extras)}, true, {len(mix_controls)})",
                           show_progress_on=job_status, concurrency_id="voice-replace", concurrency_limit=1)
        published = job.success(publish_voice_controls, [staged, order], review_outputs, queue=False,
                                show_progress="hidden", api_name=False)
        if not preview_only:
            soundtrack = voice_media.bind_exports(source, video, binding, source_codec, revision, order,
                                                  full, default_full, staged, published)
    revision.change(lambda: "Ready to preview or convert.", outputs=job_status, queue=False,
                    show_progress="hidden", api_name=False)
    return {"voice.mode": mode, "voice.backend": backend, "voice.steps": steps, "voice.similarity": similarity,
            "voice.soundtrack": soundtrack, "voice.cleanup": cleanup,
            "voice.intelligibility": intelligibility, "voice.seed": seed, "voice.mix": mix_mode,
            "voice.group_short": group_short, "voice.mio_context": mio_context, "voice.take_count": take_count,
            "voice.ranking": ranking, "voice.cosy_mode": cosy_mode, "voice.cosy_guidance": cosy_guidance,
            "voice.cosy_steps": cosy_steps, "voice.humaneness_seed": humaneness_seed,
            "voice.asr": asr, "voice.whisper_model": model, "voice.detect": automatic,
            "voice.diagnostics": diagnostics, "voice.skip_silence": skip_silence}


def remember_settings(demo, modes, settings):
    fields = []
    for name, component in settings.items():
        field = {"name": name, "initial": component.value}
        if isinstance(component, (gr.Radio, gr.Dropdown)):
            field["choices"] = [value for _, value in component.choices]
        elif isinstance(component, (gr.Slider, gr.Number)):
            field.update(minimum=component.minimum, maximum=component.maximum)
            if isinstance(component, gr.Slider):
                field["step"] = component.step
        fields.append(field)
        event = component.select if isinstance(component, gr.Checkbox) else component.input
        event(None, inputs=component, js=f"(value) => window.playDiffusionPreferences.save({json.dumps(name)}, value)",
              queue=False, api_name=False)
    modes.change(None, js="() => window.playDiffusionPreferences.saveMode()", queue=False, api_name=False)
    demo.load(None, outputs=[modes, *settings.values()],
              js=f"() => window.playDiffusionPreferences.restore({json.dumps(fields)})",
              queue=False, api_name=False)


def inpaint_worker_hint(backend):
    if backend not in INPAINT_WORKERS:
        return gr.update(value="", visible=False)
    if backend == "firered-instruct":
        hint = ("Edits a short clip and uses the Qwen forced aligner to isolate the replacement. "
                "Check the ASR transcript first. Uses the Instruct checkpoint.")
    elif backend == "voicecraft":
        hint = ("Fills a selected interval in English speech. "
                "Review the [VoiceCraft license](https://github.com/jasonppy/VoiceCraft#license) before use.")
    else:
        hint = ("Clones the voice from at least one second of nearby speech and synthesizes the replacement. "
                "Choose Before edit or After edit at a speaker change.")
    return gr.update(visible=True, value=f"{hint} Each replacement fits the original timing. "
                     f"Start the worker with `docker compose up -d --build {backend}`.")


def build_modes(demo):
    with gr.Tabs(selected="inpaint") as modes:
        with gr.Tab("Inpaint", id="inpaint", elem_id="inpaint") as inpaint_tab:
            gr.Markdown("Upload English audio or video and run ASR. Change the wording or select words to "
                        "regenerate, then run the inpainter and export audio or an edited MP4.")

            asr_backend, whisper_model, openai_api_key = transcription_controls()

            with gr.Row():
                audio_input = gr.Audio(label="Upload audio to be modified", sources=["upload", "microphone"],
                                       type="filepath", format=None, elem_id="edit-input-audio")
                with gr.Column():
                    video, video_binding, source_codec = inpaint_media.video_input(audio_input, load_video_audio)

            with gr.Row():
                asr_submit = gr.Button("Run ASR")
                cached_asr = gr.Button("Use cached transcript", visible=False)
            asr_status = gr.Markdown(elem_id="edit-asr-progress")

            with gr.Row():
                with gr.Column():
                    text_input = gr.Textbox(label="Input text from ASR", interactive=False)
                    text_output = gr.Textbox(
                        label="Desired output text",
                        info="Use brackets for another take of the same words, e.g. The [hippogriffs] flew over [the old castle]. "
                             "You can also change the text or select words by timestamp below.",
                    )
                    changed_words = gr.HTML(elem_id="edit-word-table")
                with gr.Column():
                    word_times = gr.JSON(label="Word times from ASR")

            with gr.Row():
                inpaint_backend = gr.Radio(
                    [("PlayDiffusion", "playdiffusion"), ("F5-TTS", "f5-tts"),
                     *((label, key) for key, label in INPAINT_WORKERS.items())],
                    label="Inpainting model", value="playdiffusion", interactive=True,
                    elem_id="edit-inpaint-model", scale=2,
                    info="Switch models without repeating ASR. F5-TTS always fits the original timing.",
                )
                reference_context = gr.Dropdown(
                    [("Both sides", "both"), ("Before edit", "before"), ("After edit", "after")],
                    label="Speaker context", value="both", interactive=True,
                    info="Choose which surrounding speech guides the voice. For the first word of a new speaker, try After edit.",
                )
            worker_hint = gr.Markdown(visible=False, elem_id="edit-worker-hint")
            inpaint_backend.change(inpaint_worker_hint, inpaint_backend, worker_hint, queue=False,
                                   show_progress="hidden", api_name=False)

            repair_alignment = gr.State(None)
            with gr.Group(visible=False) as repair_options:
                with gr.Row():
                    first_word = gr.Dropdown(label="First word to regenerate", choices=[], value=None,
                                             interactive=False, info="Run includes this selection. Click Add selection to choose more.")
                    last_word = gr.Dropdown(label="Last word to regenerate", choices=[], value=None,
                                            interactive=False, info="For a phrase, choose its last word. Leave empty for a single word.")
                    with gr.Column(scale=0, min_width=150):
                        add_words = gr.Button("Add selection", size="sm", interactive=False)
                        clear_words = gr.Button("Clear all", size="sm")
                added = gr.CheckboxGroup(label="Added selections", choices=[], value=[], interactive=True,
                                         visible=False, info="Uncheck to exclude. Clear all also removes brackets from the desired text.")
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

            asr_selection = [audio_input, asr_backend, whisper_model]
            transcript_outputs = [text_input, text_output, word_times]
            cached_event = bind_asr(cached_asr, use_cached_asr, asr_selection, transcript_outputs, asr_status)
            asr_event = bind_asr(asr_submit, run_asr, [*asr_selection, openai_api_key], transcript_outputs, asr_status)
            asr_event.success(
                cache_offer, inputs=asr_selection, outputs=cached_asr,
                show_progress="hidden", api_name=False,
            )
            inpaint_tab.select(cache_offer, asr_selection, cached_asr, show_progress="hidden", api_name=False)
            gr.on(
                triggers=[audio_input.change, asr_backend.change, whisper_model.change],
                fn=cache_offer, inputs=asr_selection, outputs=cached_asr,
                trigger_mode="always_last", show_progress="hidden", api_name=False,
                cancels=[asr_event, cached_event],
            )
            audio_input.change(
                lambda: ("", "", None, ""), inputs=[], outputs=[*transcript_outputs, asr_status],
                queue=False, api_name=False, show_progress="hidden",
            )
            gr.on([local_edit.change, inpaint_backend.change, first_word.change, added.change, text_output.change], None,
                  inputs=[inpaint_backend, local_edit, audio_diagnostics, first_word, added, text_output],
                  outputs=[playdiffusion_options, f5_options, local_edit, audio_diagnostics, preserve_neighbors, keep_video_sync, reference_context],
                  js="""(...args) => window.playDiffusionPreferences.inpaintControls(...args)""",
                  queue=False, api_name=False)
            gr.on([text_input.change, word_times.change, audio_input.change],
                  update_repair_choices, inputs=[audio_input, text_input, word_times, repair_alignment],
                  outputs=[repair_options, first_word, last_word, repair_alignment, added],
                  trigger_mode="always_last", show_progress="hidden", api_name=False)
            first_word.change(None, inputs=first_word, outputs=[last_word, add_words],
                              js="""first => [first == null ? {__type__: "update", interactive: false, value: null}
                                                            : {__type__: "update", interactive: true},
                                              {__type__: "update", interactive: first != null}]""",
                              queue=False, api_name=False)
            selection_inputs = [first_word, last_word, added]
            add_words.click(add_repair_selection, inputs=[audio_input, text_input, word_times, *selection_inputs],
                            outputs=selection_inputs, show_progress="hidden", api_name=False)
            clear_words.click(clear_repair_selections, inputs=text_output, outputs=[*selection_inputs, text_output],
                              show_progress="hidden", api_name=False)
            render_inputs = [text_input, text_output, word_times, audio_input, *inpaint_advanced_options,
                             local_edit, audio_diagnostics, preserve_neighbors, inpaint_backend, first_word, last_word, f5_steps]
            extra_inputs = [keep_video_sync, reference_context, added, video]
            form_inputs = [*render_inputs, *extra_inputs]
            form_names = [name for name in inspect.signature(run_inpainter).parameters
                          if name not in ("revision", "edit_order")]
            # Gradio appends the current output values to the JS arguments.
            # Only the actual inputs identify a particular edit.
            gr.on([component.change for component in form_inputs], None, inputs=form_inputs, outputs=edit_revision,
                  js=f"(...args) => [window.playDiffusionPreferences.editRevision(args, {json.dumps(form_names)})]",
                  queue=False, api_name=False)
            edit_revision.change(clear_edit_result, inputs=[edit_revision, edit_order], outputs=edit_outputs,
                                 queue=False, show_progress="hidden", api_name=False)
            render = inpainter_submit.click(
                run_inpainter, inputs=[*render_inputs, edit_revision, edit_order, *extra_inputs],
                outputs=edit_outputs, js=render_request_js(run_inpainter))
            export_settings = inpaint_media.bind_exports(
                audio_input, video, video_binding, edit_order, edit_review, edit_revision, render,
                audio_output, source_codec)
            inpainter_submit.click(None, outputs=region_downloads, js='() => [{__type__: "update", value: null, visible: false}]',
                                   queue=False, api_name=False)
            edit_selector.input(preview_edit, inputs=[edit_selector, edit_review, audio_input, edit_revision, edit_order, selection_event],
                                outputs=[input_preview, output_preview], trigger_mode="multiple", concurrency_limit=None,
                                js="""(index, review, source, revision) => {
                                    window.playDiffusionSelection = (window.playDiffusionSelection || 0) + 1;
                                    return [index, null, source, revision, null, window.playDiffusionSelection];
                                }""")

            # Queued previews may refer to a previous transcript. Validate the
            # IDs in compare_words before Gradio can reject old dropdown values.
            comparison_inputs = [text_input, text_output, repair_alignment, *selection_inputs]
            gr.on([component.change for component in comparison_inputs], compare_words, comparison_inputs,
                  changed_words, preprocess=False, trigger_mode="always_last", show_progress="hidden")

        with gr.Tab("Text to Speech", id="tts", elem_id="tts"):
            tts_advanced_options, tts_settings = build_tts_tab(audio_input)

        with gr.Tab("Voice Samples", id="voice-samples", elem_id="voice-samples"):
            sample_inputs, bind_samples, sample_settings = sample_editor.controls(
                modes, load_video_audio, find_voice_sentences, preview_reference)

        with gr.Tab("Voice Conversion", id="voice-replace", elem_id="voice-replace") as voice_tab:
            voice_settings = build_voice_tab(voice_tab, audio_input, asr_backend, whisper_model, text_input,
                                             word_times, repair_alignment, video, video_binding, source_codec,
                                             sample_inputs, bind_samples)

        with gr.Tab("Video Dubbing", id="video-dub", elem_id="video-dub"):
            from playdiffusion.video_tab import build_video_tab

            video_settings = build_video_tab()

    settings = {"asr_backend": asr_backend, "whisper_model": whisper_model,
                "inpaint_backend": inpaint_backend, "f5.steps": f5_steps,
                "local_edit": local_edit, "audio_diagnostics": audio_diagnostics,
                "preserve_neighbor_words": preserve_neighbors, "keep_video_sync": keep_video_sync,
                "reference_context": reference_context}
    advanced_names = ("steps", "temperature", "diversity", "guidance", "rescale", "topk", "manual_ratio", "ratio")
    for mode, components in (("inpaint", inpaint_advanced_options), ("tts", tts_advanced_options)):
        settings.update((f"{mode}.{name}", component) for name, component in zip(advanced_names, components, strict=True))
    settings.update(export_settings)
    settings.update(tts_settings)
    settings.update(sample_settings)
    settings.update(voice_settings)
    settings.update(video_settings)
    remember_settings(demo, modes, settings)


if __name__ == '__main__':
    page_id = uuid4().hex
    page_guard = Path(__file__).with_name("page_version.js").read_text(encoding="utf-8")
    scripts = [Path(__file__).with_name(name).read_text(encoding="utf-8")
               for name in ("browser_preferences.js", "waveform_marks.js", "voice_lines.js", "video_lines.js")]
    startup = "() => {" + f"({page_guard})({json.dumps(page_id)});" + "\n".join(f"({script})();" for script in scripts) + "}"
    css = """
    /* Keep Gradio's native Clear event, including for dynamically rendered speakers. */
    .gradio-container :is(.audio-container, #edit-import-video, #voice-import-video, #sample-import-video, #dub-video)
        .icon-button-wrapper button[aria-label="Clear"] {
        width: auto; height: auto; min-height: 28px; padding: 3px 8px; gap: 4px; align-items: center;
        color: var(--body-text-color) !important; background: var(--background-fill-primary);
        border: 1px solid var(--border-color-primary); border-radius: 6px}
    .gradio-container :is(.audio-container, #edit-import-video, #voice-import-video, #sample-import-video, #dub-video)
        .icon-button-wrapper button[aria-label="Clear"]::after {
        content: attr(aria-label); font-size: .8rem; font-weight: 600; line-height: 1.2}
    #wangp-permission {margin: auto; width: min(94vw, 33rem); padding: 1.4rem; border: 0;
        border-radius: 1rem; color: #202630; background: white; font: 1rem/1.5 system-ui, sans-serif}
    #wangp-permission::backdrop {background: rgba(15,23,42,.65)}
    #wangp-permission h2 {font-size: 1.25rem; font-weight: 650}
    #wangp-permission p, #wangp-permission label {display: block; margin: .8rem 0}
    #wangp-permission input {appearance: auto; accent-color: #1f4ca0}
    #wangp-permission a {color: #1f4ca0; text-decoration: underline}
    #wangp-permission form div {display: flex; justify-content: flex-end; gap: .6rem; margin-top: 1.1rem}
    #wangp-permission button {border-radius: .5rem; background: #e9ebee; padding: .6rem .9rem; cursor: pointer}
    #wangp-permission button[value=confirm] {background: #1f4ca0; color: white}
    #wangp-permission button:disabled {opacity: .45; cursor: default}
    #voice-line-values, #sample-line-values {display: none !important}
    #sample-sentences .sample-count {padding: .5rem; font-weight: 600; font-variant-numeric: tabular-nums}
    #dub-speakers, #dub-dialogue {padding: 1rem; gap: .75rem}
    .dub-full-preview video {display: block; width: 100%; max-height: 65vh; margin-top: .5rem;
        background: black; border-radius: var(--block-radius); object-fit: contain}
    #dub-lines .sentence-scroll {max-height: 32rem; overflow: auto; overflow-anchor: none}
    #dub-lines table {width: 100%; color: var(--body-text-color); text-align: left}
    #dub-lines th {position: sticky; top: 0; background: var(--background-fill-secondary); z-index: 1}
    #dub-lines th, #dub-lines td {padding: .5rem; border-bottom: 1px solid var(--border-color-primary)}
    #dub-lines td:nth-child(2) {width: 32%; min-width: 13rem; overflow-wrap: anywhere}
    #dub-lines td:nth-child(4) {width: 38%; min-width: 13rem}
    #dub-lines td:first-child {white-space: nowrap}
    #dub-lines small {font-variant-numeric: tabular-nums; color: var(--body-text-color-subdued)}
    #dub-lines select, #dub-lines button, #dub-lines textarea {
        border: 1px solid var(--border-color-primary); border-radius: .5rem; padding: .5rem;
        background: var(--background-fill-primary); color: var(--body-text-color); appearance: auto}
    #dub-lines select {max-width: 12rem; min-width: 8rem}
    #dub-lines textarea {width: 100%; resize: vertical; font: inherit}
    #dub-lines input {width: 1.2rem; height: 1.2rem; appearance: auto; cursor: pointer}
    #dub-lines tr:has(input:checked) {background: rgba(36,155,130,.09)}
    #dub-lines tr:has(button[aria-pressed=true]) {background: rgba(69,139,230,.16)}
    #dub-report {min-height: 3rem; padding: .5rem; max-height: 18rem; overflow: auto}
    @media (max-width: 760px) {
        #dub-lines thead {display: none}
        #dub-lines tr {display: grid; grid-template-columns: auto 1fr auto; align-items: center}
        #dub-lines td:nth-child(2), #dub-lines td:nth-child(4) {width: auto; grid-column: 1 / -1}
        #dub-lines td:nth-child(2) {grid-row: 1}
        #dub-lines td:nth-child(4) {grid-row: 3}
        #dub-lines td:last-child::before {content: "Dub "}
    }
    #voice-speakers, #voice-sentence-block {padding: 1rem; gap: .75rem}
    .voice-speaker-row {padding: .6rem 0; border-top: 1px solid var(--border-color-primary)}
    :is(#voice-sentences, #sample-sentences) .sentence-scroll {max-height: 32rem; overflow: auto; overflow-anchor: none}
    :is(#voice-sentences, #sample-sentences) table {width: 100%; text-align: left; color: var(--body-text-color)}
    :is(#voice-sentences, #sample-sentences) th {position: sticky; top: 0; background: var(--background-fill-secondary); z-index: 1}
    :is(#voice-sentences, #sample-sentences) td, :is(#voice-sentences, #sample-sentences) th {padding: .55rem; vertical-align: middle;
        border-bottom: 1px solid var(--border-color-primary)}
    :is(#voice-sentences, #sample-sentences) td:nth-child(2) {width: 100%; min-width: 13rem; overflow-wrap: anywhere}
    :is(#voice-sentences, #sample-sentences) td:last-child, :is(#voice-sentences, #sample-sentences) th:last-child {text-align: center}
    :is(#voice-sentences, #sample-sentences) small {font-variant-numeric: tabular-nums; color: inherit; opacity: .8}
    :is(#voice-sentences, #sample-sentences) select, :is(#voice-sentences, #sample-sentences) button {
        border: 1px solid var(--border-color-primary); border-radius: .5rem;
        padding: .5rem .65rem; background: var(--background-fill-primary);
        color: var(--body-text-color); cursor: pointer; white-space: nowrap}
    :is(#voice-sentences, #sample-sentences) select {min-width: 9rem; max-width: 14rem; appearance: auto}
    :is(#voice-sentences, #sample-sentences) input {cursor: pointer; width: 1.15rem; height: 1.15rem; appearance: auto}
    :is(#voice-sentences, #sample-sentences) tr:has(input:checked) {background: rgba(36,155,130,.09)}
    :is(#voice-sentences, #sample-sentences) tr:has(button[aria-pressed=true]) {background: rgba(69,139,230,.16)}
    :is(#voice-sentences, #sample-sentences) button:hover, :is(#voice-sentences, #sample-sentences) button[aria-pressed=true] {border-color: var(--color-accent)}
    @media (max-width: 760px) {
        #sample-sentences thead {display: none}
        #sample-sentences table, #sample-sentences tbody {display: block}
        #sample-sentences tr {display: grid; grid-template-columns: auto minmax(0, 1fr) auto; align-items: center}
        #sample-editor #sample-sentences td:nth-child(2) {grid-column: 1 / -1; grid-row: 1; min-width: 0}
        #sample-editor #sample-sentences td {padding: .4rem .2rem; min-width: 0}
        #sample-editor #sample-sentences select {width: 100%; min-width: 0}
        #sample-sentences td:last-child::before {content: "Use "}
    }
    #voice-progress, #edit-asr-progress, #voice-asr-progress, #sample-progress, #sample-build-progress, #dub-analysis {
        min-height: 4.5rem; padding: .75rem; background: var(--background-fill-secondary)}
    :is(#edit-asr-progress, #voice-asr-progress, #sample-progress, #sample-build-progress, #dub-analysis):has(.wrap.hide):has(.md:empty) {
        min-height: 0; padding: 0; background: transparent}
    #voice-comparison {padding: .75rem; background: var(--background-fill-secondary); font-variant-numeric: tabular-nums}
    #voice-comparison[inert] {visibility: hidden}
    #voice-excerpts[inert] {opacity: .45}
    #voice-similarity .similarity-scroll {max-height: 27rem; overflow: auto}
    #voice-similarity table {width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums}
    #voice-similarity th {position: sticky; top: 0; background: var(--background-fill-secondary)}
    #voice-similarity th, #voice-similarity td {padding: .6rem; text-align: left;
        border-bottom: 1px solid var(--border-color-primary)}
    #voice-similarity td:first-child {min-width: 13rem; overflow-wrap: anywhere}
    #voice-similarity details {font-size: .9em; margin-top: .35rem}
    #voice-similarity summary {cursor: pointer; color: var(--link-text-color)}
    #voice-similarity ol {padding-left: 1.5rem; list-style: decimal}
    #voice-similarity td:nth-child(2) {overflow-wrap: anywhere; min-width: 7rem}
    #voice-similarity tr > :nth-child(n+3) {text-align: right; white-space: nowrap}
    @media (max-width: 700px) {
        #voice-sentences thead {display: none}
        #voice-sentences tr {display: grid; grid-template-columns: auto 1fr auto; align-items: center;
            border-bottom: 1px solid var(--border-color-primary)}
        #voice-sentences td {border: none; padding: .4rem}
        #voice-sentences td:nth-child(2) {grid-column: 1 / -1; grid-row: 1; min-width: 0}
        #voice-sentences select {min-width: 0; width: 100%}
        #voice-sentences td:last-child::before {content: "Convert "; font-size: .85rem}
    }
    #voice-cast table, #edit-word-table table {width: 100%; text-align: left; overflow-wrap: anywhere}
    #voice-cast td, #voice-cast th, #edit-word-table td, #edit-word-table th {
        padding: .45rem .65rem; border-bottom: 1px solid var(--border-color-primary)
    }
    """
    with gr.Blocks(analytics_enabled=False, title="PlayDiffusion", js=startup, css=css) as demo:
        gr.Markdown("## PlayDiffusion")
        build_modes(demo)
    demo.launch(share=os.getenv("GRADIO_SHARE", "False").strip().lower() == "true",
                app_kwargs={"middleware": [Middleware(PageVersion, page=page_id)]})
