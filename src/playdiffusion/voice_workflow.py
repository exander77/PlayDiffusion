"""Recording-bound sentence selection and target speech for voice replacement."""

import math
from functools import partial
from os import fspath
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import soundfile as sf

from .voice_replace import replace_voice
from .voice_reference import prepare_reference
from .voice_segments import sentence_choices


def sentence_index(source, text, words):
    """Keep the original timing on the server and invalidate old dropdown values."""
    phrases = sentence_choices(text, words, sf.info(source).duration)
    if not phrases:
        raise ValueError("No usable sentence timings. Try another ASR model or select a time range.")
    key = uuid4().hex
    return {"source": source, "sentences": {f"{key}-{i}": item for i, item in enumerate(phrases)}}


def time_range(path, start, end):
    return _checked_range(sf.info(path).duration, start, end)


def _checked_range(duration, start, end):
    start = 0 if start is None else start
    end = duration if end is None else end
    if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end <= duration):
        raise ValueError(f"Choose a start and end within the recording (0–{duration:.3f} seconds).")
    return start, end


def selected_ranges(source, mode, start, end, index, selected, audition):
    if not source:
        raise ValueError("Upload a source recording first.")
    if mode == "entire":
        interval = time_range(source, 0, None)
        return [interval], interval
    if mode == "range":
        interval = time_range(source, start, end)
        return [interval], interval
    if mode != "sentences" or not selected or not index or index["source"] != source:
        raise ValueError("Run ASR or load a transcript, then select at least one sentence. You can also choose Time range.")
    choices = index["sentences"]
    if not all(key in choices for key in selected):
        raise ValueError("These selections belong to an older transcript. Select the sentences again.")
    intervals = sorted({choices[key][1] for key in selected})
    return intervals, choices[audition][1] if audition in selected else intervals[0]


def _reference_target(duration, target):
    """Canonicalize target references so all turns of one speaker share a converter."""
    if not isinstance(target, (tuple, list)) or len(target) != 2:
        raise ValueError("Provide a target voice for each selected sentence.")
    reference, interval = target
    if interval is not None:
        if not isinstance(interval, (tuple, list)) or len(interval) != 2:
            raise ValueError("Choose a start and end for the target voice.")
        return None, _checked_range(duration, *interval)
    if not reference:
        raise ValueError("Upload a target voice or choose a reference from the source recording.")
    return fspath(reference), None


def convert_selection(source, intervals, backend, engine_factory, reference, *,
                      source_reference=None, preview=False, steps=30, similarity=.7, preview_files=None,
                      targets=None, progress=None, scope=None, capture=None, skip_silence=True,
                      intelligibility=0., mix_mode="auto", group_short=True, seed=-1, mio_context=False,
                      take_count=1, take_reports=None, default_patches=None, default_previews=None,
                      cosy_mode="standard", cosy_guidance=.7, cosy_steps=10, ranking="classic", humaneness_seed=0,
                      cleanup="off"):
    """Render the selected turns on one timeline, reusing each target once prepared.

    Optional targets map an original interval to (reference_path, source_range).
    Unmapped intervals use the default reference. A preview is already blended
    with the recording and needs no additional model call in the final mix.
    If supplied, progress(fraction, description) reports stages from 0 to 1.
    An optional capture callback receives the original and final samples of
    each selection, plus the pre-mix waveform for newly synthesized speech.
    Pass an empty default_patches dict for first-take PCM keyed by frame in
    the returned recording. Only turns where a different take won need patches.
    """
    if take_count not in (1, 2, 3):
        raise ValueError("Choose one, two or three voice takes.")
    take_count = int(take_count)
    if ranking not in ("classic", "balanced", "words"):
        raise ValueError("Choose a supported take ranking method.")
    if cosy_mode not in ("standard", "advanced", "references", "acoustic"):
        raise ValueError("Choose a supported CosyVoice mode.")
    cleaner = None
    if cleanup != "off":
        from .voice_cleanup import VoiceCleaner

        cleaner = VoiceCleaner(cleanup)
    controls = {}
    if backend == "seed-vc":
        controls.update(steps=steps, similarity=similarity, intelligibility=intelligibility)
        if seed != -1:
            controls["seed"] = seed
    elif backend == "miocodec" and mio_context:
        controls["reference_context"] = True
    elif backend == "humaneness":
        controls["humaneness_seed"] = humaneness_seed
    elif backend == "cosyvoice" and cosy_mode != "standard":
        controls.update(cosy_guidance=cosy_guidance, cosy_steps=cosy_steps)
    service = backend != "playdiffusion"
    if service:
        from .voice_service import SERVICES, ServiceVoiceConverter

        if backend not in SERVICES:
            raise ValueError("Unknown voice conversion model.")
        name = SERVICES[backend].name
        limit = SERVICES[backend].reference_seconds
    else:
        name, limit = "PlayDiffusion", None

    def report(fraction, desc):
        if progress is not None:
            progress(fraction, f"{name} · {desc}")

    report(0.0, f"Checking {scope or 'selected sentences'}")
    info = sf.info(source)
    default = (reference, source_reference)
    routes = {}
    for interval in intervals:
        span = tuple(interval)
        if not preview and preview_files and preview_files.get(span):
            continue
        target = targets.get(span, default) if targets is not None else default
        routes[span] = _reference_target(info.duration, target)
    # Reserve the first 15% for target preparation when any takes are new.
    def mix_progress(fraction, desc):
        report(.15 + .85 * fraction if routes else fraction, desc)

    options = dict(progress=mix_progress, service=service, scope=scope) if progress is not None else {}
    options["mix_mode"] = mix_mode
    if cleaner is not None:
        options["cleaner"] = cleaner
    options["group_short"] = group_short
    if default_patches is not None:
        options.update(default_patches=default_patches, default_previews=default_previews)
    # Limit extra renders to individual lines and short excerpts.
    multi = {span: target for span, target in routes.items() if take_count > 1 and span[1] - span[0] <= 15}
    multi_targets = set(multi.values())
    comparisons = {}
    word_check = None
    if multi and ranking == "words":
        from .voice_word_check import make_word_check

        word_check = make_word_check()
    if take_reports is None:
        take_reports = {}
    if capture is not None:
        settings = {"skip_reference_silence": skip_silence, "mix_mode": mix_mode}
        if cleaner is not None:
            settings["cleanup"] = cleanup
        if take_count > 1:
            settings["ranking"] = ranking
        if backend == "cosyvoice":
            settings.update(cosy_mode=cosy_mode, **controls)
        if backend == "humaneness":
            settings.update(controls)
        if backend in ("playdiffusion", "seed-vc"):
            settings["group_short"] = group_short
        if service:
            settings["model_sample_rate_hz"] = SERVICES[backend].rate
        if backend == "seed-vc":
            settings.update(steps=int(steps), similarity=float(similarity),
                            intelligibility=float(intelligibility), convert_style=False)
            if seed != -1:
                settings["seed"] = seed
        if backend == "vevo2":
            settings.update(pitch_shift=False, mode="fm")
        if backend == "miocodec":
            settings["reference_context"] = mio_context
        # Identify shared targets within this run without persisting reference
        # audio, local file paths, or speaker names.
        reference_details = {}

        def capture_turn(number, **audio):
            span = tuple(intervals[number - 1])
            route = routes.get(span)
            generation = {**settings, **reference_details.get(route, {})}
            if span in take_reports:
                report = take_reports[span]
                generation.update(report["candidates"][report["selected"] - 1]["overrides"])
                generation["take_selection"] = report
            if route in comparisons and audio["raw_render"] is not None:
                scores = comparisons[route](
                    audio["original"], audio["raw_render"], audio["final"], audio["rate"],
                )
                if scores:
                    audio["speaker_similarity"] = scores
            capture(number, backend=backend, settings=generation, **audio)

        options["capture"] = capture_turn
    if not routes:
        return replace_voice(source, intervals, None, preview_files=preview_files, **options)
    if cleaner is not None:
        report(.01, f"Checking {cleaner.name} cleanup worker")
        cleaner.check_available()
    if not service:
        report(.02, "Loading voice converter")
        from .voice_native import NativeVoiceConverter

        if info.samplerate < 16000:
            raise ValueError("PlayDiffusion requires source audio at 16 kHz or higher.")

    with TemporaryDirectory() as tmp:
        references = {}
        targets_in_use = dict.fromkeys(routes.values())
        total = len(targets_in_use)
        for number, target in enumerate(targets_in_use, 1):
            report(.03 + .03 * (number - 1) / total, f"Checking target voice {number}/{total}")
            path, interval = target
            details = {"target_number": number, "reference_source": "recording" if interval else "upload"}
            path = prepare_reference(source if interval else path, Path(tmp) / f"reference-{number}.wav",
                                     interval=interval, limit=limit, skip_silence=skip_silence, details=details)
            if not service:
                with sf.SoundFile(path) as audio:
                    if not any(np.isfinite(block).all() and block.mean(axis=1).std() > 1e-5
                               for block in audio.blocks(blocksize=audio.samplerate, dtype="float32", always_2d=True)):
                        raise ValueError("Choose a reference with audible speech.")
            if capture is not None:
                reference_details[target] = details
            if target in multi_targets:
                from .speaker_embeddings import reference_comparison

                comparisons[target] = reference_comparison(path, local_files_only=False)
            elif capture is not None:
                try:
                    from .speaker_embeddings import reference_comparison
                except ImportError:
                    pass  # The HTTP-only client can run without PyTorch.
                else:
                    comparisons[target] = reference_comparison(path)
            references[target] = path
        if not service:
            report(.06, "Loading voice encoder")
            engine = engine_factory()
        factory = partial(ServiceVoiceConverter, backend) if service else partial(NativeVoiceConverter, engine)
        prepared, plans = {}, {}
        for number, (key, path) in enumerate(references.items(), 1):
            report(.06 + .09 * (number - 1) / total, f"Preparing target voice {number}/{total}")
            prepared[key] = factory(path, **controls)
            if key in multi_targets:
                from .voice_ranking import TakePlan
                from .voice_variants import variants

                directory = Path(tmp) / f"variants-{number}"
                directory.mkdir()
                choices = variants(backend, prepared[key], factory, path, controls, take_count, directory,
                                   cosy_mode=cosy_mode)
                if len(choices) > 1:
                    plans[key] = TakePlan(choices, comparisons[key], balanced=ranking != "classic",
                                          word_check=word_check)
        if plans:
            options["take_plans"] = {span: plans[key] for span, key in multi.items() if key in plans}
            options["take_reports"] = take_reports
        converters = {span: prepared[target] for span, target in routes.items()}
        return replace_voice(source, intervals, converters, preview=preview, preview_files=preview_files, **options)
