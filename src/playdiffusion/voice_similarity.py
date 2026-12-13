"""Compare saved voice takes to the references used to render them."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import soundfile as sf

from .voice_reference import prepare_reference
from .voice_workflow import _reference_target


@dataclass(frozen=True)
class RenderedLine:
    output: str
    preview: bool
    target: tuple
    speaker: str
    text: str


def rendered_lines(intervals, output, preview, mode, plan, targets, default):
    """Snapshot the resolved routes, including browser edits to individual rows."""
    labels = {}
    if mode == "sentences":
        wanted = set(intervals)
        for number, (key, (label, span)) in enumerate(plan["sentences"].items(), 1):
            if span in wanted:
                speaker = plan.get("labels", {}).get(key, "")
                labels[span] = speaker, f"{number}. {label.partition(' · ')[2] or label}"
    lines = {}
    for span in intervals:
        speaker, text = labels.get(span, ("", "Entire recording" if mode == "entire" else "Time range"))
        if span not in targets:
            speaker = f"{speaker} · Default target" if speaker else "Default target"
        lines[span] = RenderedLine(output, preview, targets.get(span, default), speaker, text)
    return lines


def measure_lines(source, lines, *, limit, skip_silence, progress=None):
    """Score only the selected audio, never the neighbors in a preview WAV."""
    from .speaker_embeddings import _COMPARISON_SECONDS, reference_comparison

    comparisons = {}
    results = {}
    with sf.SoundFile(source) as original, TemporaryDirectory() as tmp:
        rate = original.samplerate
        for i, (span, line) in enumerate(sorted(lines.items())):
            if progress is not None:
                progress(i / len(lines), desc=f"Measuring voice similarity · {i + 1}/{len(lines)}")
            start, end = (round(t * rate) for t in span)
            count = min(end - start, _COMPARISON_SECONDS * rate)
            if count < round(.6 * rate):
                results[span] = "Under 0.6 s"
                continue
            target = _reference_target(len(original) / rate, line.target)
            if target not in comparisons:
                path, interval = target
                try:
                    prepared = prepare_reference(
                        source if interval else path, Path(tmp) / f"target-{len(comparisons)}.wav",
                        interval=interval, limit=limit, skip_silence=skip_silence,
                    )
                except (OSError, ValueError, sf.LibsndfileError):
                    comparisons[target] = None
                else:
                    comparisons[target] = reference_comparison(prepared, local_files_only=False)
            compare = comparisons[target]
            if compare is None:
                results[span] = "Reference unavailable"
                continue
            # The full conversion is on the source clock. A preview has at
            # most three seconds of lead-in, clipped at the recording start.
            offset = min(start, 3 * rate) if line.preview else start
            try:
                with sf.SoundFile(line.output) as take:
                    if take.samplerate != rate or take.channels != original.channels or len(take) < offset + count:
                        results[span] = "Output no longer matches"
                        continue
                    take.seek(offset)
                    final = take.read(count, dtype="float32", always_2d=True)
            except (OSError, sf.LibsndfileError):
                results[span] = "Output unavailable"
                continue
            original.seek(start)
            before = original.read(count, dtype="float32", always_2d=True)
            results[span] = compare(before, None, final, rate) or "Insufficient speech"
    return results
