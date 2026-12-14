from bisect import bisect_right
from dataclasses import dataclass
from itertools import groupby

from jiwer import AlignmentChunk


@dataclass(frozen=True)
class EditSpan:
    """Half-open intervals in seconds on the source and rendered audio timelines."""

    input_start: float
    input_end: float
    output_start: float
    output_end: float


class SelectedWordEdit(AlignmentChunk):
    """An aligned edit that includes the explicitly selected source words."""


def has_speech_gap(word_times, index, limit=0.5):
    """Whether consecutive, validated ASR words at this boundary belong to separate phrases."""
    return (0 < index < len(word_times)
            and word_times[index]["start"] - word_times[index - 1]["end"] > limit + 1e-8)


def selected_word_ranges(request, word_times=None) -> list[tuple[int, int]]:
    """Return the union of the half-open ASR selections, preserving pauses between phrases."""
    ranges = list(request.regenerate_word_ranges)
    if request.regenerate_word_range is not None:
        ranges.append(request.regenerate_word_range)
    if not ranges:
        return []
    word_count = len(request.input_text.split())
    for start, end in ranges:
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= word_count:
            raise ValueError("The word range must select at least one word inside the ASR transcript.")

    return _merge_ranges(ranges, request.input_word_times if word_times is None else word_times)


def _merge_ranges(ranges, word_times):
    """Without a rendering timeline, combine overlaps only."""
    merged = []
    for start, end in sorted(ranges):
        if merged:
            left, right = merged[-1]
            adjacent = start == right and word_times is not None and not has_speech_gap(word_times, start)
            if start < right or adjacent:
                merged[-1] = (left, max(right, end))
                continue
        merged.append((start, end))
    return merged


def _edit_parts(chunks, selections):
    """Yield each transcript change or selected equal span, plus its first intersecting selection."""
    ends = [end for _, end in selections]
    for changed, group in groupby(chunks, key=lambda chunk: chunk.type != "equal"):
        parts = list(group)
        first, last = parts[0], parts[-1]
        left, right = first.ref_start_idx, last.ref_end_idx
        target_left, target_right = first.hyp_start_idx, last.hyp_end_idx
        index = bisect_right(ends, left)
        if changed:
            selected = selections[index] if index < len(selections) and selections[index][0] < right else None
            yield left, right, target_left, target_right, selected
            continue

        # Only equal words have a one-to-one mapping. Earlier changes can
        # shift their positions in the target by an arbitrary number of words.
        shift = target_left - left
        while index < len(selections) and selections[index][0] < right:
            start, end = selections[index]
            a, b = max(left, start), min(right, end)
            yield a, b, a + shift, b + shift, selections[index]
            index += 1


def preview_edits(alignment, ranges) -> list[AlignmentChunk]:
    """Keep distinct adjacent edits in separate rows, even if they will render together."""
    return _combine_edits(alignment.alignments[0], _merge_ranges(ranges, None), None)


def _combine_edits(chunks, selections, word_times):
    edits = []
    for left, right, target_left, target_right, selected in _edit_parts(chunks, selections):
        # A real phrase replacement (e.g. substitution plus insertion) is one
        # group. Add its selected neighboring words unless there is a pause
        # between the edits. Preserve an explicit selection that spans both.
        touching = edits and edits[-1].ref_end_idx == left and edits[-1].hyp_end_idx == target_left
        spans_boundary = selected is not None and selected[0] < left
        edit_type = SelectedWordEdit if selected is not None else AlignmentChunk
        if touching and (spans_boundary or (word_times is not None and not has_speech_gap(word_times, left))):
            previous = edits.pop()
            left, target_left = previous.ref_start_idx, previous.hyp_start_idx
            if isinstance(previous, SelectedWordEdit):
                edit_type = SelectedWordEdit
        kind = "substitute"
        if left == right:
            kind = "insert"
        elif target_left == target_right:
            kind = "delete"
        edits.append(edit_type(kind, left, right, target_left, target_right))
    return edits


def word_edits(request, alignment, word_times, *, fixed_duration=False):
    """Combine selected ASR words and real diffs on one pair of transcript timelines."""
    selections = selected_word_ranges(request, word_times)
    chunks = alignment.alignments[0]
    # A one-sided crop must keep a substitution and any adjacent insertion
    # from the same phrase together, even in variable-duration mode.
    if not selections and not fixed_duration and request.reference_context == "both":
        return [chunk for chunk in chunks if chunk.type != "equal"]

    if selections and len(alignment.references[0]) != len(request.input_text.split()):
        raise ValueError("The normalized transcript does not match the ASR word indices.")

    edits = _combine_edits(chunks, selections, word_times)
    if fixed_duration and any(edit.type != "substitute" for edit in edits):
        raise ValueError("This model requires a fixed-duration replacement. Select the affected words "
                         "and provide replacement text, or use PlayDiffusion for insertions and deletions.")
    if not fixed_duration and word_times:
        for edit in edits:
            if isinstance(edit, SelectedWordEdit) and edit.type == "delete":
                left, right = edit.ref_start_idx, edit.ref_end_idx
                if ((left == 0 or has_speech_gap(word_times, left)) and
                        (right == len(word_times) or has_speech_gap(word_times, right))):
                    raise ValueError("PlayDiffusion needs neighboring speech to render this deletion. "
                                     "Provide replacement text for the isolated phrase.")
    return edits
