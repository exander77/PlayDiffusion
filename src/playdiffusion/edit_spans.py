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


def word_edits(request, alignment, word_times, *, fixed_duration=False):
    """Combine the selected ASR words and real diffs on one pair of transcript timelines."""
    selection = request.regenerate_word_range
    chunks = alignment.alignments[0]
    if selection is None and not fixed_duration:
        return [chunk for chunk in chunks if chunk.type != "equal"]

    if selection is not None:
        word_count = len(alignment.references[0])
        if word_count != len(request.input_text.split()):
            raise ValueError("The normalized transcript does not match the ASR word indices.")
        start, end = selection
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= word_count:
            raise ValueError("The word range must select at least one word inside the ASR transcript.")

    edits = []
    for changed, group in groupby(chunks, key=lambda chunk: chunk.type != "equal"):
        parts = list(group)
        first, last = parts[0], parts[-1]
        left, right = first.ref_start_idx, last.ref_end_idx
        target_left, target_right = first.hyp_start_idx, last.hyp_end_idx
        if not changed:
            if selection is None:
                continue
            left, right = max(left, start), min(right, end)
            if left >= right:
                continue
            target_left += left - first.ref_start_idx
            target_right = target_left + right - left

        # A real phrase replacement (e.g. substitution plus insertion) is one
        # group. Add its selected neighboring words unless there is a pause
        # between the edits. Preserve an explicit selection that spans both.
        touching = edits and edits[-1].ref_end_idx == left and edits[-1].hyp_end_idx == target_left
        if touching and selection is not None and (start < left < end or not has_speech_gap(word_times, left)):
            previous = edits.pop()
            left, target_left = previous.ref_start_idx, previous.hyp_start_idx
        kind = "substitute"
        if left == right:
            kind = "insert"
        elif target_left == target_right:
            kind = "delete"
        edit_type = SelectedWordEdit if selection and left < end and start < right else AlignmentChunk
        edits.append(edit_type(kind, left, right, target_left, target_right))
    if fixed_duration and any(edit.type != "substitute" for edit in edits):
        raise ValueError("F5 requires a fixed-duration replacement. Select the affected words "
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
