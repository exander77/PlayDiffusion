"""Choose disjoint excerpts on the original timeline for local speech edits."""

from dataclasses import dataclass

from jiwer import AlignmentChunk


@dataclass
class EditWindow:
    # Word indices are half-open in both transcripts.
    ref_start: int
    ref_end: int
    hyp_start: int
    hyp_end: int
    edits: list[AlignmentChunk]
    split: bool = False

    def samples(self, times, rate, frames, side):
        """Include half of the adjoining pauses, up to 0.5 s, on permitted sides."""
        left, right = self.ref_start, self.ref_end
        first, last = times[left]["start"], times[right - 1]["end"]
        previous = times[left - 1]["end"] if left else 0
        following = times[right]["start"] if right < len(times) else frames / rate
        if side != "after":
            first = 0 if not left and first <= .5 else first - min(.5, (first - previous) / 2)
        if side != "before":
            if right == len(times) and following - last <= .5:
                last = following
            else:
                last += min(.5, (following - last) / 2)
        elif self.edits[-1].type == "insert" and right < len(times):
            # Insertions are anchored at the following word, even across a pause.
            last = following
        return round(rate * first), round(rate * last)


def plan_windows(edits, times, context, side="both"):
    """Keep local edits together where possible without chaining across a recording."""
    windows = []
    for index, edit in enumerate(edits):
        left, right = edit.ref_start_idx, edit.ref_end_idx
        start = times[left]["start"] if left < len(times) else times[-1]["end"]
        end = times[right - 1]["end"] if right > left else start
        lower, upper = max(0, left - context), min(len(times), right + context)
        # A directional edit gets its own crop. A second edit must not bring
        # the excluded speaker back into the reference audio or the prompt.
        if side == "before":
            upper = right
            if index:
                lower = max(lower, edits[index - 1].ref_end_idx)
        elif side == "after":
            lower = left
            if index + 1 < len(edits):
                upper = min(upper, edits[index + 1].ref_start_idx)
        while left > lower and start - times[left - 1]["start"] <= 5:
            left -= 1
        while right < upper and times[right]["end"] - end <= 5:
            right += 1
        if ((side == "before" and left == edit.ref_start_idx) or
                (side == "after" and right == edit.ref_end_idx)):
            raise ValueError(f"No unchanged speech {side} the edit at {start:.2f}s is within the "
                             "reference window. Choose Both sides or the opposite side.")
        if left == right:
            return None

        prior = windows[-1] if windows else None
        split = False
        if prior and left < prior.ref_end:
            previous = prior.edits[-1]
            merged_end = max(prior.ref_end, right)
            duration = times[merged_end - 1]["end"] - times[prior.ref_start]["start"]
            if duration > 15 and previous.ref_end_idx < edit.ref_start_idx:
                # Split only between edits. A single phrase can exceed the
                # limit and must retain its full target text and time budget.
                middle = (previous.ref_end_idx + edit.ref_start_idx) // 2
                left = max(left, min(prior.ref_end, middle))
                prior.ref_end = left
                prior.hyp_end = previous.hyp_end_idx + left - previous.ref_end_idx
                prior.split = split = True
            else:
                prior.ref_end = merged_end
                prior.hyp_end = edit.hyp_end_idx + merged_end - edit.ref_end_idx
                prior.edits.append(edit)
                continue
        hyp_left = edit.hyp_start_idx - (edit.ref_start_idx - left)
        hyp_right = edit.hyp_end_idx + (right - edit.ref_end_idx)
        windows.append(EditWindow(left, right, hyp_left, hyp_right, [edit], split))
    return windows
