"""Square-bracket pronunciation selections in the desired transcript."""

import re
from bisect import bisect_left, bisect_right


def escape_brackets(text: str) -> str:
    """Make literal transcript text safe to prefill in the editable field."""
    return text.replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")


def parse_brackets(text: str) -> tuple[str, list[tuple[int, int]]]:
    """Strip markup and return half-open word indices in the cleaned target text."""
    if not any(char in text for char in "[]\\"):
        return text, []

    chars = []
    spans = []
    start = None
    stream = iter(text)
    for char in stream:
        if char == "\\":
            escaped = next(stream, "")
            if escaped not in ("[", "]", "\\"):
                chars.append("\\")
            chars.append(escaped)
        elif char == "[":
            if start is not None:
                raise ValueError("Nested brackets are not supported. Use separate [word] or [phrase] selections.")
            start = len(chars)
        elif char == "]":
            if start is None:
                raise ValueError("Unexpected closing bracket. Add a matching [ or escape the literal bracket as \\].")
            spans.append((start, len(chars)))
            start = None
        else:
            chars.append(char)
    if start is not None:
        raise ValueError("Unclosed bracket. Finish the selection with ] or escape the literal bracket as \\[.")

    clean = "".join(chars)
    if not spans:
        return clean, []

    # Match the whitespace tokenization used for ASR indices. Punctuation next
    # to a bracket, as in “[two words],” belongs to the same timed word.
    words = list(re.finditer(r"\S+", clean))
    ranges = []
    for start, end in spans:
        if not any(char.isalnum() for char in clean[start:end]):
            raise ValueError("Each bracketed selection must contain at least one word.")
        first = bisect_right(words, start, key=lambda match: match.end())
        stop = bisect_left(words, end, key=lambda match: match.start())
        prefix = clean[words[first].start():start]
        suffix = clean[end:words[stop - 1].end()]
        if any(char.isalnum() for char in prefix + suffix):
            raise ValueError("Put brackets around whole words, for example [hippogriffs].")
        ranges.append((first, stop))
    return clean, ranges


def source_ranges(alignment, target_ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Map each bracketed phrase back to its original ASR occurrence.

    A phrase can span changes in word count. Keep the first through last
    aligned source words together, including any interior deletions. A pure
    insertion has no recorded word to select and is already a transcript edit.
    """
    chunks = alignment.alignments[0]
    ranges = []
    for start, end in target_ranges:
        index = bisect_right(chunks, start, key=lambda chunk: chunk.hyp_end_idx)
        left = None
        while index < len(chunks) and chunks[index].hyp_start_idx < end:
            chunk = chunks[index]
            index += 1
            if chunk.type in ("insert", "delete"):
                continue
            # Jiwer pairs words one-to-one in equal and substitute chunks.
            if left is None:
                left = chunk.ref_start_idx + max(0, start - chunk.hyp_start_idx)
            right = chunk.ref_end_idx - max(0, chunk.hyp_end_idx - end)
        if left is not None:
            ranges.append((left, right))
    return ranges
