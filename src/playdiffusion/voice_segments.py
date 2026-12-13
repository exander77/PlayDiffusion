"""Sentence and phrase selections on an English ASR word timeline."""

from bisect import bisect_right
from math import ceil, isfinite
from numbers import Real
import re

from unidecode import unidecode


_CLOSERS = "\"'”’»)]}"
_OPENERS = "“‘«([{"
_ABBREVIATIONS = {"mr.", "mrs.", "ms.", "dr.", "prof.", "st.", "sr.", "jr.", "e.g.", "i.e."}
_MAX_SECONDS = 15.0


def _key(token):
    return "".join(c for c in unidecode(token).lower() if c.isalnum())


def _seconds(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    try:
        value = float(value)
    except OverflowError:
        return None
    return value if isfinite(value) else None


def _surface_words(text):
    # Word aligners may drop punctuation. Keep the written transcript for
    # labels and attach any separately tokenized punctuation to its word.
    surfaces = []
    prefix = ""
    for token in text.split():
        if _key(token):
            surfaces.append(prefix + token)
            prefix = ""
        elif not surfaces or all(c in _OPENERS for c in token):
            prefix += token
        else:
            surfaces[-1] += token
    if prefix and surfaces:
        surfaces[-1] += prefix
    return surfaces


def _ends_sentence(word):
    word = word.rstrip(_CLOSERS)
    if word.endswith(("!", "?", "…", "...")):
        return True
    if not word.endswith("."):
        return False
    bare = word.lstrip(_OPENERS + _CLOSERS).lower()
    return bare not in _ABBREVIATIONS and not re.fullmatch(r"(?:[a-z]\.)+", bare)


def _part_end(tokens, starts, ends, first, stop):
    length = ends[stop - 1] - starts[first]
    if length <= _MAX_SECONDS:
        return stop
    limit = bisect_right(ends, starts[first] + _MAX_SECONDS, first, stop - 1)
    if limit <= first + 1:
        return first + 1  # A single long-timed word has no internal ASR boundary.
    # Aim for evenly sized parts. Prefer a clause ending or a short pause
    # near that point, then fall back to the closest word boundary.
    target = starts[first] + length / ceil(length / _MAX_SECONDS)
    candidates = range(first + 1, limit + 1)
    breaks = [i for i in candidates if abs(ends[i - 1] - target) <= 3.0 and
              (tokens[i - 1].rstrip(_CLOSERS).endswith((",", ":", ";", "—", "–")) or
               starts[i] - ends[i - 1] >= 0.3 - 1e-8)]
    return min(breaks or candidates, key=lambda i: abs(ends[i - 1] - target))


def _timestamp(seconds):
    minutes, centiseconds = divmod(round(seconds * 100), 6000)
    return f"{minutes}:{centiseconds // 100:02d}.{centiseconds % 100:02d}"


def sentence_choices(text, words, duration):
    """Return (display label, (start, end)) choices, or [] for unusable ASR.

    Boundaries are the times of the first and last word, in recording seconds.
    Only a single ASR word can exceed the 15-second phrase limit.
    """
    duration = _seconds(duration)
    if not isinstance(text, str) or not isinstance(words, (list, tuple)) or not words or duration is None or duration <= 0:
        return []
    tokens = _surface_words(text)
    if len(tokens) != len(words):
        return []
    starts, ends = [], []
    previous_end = 0.0
    for token, entry in zip(tokens, words):
        if not isinstance(entry, dict) or not isinstance(entry.get("word"), str) or _key(token) != _key(entry["word"]):
            return []
        start, end = _seconds(entry.get("start")), _seconds(entry.get("end"))
        if start is None or end is None or not (previous_end <= start < end <= duration + 0.02 and start < duration):
            return []
        starts.append(start)
        ends.append(min(end, duration))
        previous_end = ends[-1]

    choices = []
    first = 0
    for stop, token in enumerate(tokens, start=1):
        if stop < len(tokens) and not _ends_sentence(token) and starts[stop] - ends[stop - 1] < 1.0 - 1e-8:
            continue
        while first < stop:
            part = _part_end(tokens, starts, ends, first, stop)
            start, end = starts[first], ends[part - 1]
            label = f"{_timestamp(start)}–{_timestamp(end)} · {' '.join(tokens[first:part])}"
            choices.append((label, (start, end)))
            first = part
    return choices
