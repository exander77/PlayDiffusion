"""Turn a reviewed ASR timeline into independent, nonoverlapping dubbing jobs."""

import math
from uuid import uuid4


# CineForge requires 53 frames at 25 fps. The other services accept 1 s,
# except voice conversion, where the minimum is set by the clip extractor.
_MIN = {"cineforge": 53 / 25, "cinedub": 1., "dramabox": 1., "wangp": 1., "cosyvoice": .5}
_MAX = 10.
_EPS = 1e-8


def _validate(rows, duration=math.inf):
    seen = set()
    previous = 0.
    for row in rows:
        if not row["id"] or row["id"] in seen:
            raise ValueError("Duplicate or missing sentence ID. Analyze the recording again.")
        start, end = row["start"], row["end"]
        if not (type(start) in (float, int) and type(end) in (float, int)
                and previous <= start < end <= duration and math.isfinite(end)):
            raise ValueError("Check the sentence timings. Overlapping or out-of-range speech cannot be dubbed.")
        previous = end
        seen.add(row["id"])


def _position(rows, row_id):
    _validate(rows)
    for i, row in enumerate(rows):
        if row["id"] == row_id:
            return i
    raise ValueError("Choose a sentence from the current transcript.")


def _edited(row):
    return row["text"].split() != row["original"].split()


def _timed_words(row):
    words = row["words"]
    previous = row["start"]
    for word in words:
        if not previous <= word["start"] < word["end"] <= row["end"]:
            raise ValueError("Check the word times or try another ASR model before splitting.")
        previous = word["end"]
    if " ".join(w["word"] for w in words).split() != row["original"].split():
        raise ValueError("The timed words do not match the sentence. Try another ASR model.")
    return words


def _part(row, words):
    text = " ".join(w["word"] for w in words)
    return dict(row, start=words[0]["start"], end=words[-1]["end"], words=words, original=text, text=text)


def split_line(rows, row_id, after_word):
    """Split after a one-based word number, preserving each word's exact times."""
    i = _position(rows, row_id)
    row = rows[i]
    if _edited(row):
        raise ValueError("Restore the original text before splitting, then edit each new sentence.")
    words = _timed_words(row)
    if type(after_word) is not int or not 1 <= after_word < len(words):
        raise ValueError("Choose a word before the last word of the sentence.")
    parts = [dict(_part(row, block), id=uuid4().hex) for block in (words[:after_word], words[after_word:])]
    return rows[:i] + parts + rows[i + 1:]


def merge_next(rows, row_id):
    """Merge a speaker's adjacent lines. Never silently select previously kept speech."""
    i = _position(rows, row_id)
    if i + 1 == len(rows):
        raise ValueError("Choose a sentence with a following line.")
    first, second = rows[i:i + 2]
    if first["speaker"] != second["speaker"]:
        raise ValueError("Assign both sentences to the same speaker before merging.")
    if not first["text"].strip() or not second["text"].strip():
        raise ValueError("Enter text for both sentences before merging.")
    if second["end"] - first["start"] > _MAX + _EPS and (_edited(first) or _edited(second)):
        raise ValueError("Keep edited sentences separate when their combined length exceeds 10 seconds.")
    merged = dict(first, id=uuid4().hex, end=second["end"], words=first["words"] + second["words"],
                  original=first["original"] + " " + second["original"],
                  text=first["text"] + " " + second["text"], selected=first["selected"] and second["selected"])
    return rows[:i] + [merged] + rows[i + 2:]


def _split_long(row, minimum):
    """Find word boundaries that fit every part, including the final part."""
    if _edited(row):
        raise ValueError("Edited dialogue exceeds 10 seconds. Restore the original, split it, then edit each part.")
    words = _timed_words(row)
    # Work backwards so an appealing pause cannot strand a single short word.
    # Minimize job count, then prefer pauses and punctuation near balanced cuts.
    costs = {len(words): (0, 0.)}
    cuts = {}
    for i in reversed(range(len(words))):
        start = words[i]["start"]
        remaining = row["end"] - start
        target = remaining / math.ceil(remaining / _MAX)
        for j in range(i + 1, len(words) + 1):
            last = words[j - 1]
            length = last["end"] - start
            if length > _MAX + _EPS:
                break
            if length < minimum - _EPS or j not in costs:
                continue
            natural = (j == len(words) or words[j]["start"] - last["end"] >= .3 - _EPS
                       or last["word"].rstrip('"”’)]}').endswith((",", ".", "!", "?", ":", ";", "…", "—")))
            count, penalty = costs[j]
            score = count + 1, penalty + abs(length - target) + (0 if natural else 1.5)
            if i not in costs or score < costs[i]:
                costs[i], cuts[i] = score, j
    if not words or 0 not in cuts:
        raise ValueError("Cannot fit the timed words into 10-second clips. Split the sentence or try another model.")
    parts = []
    i = 0
    while i < len(words):
        parts.append(_part(row, words[i:cuts[i]]))
        i = cuts[i]
    return parts


def _job(row, speakers):
    name = row["speaker"]
    backend = speakers.get(name, {}).get("backend", "")
    text = " ".join(row["text"].split())
    error = ""
    if not name or name in ("Uncertain", "Unassigned") or name not in speakers:
        error = "Assign a speaker before dubbing this line."
    elif backend not in _MIN:
        error = "Choose a dubbing model for this speaker."
    elif not text:
        error = "Enter dialogue or uncheck this line to keep the original."
    elif backend == "cosyvoice" and _edited(row):
        error = "CosyVoice converts the original performance. Restore the text or choose a scripted model."
    return dict(ids=[row["id"]], start=row["start"], end=row["end"], speaker=name,
                backend=backend, text=text, error=error)


def _nearby(left, right):
    """Automatic grouping must not cross a scene break or consume a kept line."""
    return (right is not None and not right["error"] and left["speaker"] == right["speaker"]
            and left["backend"] == right["backend"]
            and right["start"] - left["end"] <= .75 + _EPS and right["end"] - left["start"] <= _MAX + _EPS)


def _join(left, right):
    return dict(left, ids=left["ids"] + right["ids"], end=right["end"], text=left["text"] + " " + right["text"])


def _pad(job, minimum, rows, first, stop, duration):
    # Use only the gap on this side of the midpoint between adjacent lines.
    # Checkboxes never change that boundary, even during single-line retries.
    left = (rows[first - 1]["end"] + rows[first]["start"]) / 2 if first else 0.
    right = (rows[stop - 1]["end"] + rows[stop]["start"]) / 2 if stop < len(rows) else duration
    length = job["end"] - job["start"]
    spoken = sum(row["end"] - row["start"] for row in rows[first:stop])
    if max(length, minimum) > 2 * spoken + _EPS or right - left < minimum - _EPS:
        return dict(job, error=f"This take has {spoken:.2f} s of speech and cannot safely fit this model's "
                               f"{minimum:g} s minimum. Merge nearby lines from the same speaker or choose "
                               "a model with a shorter minimum.")
    if length >= minimum - _EPS:
        return job
    start = max(left, min(job["start"] - (minimum - length) / 2, right - minimum))
    return dict(job, start=start, end=min(right, start + minimum))


def plan_turns(rows, speakers, duration, *, backup=None):
    """Plan checked lines in video time. A split line can appear in several jobs.

    Job identity includes the interval as well as the ordered list of line IDs.
    Always plan the full selection, then filter by ID for an individual retry.
    """
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Check the recording duration.")
    # The 16 kHz analysis track ends at the nearest sample, which can extend
    # a fraction of a sample past the MP4. Never export beyond the video.
    _validate(rows, duration + .5 / 16000 + _EPS)
    if rows and rows[-1]["end"] > duration:
        last = rows[-1]
        if last["start"] >= duration:
            raise ValueError("The final line starts outside the video.")
        words = [dict(w, end=min(w["end"], duration)) for w in last["words"]]
        rows = [*rows[:-1], dict(last, end=duration, words=words)]
    jobs = [_job(row, speakers) if row["selected"] else None for row in rows]
    turns = []
    i = 0
    while i < len(jobs):
        first = i
        job = jobs[i]
        i += 1
        if job is None:
            continue
        if job["error"]:
            turns.append(job)
            continue
        minimum = _MIN[job["backend"]]
        if job["end"] - job["start"] > _MAX + _EPS:
            try:
                turns.extend(_job(part, speakers) for part in _split_long(rows[first], minimum))
            except ValueError as exc:
                turns.append(dict(job, error=str(exc)))
            continue

        while job["end"] - job["start"] < minimum - _EPS and i < len(jobs) and _nearby(job, jobs[i]):
            job = _join(job, jobs[i])
            i += 1
        # A short reply at the end of a run can instead join the preceding line.
        if (job["end"] - job["start"] < minimum - _EPS and first and jobs[first - 1]
                and rows[first - 1]["end"] - rows[first - 1]["start"] <= _MAX + _EPS
                and job["start"] - rows[first - 1]["end"] <= .75 + _EPS
                and turns and not turns[-1]["error"] and _nearby(turns[-1], job)):
            job = _join(turns.pop(), job)
            first = i - len(job["ids"])
        planned = _pad(job, minimum, rows, first, i, duration)
        if (planned["error"] and backup in _MIN and _MIN[backup] < minimum
                and job["end"] - job["start"] < minimum):
            # Conversion cannot reproduce a script edit. A scripted backup
            # gets the same reviewed text, reference and delivery settings.
            if backup == "cosyvoice" and any(_edited(row) for row in rows[first:i]):
                planned["error"] += " CosyVoice 3 cannot change the words. Choose a scripted backup."
            else:
                alternate = _pad(job, _MIN[backup], rows, first, i, duration)
                if not alternate["error"]:
                    planned = dict(alternate, backend=backup, fallback_from=job["backend"])
                else:
                    planned["error"] += f" The backup also needs at least {_MIN[backup]:g} s."
        turns.append(planned)
    return turns
