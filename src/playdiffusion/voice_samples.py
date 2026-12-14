"""Assemble individual or grouped voice references from checked sentences."""

import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import soundfile as sf


_GAP_SECONDS = .06


def suggest_sentences(plan, speaker, limit):
    """Prefer sustained turns. Reserve room for separators between unrelated cuts."""
    if not plan or speaker not in plan["speakers"]:
        return []
    budget = float("inf") if limit is None else limit
    candidates = [(key, span) for key, (_, span) in plan["sentences"].items()
                  if plan["labels"][key] == speaker]
    chosen, starts, ends = set(), set(), set()
    used = 0.
    for key, (start, end) in sorted(candidates, key=lambda row: row[1][1] - row[1][0], reverse=True):
        length = end - start
        neighbors = int(start in ends) + int(end in starts)
        # A very short fragment may complete an adjacent sentence. Once
        # there's enough speech, avoid adding isolated interjections.
        if length < .6 and not neighbors and used >= 1:
            continue
        # A sentence touching both its neighbors replaces a planned pause.
        cost = length + _GAP_SECONDS * (1 - neighbors) if chosen else length
        if used + cost <= budget + 1e-8:
            chosen.add(key)
            starts.add(start)
            ends.add(end)
            used += cost
    return [key for key, _ in candidates if key in chosen]


def suggest_all(plan, limit):
    """Give each speaker a separate time budget, then restore transcript order."""
    if not plan:
        return []
    chosen = {key for speaker in plan["speakers"] for key in suggest_sentences(plan, speaker, limit)}
    return [key for key in plan["sentences"] if key in chosen]


def _validate_selection(plan, selected):
    if not isinstance(selected, (list, tuple)) or not selected:
        raise ValueError("Choose at least one sentence for the voice sample.")
    if (not plan or any(not isinstance(key, str) or key not in plan["sentences"] for key in selected)
            or len(set(selected)) != len(selected)):
        raise ValueError("Select sentences from the current reference recording.")


def _filename_part(value, fallback):
    clean = re.sub(r"[^\w-]+", "-", value)
    return clean.encode("utf-8")[:64].decode("utf-8", "ignore").strip("-_") or fallback


def build_samples(plan, selected, directory):
    """Build one untrimmed WAV per checked speaker, in reference roster order."""
    _validate_selection(plan, selected)
    groups = {speaker: [] for speaker in plan["speakers"]}
    chosen = set(selected)
    for number, key in enumerate(plan["sentences"], 1):
        if key in chosen:
            label = plan["labels"].get(key)
            if label not in groups:
                raise ValueError(f"Assign a speaker to reference line {number} or uncheck it.")
            groups[label].append((number, key))

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    origin = _filename_part(Path(plan["source"]).stem, "recording")
    samples = {}
    for slot, (speaker, turns) in enumerate(groups.items(), 1):
        if not turns:
            continue
        # A stable slot keeps names unique even if two labels sanitize to the same text.
        name = _filename_part(speaker, "speaker")
        first = turns[0][0]
        suffix = f"line-{first}" if len(turns) == 1 else f"{len(turns)}-lines-from-{first}"
        path = directory / f"{slot:02d}-{name}-{origin}-{suffix}.wav"
        detail = build_sample(plan, [key for _, key in turns], speaker, path)
        samples[speaker] = {"path": str(path), **detail}
    return samples


def zip_samples(samples, destination):
    """Archive only the full WAVs from this batch, without local paths or previews."""
    paths = [Path(sample["path"]) for sample in samples.values()]
    if not paths or any(not re.fullmatch(r"[\w-]+\.wav", path.name) for path in paths):
        raise ValueError("Choose generated WAV samples to download.")
    if len({path.name.casefold() for path in paths}) != len(paths):
        raise ValueError("Each voice sample must have a distinct filename.")
    with ZipFile(destination, "x") as archive:
        for path in paths:
            archive.write(path, arcname=path.name)
    return str(destination)


def build_sample(plan, selected, speaker, destination):
    """Copy only checked speech from one speaker, preserving the original channels."""
    if not plan or speaker not in plan["speakers"]:
        raise ValueError("Choose a reference speaker first.")
    _validate_selection(plan, selected)
    if any(plan["labels"].get(key) != speaker for key in selected):
        raise ValueError("All selected sentences must belong to the chosen reference speaker.")
    if Path(destination).exists() and Path(destination).samefile(plan["source"]):
        raise ValueError("Save the sample separately from the original recording.")

    with sf.SoundFile(plan["source"]) as audio:
        rate = audio.samplerate
        spans = []
        for start, end in sorted(plan["sentences"][key][1] for key in selected):
            if not 0 <= start < end <= len(audio) / rate:
                raise ValueError("Choose sentences inside the reference recording.")
            a, b = round(start * rate), round(end * rate)
            if b <= a or (spans and a < spans[-1][1]):
                raise ValueError("Choose distinct, non-overlapping sentences.")
            spans.append((a, b))

        gap = np.zeros((round(_GAP_SECONDS * rate), audio.channels), dtype=np.float32)
        audible = False
        with sf.SoundFile(destination, "w", rate, audio.channels, subtype="FLOAT", format="WAV") as out:
            # Keep reads bounded to a sentence even for long, contiguous dialogue.
            for i, (start, end) in enumerate(spans):
                audio.seek(start)
                data = audio.read(end - start, dtype="float32", always_2d=True)
                if len(data) != end - start or not np.isfinite(data).all():
                    raise ValueError("The reference recording contains missing or invalid samples.")
                audible = audible or data.mean(axis=1).std() > 1e-5
                # Touching sentences form one continuous clip, with no fade or gap.
                join_left = i > 0 and start > spans[i - 1][1]
                join_right = i + 1 < len(spans) and end < spans[i + 1][0]
                if join_left:
                    out.write(gap)
                fade = min(round(.005 * rate), len(data) // 2)
                if fade and (join_left or join_right):
                    ramp = np.linspace(0, 1, fade, dtype=np.float32)[:, None]
                    if join_left:
                        data[:fade] *= ramp
                    if join_right:
                        data[-fade:] *= ramp[::-1]
                out.write(data)
            if not audible:
                raise ValueError("Choose sentences containing audible speech.")
            return {"count": len(spans), "seconds": out.tell() / rate}
