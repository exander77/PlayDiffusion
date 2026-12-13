"""Recording-specific speaker labels and reference assignments for the voice editor."""

from uuid import uuid4

from .voice_speakers import UNCERTAIN, speaker_selection
from .voice_workflow import time_range


UNASSIGNED = "Unassigned"


def new_cast(index, labels=None):
    """Keep the original sentence IDs and timings across all speaker edits."""
    sentences = index["sentences"]
    if labels is None:
        labels = dict.fromkeys(sentences, UNASSIGNED)
    if labels.keys() != sentences.keys():
        raise ValueError("The speaker labels do not match this transcript.")
    names = dict.fromkeys(labels[key] for key in sentences)
    return {**index, "labels": labels, "speakers": [s for s in names if s not in (UNCERTAIN, UNASSIGNED)],
            "targets": {}, "version": uuid4().hex}


def check_cast(plan, version):
    if not plan:
        raise ValueError("Load a transcript first.")
    if plan["version"] != version:
        raise ValueError("The speaker assignments changed. Review the current sentences and try again.")


def _speaker_name(plan, name, replacing=None):
    name = " ".join(name.split()) if isinstance(name, str) else ""
    if not name or len(name) > 60:
        raise ValueError("Enter a speaker name of 1–60 characters.")
    used = {speaker.casefold() for speaker in plan["speakers"] if speaker != replacing}
    if name.casefold() in used or name.casefold() in (UNCERTAIN.casefold(), UNASSIGNED.casefold()):
        raise ValueError("Choose a different name for this speaker.")
    return name


def add_speaker(plan, name=None):
    if name is None or name == "":
        used = {speaker.casefold() for speaker in plan["speakers"]}
        number = 1
        while f"speaker {number}" in used:
            number += 1
        name = f"Speaker {number}"
    else:
        name = _speaker_name(plan, name)
    return {**plan, "speakers": [*plan["speakers"], name], "version": uuid4().hex}


def rename_speaker(plan, speaker, name):
    """Keep the same speaker slot, sentences and reference under the new name."""
    if speaker not in plan["speakers"]:
        raise ValueError("Choose a speaker first.")
    name = _speaker_name(plan, name, replacing=speaker)
    if name == speaker:
        return plan
    names = plan["speakers"].copy()
    names[names.index(speaker)] = name
    labels = {key: name if label == speaker else label for key, label in plan["labels"].items()}
    targets = plan["targets"].copy()
    if speaker in targets:
        targets[name] = targets.pop(speaker)
    return {**plan, "speakers": names, "labels": labels, "targets": targets, "version": uuid4().hex}


def move_lines(plan, selected, lines, speaker):
    """Moved sentences inherit their new speaker's decision. Leave other overrides alone."""
    if (speaker != UNCERTAIN and speaker not in plan["speakers"]) or not lines:
        raise ValueError("Choose a speaker and at least one sentence to assign.")
    chosen = set(selected or ())
    if not (chosen | set(lines)).issubset(plan["sentences"]):
        raise ValueError("These selections belong to an older transcript.")
    labels = plan["labels"].copy()
    for key in lines:
        if labels[key] != speaker or speaker == UNCERTAIN:
            labels[key] = speaker
            if speaker in plan["targets"]:
                chosen.add(key)
            else:
                chosen.discard(key)
    updated = {**plan, "labels": labels, "version": uuid4().hex}
    return updated, [key for key in plan["sentences"] if key in chosen]


def set_speaker_target(plan, selected, speaker, convert, reference, mode, start, end):
    if speaker not in plan["speakers"]:
        raise ValueError("Choose a speaker first.")
    targets = plan["targets"].copy()
    if not convert:
        targets.pop(speaker, None)
    elif mode == "source":
        targets[speaker] = (None, time_range(plan["source"], start, end or None))
    elif reference:
        targets[speaker] = (reference, None)
    else:
        raise ValueError("Upload a target voice or choose a source range for this speaker first.")
    if speaker in plan["labels"].values():
        selected = speaker_selection(plan, plan["labels"], selected, speaker, convert)
    return {**plan, "targets": targets, "version": uuid4().hex}, selected or []


def sentence_targets(plan, selected):
    """Only explicit bindings override the current reference for manually checked lines."""
    targets = {}
    for key in selected:
        label = plan["labels"][key]
        if label in plan["targets"]:
            targets[plan["sentences"][key][1]] = plan["targets"][label]
    return targets
