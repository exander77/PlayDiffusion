"""Session-local video dialogue, speaker settings and finished takes."""

import hashlib
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from . import audio_diagnostics, video_clip, video_engine, video_plan
from .voice_reference import prepare_reference
from .voice_speakers import UNCERTAIN

MODELS = video_engine.MODELS


def _speaker(name, backend):
    return dict(name=name, backend=backend, direction="", upload=None, mode="upload", first=None, last=None)


def new_project(path, track, duration, rows, names, backend):
    if not rows:
        raise ValueError("No timed dialogue was found. Use the manual clip editor for a silent scene.")
    if backend not in MODELS:
        raise ValueError("Choose a supported dubbing model.")
    return dict(id=uuid4().hex, version=uuid4().hex, path=path, track=track, duration=duration,
                rows=rows, speakers={name: _speaker(name, backend) for name in names or ["Speaker 1"]})


def edited_project(project, path, values, controls):
    """Treat the browser as a source of edits only. Timing, IDs and files belong to the server."""
    if not project or path != project["path"]:
        raise ValueError("Analyze this video first.")
    try:
        version, edits = json.loads(values)
        if version != project["version"] or len(edits) != len(project["rows"]):
            raise ValueError
        rows = []
        for original, (key, speaker, text, checked) in zip(project["rows"], edits, strict=True):
            if (key != original["id"] or not isinstance(text, str) or type(checked) is not bool
                    or speaker not in project["speakers"] and speaker != UNCERTAIN):
                raise ValueError
            rows.append(dict(original, speaker=speaker, text=text.strip(), selected=checked and speaker != UNCERTAIN))
    except (TypeError, ValueError, KeyError) as error:
        raise ValueError("The dialogue changed. Review the current sentences and try again.") from error

    if len(controls) != 7 * len(project["speakers"]):
        raise ValueError("The speaker list changed. Check the speaker settings.")
    speakers = {}
    names = {UNCERTAIN.casefold()}
    for i, key in enumerate(project["speakers"]):
        name, backend, direction, mode, upload, first, last = controls[i * 7:i * 7 + 7]
        name = " ".join((name or "").split())
        if not name or len(name) > 60 or name.casefold() in names:
            raise ValueError("Give each speaker a unique name of 1–60 characters. Uncertain is reserved.")
        names.add(name.casefold())
        if backend not in MODELS or mode not in ("upload", "sentences"):
            raise ValueError("Check each speaker's model and reference settings.")
        speakers[key] = dict(name=name, backend=backend, direction=(direction or "").strip(),
                             mode=mode, upload=upload, first=first, last=last)
    return dict(project, rows=rows, speakers=speakers)


def restructure(project, action, focus, after, backend):
    rows = project["rows"]
    speakers = project["speakers"].copy()
    if action == "add":
        n = len(speakers) + 1
        used = {speaker["name"].casefold() for speaker in speakers.values()}
        while f"Speaker {n}" in speakers or f"speaker {n}" in used:
            n += 1
        name = f"Speaker {n}"
        speakers[name] = _speaker(name, backend)
    elif action == "split":
        rows = video_plan.split_line(rows, focus, after)
    elif action == "merge":
        rows = video_plan.merge_next(rows, focus)
    else:
        raise ValueError("Unknown dialogue action.")
    # Keep reference boundaries even when the contributing lines are split or merged.
    return dict(project, rows=rows, speakers=speakers, version=uuid4().hex)


def _reference_range(project, speaker):
    start, end = speaker["first"], speaker["last"]
    if end is None:
        end = next((r["end"] for r in project["rows"] if r["start"] == start), None)
    return start, end


def _reference(project, speaker, folder):
    if speaker["mode"] == "upload":
        return speaker["upload"]
    start, end = _reference_range(project, speaker)
    if start is None:
        raise ValueError("Choose the first sentence for this voice reference.")
    if end is None or not 0 <= start < end <= project["duration"] + .001 or end - start > 300:
        raise ValueError("Choose a reference from one or more consecutive sentences, up to five minutes.")
    return prepare_reference(project["track"], folder / "reference.wav", interval=(start, end), skip_silence=False)


def jobs_for(project, options, *, backup=None):
    rows, speakers = project["rows"], project["speakers"]
    if not any(row["selected"] for row in rows):
        raise ValueError("No lines selected. Check Dub beside a sentence or use Select speaker.")
    jobs = video_plan.plan_turns(rows, speakers, project["duration"], backup=backup)
    numbers = {row["id"]: str(index) for index, row in enumerate(rows, 1)}
    references = {key: (s["upload"] if s["mode"] == "upload" else _reference_range(project, s))
                  for key, s in speakers.items()}
    for job in jobs:
        speaker = speakers[job["speaker"]]
        # A seed change only affects new takes. Keep every other approved performance.
        signature = (project["id"], job, references[job["speaker"]], speaker["direction"], options)
        job["key"] = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
        lines = ", ".join(numbers[key] for key in job["ids"])
        job["label"] = (f"#{lines} · {speaker['name']} · {job['start']:.2f}–{job['end']:.2f} s"
                        f" · {MODELS[job['backend']]}")
        if job.get("fallback_from"):
            job["label"] += f" (backup for {MODELS[job['fallback_from']]})"
    return jobs


class DubDiagnostics:
    """Keep opt-in measurements independent of take identity and generation success."""

    def __init__(self, project, options):
        self.project = project
        self.options = options
        self.directory = audio_diagnostics.new_capture_directory()
        self.saved = self.attempted = 0
        self.rows = {r["id"]: dict(number=n, start_seconds=r["start"], end_seconds=r["end"],
                                    text=r["original"]) for n, r in enumerate(project["rows"], 1)}

    def save(self, job, take, *, source=None, reused=False, failure=None):
        self.attempted += 1
        if not self.directory:
            return
        try:
            speaker = self.project["speakers"][job["speaker"]]
            metadata = dict(
                workflow="transcript", backend=job["backend"], fallback_from=job.get("fallback_from"),
                speaker=speaker["name"], original_lines=[self.rows[key] for key in job["ids"]],
                text=job["text"], direction=speaker["direction"], reference_mode=speaker["mode"],
                start_seconds=job["start"], end_seconds=job["end"], seed=take["seed"],
                reused=reused, face_frames=take.get("face_frames"), **self.options,
                status="failed" if failure else "ready" if take.get("mixed") else "fit_failed",
            )
            # Arbitrary worker errors can contain private paths or signed URLs.
            if failure:
                metadata["error_type"] = type(failure).__name__
            with TemporaryDirectory() as work:
                folder = Path(work)
                if reused:
                    source = video_clip.extract_selection_audio(self.project["path"], job["start"], job["end"], folder)
                target = None
                if source and take.get("mixed"):
                    try:
                        reference = _reference(self.project, speaker, folder)
                        if reference:
                            limit = 3 if job["backend"] == "cinedub" else 10
                            target = prepare_reference(reference, folder / "target.wav", limit=limit,
                                                       skip_silence=self.options.get("skip_silence", True))
                    except (OSError, RuntimeError, ValueError):
                        # A missing reference must not discard a cached audio comparison.
                        pass
                if audio_diagnostics.save_dub_capture(
                        self.directory, self.attempted, metadata=metadata, original=source,
                        raw=take.get("raw"), fitted=take.get("mixed"), reference=target):
                    self.saved += 1
        except Exception as exc:
            print(f"Could not capture dubbing diagnostics ({type(exc).__name__})", flush=True)

    def summary(self):
        if not self.saved:
            return "Could not save dubbing diagnostics. Check the diagnostics folder permissions."
        return f"Saved diagnostics for {self.saved} of {self.attempted} takes in {self.directory.name}/."


def _render(project, job, seed, options, confirmed, cache, diagnostics):
    with TemporaryDirectory() as work:
        folder = Path(work)
        speaker = project["speakers"][job["speaker"]]
        reference = _reference(project, speaker, folder)
        if not reference and job["backend"] == "cineforge":
            raise ValueError("Fun-CineForge needs a voice reference. Upload 3–10 seconds of clean speech "
                             "or choose Source sentences on this speaker's card.")
        result = video_engine.render_turn(
            project["path"], job, dict(speaker, reference=reference, backend=job["backend"]), folder,
            seed=seed, territory_confirmed=confirmed, **options)
        take = {"status": result["status"], "seed": seed, "face_frames": result.get("face_frames")}
        for field in ("original", "preview", "mixed", "raw"):
            path = result[field]
            take[field] = cache(path) if path else None
        if diagnostics:
            diagnostics.save(job, take, source=result.get("source"))
        return take


def generate(project, jobs, takes, seed, options, confirmed, cache, progress, redo=None, diagnostics=None):
    """Run each model once per missing turn. Failure never discards another line's work."""
    work = [j for j in jobs if redo in j["ids"]] if redo else jobs
    if not work:
        raise ValueError("Check Dub for the sentence you want to regenerate.")
    if any(j["backend"] == "wangp" for j in work) and confirmed is not True:
        raise ValueError("Confirm the MiniMax H3 territory terms before generating dialogue.")
    updated, messages, preferred = dict(takes or {}), [], None
    for i, job in enumerate(work):
        key, label = job["key"], job["label"]
        previous = updated.get(key, {})
        if previous.get("mixed") and not redo:
            if diagnostics:
                progress((i + .05) / len(work), desc=f"Saving diagnostics for cached take {i + 1} of {len(work)}")
                diagnostics.save(job, previous, reused=True)
            continue
        prefix = f"Dubbing {i + 1}/{len(work)} · {job['backend']} · {job['start']:.2f}–{job['end']:.2f} s"
        started = time.monotonic()
        try:
            if job["error"]:
                raise ValueError(job["error"])
            print(f"{prefix} · starting", flush=True)
            progress((i + .05) / len(work), desc=f"Generating take {i + 1} of {len(work)} · {label}")
            take = _render(project, job, seed, options, confirmed, cache, diagnostics)
            state = "ready" if take["mixed"] else "could not fit audio"
            print(f"{prefix} · {state} in {time.monotonic() - started:.1f} s", flush=True)
            if take["mixed"] or not previous.get("mixed"):
                updated[key] = take
                preferred = preferred or key
            if not take["mixed"]:
                messages.append((label, "The new take could not be fitted." if previous.get("mixed")
                                 else take["status"]))
        except (ValueError, RuntimeError, OSError) as exc:
            if diagnostics:
                diagnostics.save(job, {"seed": seed}, failure=exc)
            print(f"{prefix} · {type(exc).__name__} · see Video Dubbing for details", flush=True)
            messages.append((label, str(exc)))
        if previous.get("mixed") and updated[key] is previous:
            messages.append((label, "The previous fitted take is still selected."))
    return updated, messages, preferred


def export(project, jobs, takes, output):
    patches = []
    missing = []
    for job in jobs:
        # A planning error prevents generation, so asking for a retry would
        # hide the reason this selection cannot be exported.
        if job["error"]:
            raise ValueError(f"{job['label']} · {job['error']} Uncheck this line to keep the original audio.")
        audio = (takes or {}).get(job["key"], {}).get("mixed")
        if not audio:
            missing.append(job["label"])
        else:
            patches.append((job["start"], job["end"], audio))
    if missing:
        raise ValueError(f"{len(missing)} selected take(s) need generation. Generate or uncheck them first. "
                         f"First missing take is {missing[0]}.")
    if not patches:
        raise ValueError("Select and generate at least one sentence before exporting.")
    return video_clip.replace_clips_audio(project["path"], patches, output)
