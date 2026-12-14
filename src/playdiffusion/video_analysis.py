"""Build editable dialogue on the original video clock from a full soundtrack."""

import logging

import soundfile as sf

from .asr_cache import is_cacheable_transcript, lookup_asr, store_asr
from .local_asr import transcribe_local
from .qwen_asr_backend import QWEN_BACKEND, transcribe_qwen
from .tts_workflow import WHISPER_MODELS
from .voice_cast import UNASSIGNED
from .voice_segments import _surface_words
from .voice_speakers import UNCERTAIN, detect_speakers
from .voice_workflow import sentence_index

_LOG = logging.getLogger(__name__)


def _speech_onset(track, start, end):
    """Look just beyond the first word so VAD can recognize a short opening syllable."""
    from silero_vad import get_speech_timestamps, load_silero_vad

    with sf.SoundFile(track) as audio:
        if audio.samplerate != 16000 or audio.channels != 1:
            return None
        audio.seek(round(start * 16000))
        samples = audio.read(round((end - start + .75) * 16000), dtype="float32")
    speech = get_speech_timestamps(samples, load_silero_vad(), sampling_rate=16000, threshold=.35,
                                   min_speech_duration_ms=100, speech_pad_ms=100)
    if speech:
        return start + speech[0]["start"] / 16000
    return None


def _adjust_opening(track, words):
    # Whisper can include the entire opening silence in its first word. Only
    # move that edge if speech starts well inside the word, never past it.
    first = words[0]
    start, end = first["start"], first["end"]
    if not 1 <= end - start <= 30:
        return False
    try:
        onset = _speech_onset(track, start, end)
    except Exception:
        _LOG.warning("Could not check the opening silence. Keeping the original word times.", exc_info=True)
        return False
    if onset is None or not start + .6 <= onset <= end - .08:
        return False
    first["start"] = onset
    return True


def _rows(index, words, labels):
    # sentence_index partitions every aligned word exactly once. Use its
    # unrounded boundaries instead of parsing timestamps out of display labels.
    rows = []
    first = 0
    for key, (_, (start, end)) in index["sentences"].items():
        stop = first
        while stop < len(words) and words[stop]["start"] < end:
            stop += 1
        part = words[first:stop]
        text = " ".join(w["word"] for w in part)
        speaker = labels.get(key)
        if not speaker or speaker == UNASSIGNED:
            speaker = UNCERTAIN
        rows.append(dict(id=key, start=start, end=end, words=part, original=text, text=text,
                         speaker=speaker, selected=speaker != UNCERTAIN))
        first = stop
    return rows


def analyze_track(track, backend, model, language="auto", *, detect=True, count=0, reuse=True, progress=None):
    """Return dialogue rows, speaker names and a status for a timeline-aligned mono WAV."""
    if backend not in ("Local Whisper", QWEN_BACKEND):
        raise ValueError("Choose Local Whisper or Qwen3-ASR for video analysis.")
    if backend == "Local Whisper" and model not in WHISPER_MODELS:
        raise ValueError("Choose a local Whisper model.")
    if language not in ("auto", "en"):
        raise ValueError("Choose automatic language detection or English.")
    code = "en" if backend == QWEN_BACKEND or language == "en" else None
    track = str(track)
    duration = sf.info(track).duration

    def report(fraction, desc):
        if progress is not None:
            progress(fraction, desc=desc)

    def report_asr(fraction, desc):
        report(.15 + .48 * fraction, desc)

    report(.1, "Checking for a timed transcript" if reuse else "Preparing transcription")
    cached = lookup_asr(track, backend, model, language=code) if reuse else None
    notes = []
    if cached:
        report(.64, "Using cached transcript and word times")
        text, entries = cached
        notes.append("Loaded cached transcript.")
    else:
        report(.15, f"Transcribing the soundtrack with {backend}")
        options = {"progress": report_asr} if progress is not None else {}
        if backend == QWEN_BACKEND:
            text, entries = transcribe_qwen(track, **options)
        else:
            import whisper_timestamped as whisper

            text, entries = transcribe_local(whisper, track, model, language=code, **options)
        if not text.strip():
            raise ValueError("No speech found. Try another ASR model or use a manual clip.")
        # Some recognizers separate a punctuation mark from its timed token.
        text = " ".join(_surface_words(text))
        if not is_cacheable_transcript(backend, text, entries, audio_path=track):
            raise ValueError("ASR returned repeated words or unreliable word times. "
                             "Try another ASR model or use a manual clip.")
        notes.append("Transcribed the soundtrack.")
        report(.64, "Saving transcript and word times")
        if not store_asr(track, backend, model, text, entries, language=code):
            notes.append("Could not save the ASR cache.")

    # Keep corrections and speaker decisions out of the shared ASR cache.
    report(.68, "Aligning sentences to the video")
    words = [dict(word=token, start=float(entry["start"]), end=min(duration, float(entry["end"])))
             for token, entry in zip(text.split(), entries, strict=True)]
    if backend == "Local Whisper" and _adjust_opening(track, words):
        notes.append("Trimmed opening silence from the first word.")
    index = sentence_index(track, text, words)
    labels = {}
    if detect:
        report(.72, "Grouping speakers across the soundtrack")
        try:
            labels = detect_speakers(index, count)
        except ValueError as error:
            notes.append(f"Speaker detection failed. {error} Assign speakers manually.")
        except Exception:
            _LOG.exception("Speaker detection unavailable for video dubbing")
            notes.append("Speaker detection is unavailable. Check the WeSpeaker cache or assign speakers manually.")
    else:
        notes.append("Speaker detection is off. Assign speakers manually.")
    report(.95, "Preparing dialogue for review")
    rows = _rows(index, words, labels)
    names = list(dict.fromkeys(row["speaker"] for row in rows if row["speaker"] != UNCERTAIN))
    unknown = sum(row["speaker"] == UNCERTAIN for row in rows)
    notes.append(f"Lines {len(rows)} · Speakers {len(names)} · Uncertain {unknown}")
    return rows, names, " ".join(notes)
