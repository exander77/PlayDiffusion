"""Local Whisper decoding and recovery from long repetition loops."""

import logging
import re


_LOG = logging.getLogger(__name__)
_WORD = re.compile(r"\w+(?:['’]\w+)*")


def _repeats(text):
    words = _WORD.findall(text.casefold())
    if len(words) < 24:
        return False
    # Whisper can repeat a whole sentence across decoding windows. Require
    # four complete copies and at least 24 repeated words; normal dialogue
    # may legitimately repeat a long line two or three times.
    for period in range(1, min(64, len(words) // 4) + 1):
        required = max(4, (24 + period - 1) // period) * period
        run = period
        for i in range(period, len(words)):
            if words[i] != words[i - period]:
                run = period
                continue
            run += 1
            if run >= required:
                return True
    return False


def has_repetition_loop(text, word_times):
    return _repeats(text) or _repeats(" ".join(w["word"] for w in word_times))


def _transcript(result):
    words = [
        {"word": word["text"], "start": word["start"], "end": word["end"]}
        for segment in result.get("segments", [])
        for word in segment.get("words", [])
    ]
    return result.get("text", ""), words


def _recovery_speech_intervals(audio):
    """Keep speech on both sides of long dialogue gaps, including quiet word edges."""
    # whisper.load_audio returns mono PCM sampled at 16 kHz.
    rate = 16000
    gap = 3 * rate
    if len(audio) <= gap:
        return None

    from silero_vad import get_speech_timestamps, load_silero_vad

    # Each retry gets its own stateful CPU detector. Its weights ship in the wheel.
    speech = get_speech_timestamps(audio, load_silero_vad(), sampling_rate=rate,
                                   threshold=0.35, min_speech_duration_ms=100,
                                   min_silence_duration_ms=3000, speech_pad_ms=400)
    if not speech:
        return None
    if speech[0]["start"] < gap:
        speech[0]["start"] = 0
    if len(audio) - speech[-1]["end"] < gap:
        speech[-1]["end"] = len(audio)
    if len(speech) == 1 and speech[0]["start"] == 0 and speech[0]["end"] == len(audio):
        return None
    # whisper_timestamped maps word times back to the original recording when
    # given explicit keep intervals (seconds). Local edits use those timestamps.
    return [(span["start"] / rate, span["end"] / rate) for span in speech]


def transcribe_local(whisper_client, audio_path, model_name, progress=None, *, language="en"):
    if progress is not None:
        progress(.02, "Reading audio")
    audio = whisper_client.load_audio(audio_path)
    if progress is not None:
        progress(.08, f"Loading Whisper {model_name}")
    model = whisper_client.load_model(model_name)
    if progress is not None:
        progress(.20, f"Whisper {model_name} · Transcribing and timing words")
    first = _transcript(whisper_client.transcribe(model, audio, language=language))
    if not has_repetition_loop(*first):
        return first

    _LOG.warning("Whisper %s returned a long repetition. Retrying with independent windows.", model_name)
    if progress is not None:
        progress(.65, "Repeated text detected · Finding speech intervals")
    options = {}
    try:
        intervals = _recovery_speech_intervals(audio)
        if intervals:
            options["vad"] = intervals
            _LOG.info("Recovering Whisper transcript from %d speech regions", len(intervals))
    except Exception:
        _LOG.exception("Speech detection failed; retrying Whisper on the full recording")
    if progress is not None:
        progress(.75, f"Whisper {model_name} · Retrying transcription in independent windows")
    try:
        # Decode the original recording again so later speech and its timestamps
        # can be recovered even when the first pass drifted for many windows.
        retry = _transcript(whisper_client.transcribe(
            model, audio, language=language, condition_on_previous_text=False,
            temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0), **options,
        ))
        if retry[0].strip() and retry[1] and not has_repetition_loop(*retry):
            return retry
    except Exception:
        _LOG.exception("Whisper repetition recovery failed for %s", model_name)
    return first
