"""Local Whisper decoding and recovery from long repetition loops."""

import logging
import re


_LOG = logging.getLogger(__name__)
_WORD = re.compile(r"\w+(?:['’]\w+)*")


def _repeats(text):
    words = _WORD.findall(text.casefold())
    # Flag at least 24 words of uninterrupted repetition ("what?", "thank you", etc.).
    for period in (1, 2, 3):
        run = period
        for i in range(period, len(words)):
            if words[i] != words[i - period]:
                run = period
                continue
            run += 1
            if run >= 24:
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


def transcribe_local(whisper_client, audio_path, model_name):
    audio = whisper_client.load_audio(audio_path)
    model = whisper_client.load_model(model_name)
    first = _transcript(whisper_client.transcribe(model, audio, language="en"))
    if not has_repetition_loop(*first):
        return first

    _LOG.warning("Whisper %s returned a long repetition. Retrying with independent windows.", model_name)
    try:
        # Decode the original recording again so later speech and its timestamps
        # can be recovered even when the first pass drifted for many windows.
        retry = _transcript(whisper_client.transcribe(
            model, audio, language="en", condition_on_previous_text=False,
            temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
        ))
        if retry[0].strip() and retry[1] and not has_repetition_loop(*retry):
            return retry
    except Exception:
        _LOG.exception("Whisper repetition recovery failed for %s", model_name)
    return first
