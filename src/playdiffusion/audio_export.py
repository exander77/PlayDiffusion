"""Optional standalone encodings of the finished Inpaint WAV."""

from pathlib import Path

import soundfile as sf

from .video_clip import _FFMPEG, _run
from .video_import import audio_encoder_options, source_audio_codec


_WAV_SUBTYPES = {
    "pcm_u8": "PCM_U8", "pcm_s16le": "PCM_16", "pcm_s24le": "PCM_24",
    "pcm_s32le": "PCM_32", "pcm_f32le": "FLOAT", "pcm_f64le": "DOUBLE",
}
_EXTENSIONS = {
    "aac": "m4a", "alac": "m4a", "flac": "flac", "mp3": "mp3",
    "ac3": "ac3", "eac3": "eac3", "opus": "opus", "vorbis": "ogg",
    **dict.fromkeys(_WAV_SUBTYPES, "wav"),
}


def export_edit_audio(edited_wav, source, audio_format, directory):
    """Return a download path, reusing the rendered WAV when it already matches."""
    if audio_format not in ("original", "wav", "aac", "alac", "flac", "mp3"):
        raise ValueError("Choose a supported audio format.")
    if not edited_wav or not Path(edited_wav).is_file():
        raise ValueError("Run Inpaint before exporting audio.")
    wave = Path(edited_wav)
    try:
        info = sf.info(wave)
    except (OSError, RuntimeError) as exc:
        raise ValueError("Could not read the edited WAV.") from exc
    if info.format not in ("WAV", "WAVEX") or not info.frames:
        raise ValueError("Run Inpaint to create an edited WAV before exporting audio.")
    if audio_format == "wav":
        return wave

    codec = source_audio_codec(source) if audio_format == "original" else audio_format
    if codec not in _EXTENSIONS:
        raise ValueError("The original audio codec is unavailable for export. Choose WAV or another format.")
    if codec in _WAV_SUBTYPES:
        if info.subtype == _WAV_SUBTYPES[codec]:
            return wave
        encoder = ["-c:a", codec]
    elif codec == "flac":
        if info.channels > 8:
            raise ValueError("FLAC supports up to eight channels. Download the WAV to keep all channels.")
        # FFmpeg's FLAC encoder otherwise defaults to 16 bits for some inputs.
        encoder = ["-c:a", "flac", "-sample_fmt", "s16" if info.subtype in ("PCM_U8", "PCM_16") else "s32"]
    elif codec == "vorbis":
        encoder = ["-c:a", "libvorbis", "-q:a", "6"]
    else:
        encoder = audio_encoder_options(codec, info.channels, info.samplerate)

    # Distinguish the two M4A options even when the browser saves them together.
    suffix = f"-{codec}" if codec in ("aac", "alac") else ""
    output = Path(directory) / f"{wave.stem}{suffix}.{_EXTENSIONS[codec]}"
    if output.exists() or output.is_symlink():
        raise ValueError("Choose a new file for the edited audio. The destination already exists.")
    try:
        _run([*_FFMPEG, "-protocol_whitelist", "file", "-f", "wav", "-i", wave.resolve(),
              "-map", "0:a:0", "-map_metadata", "-1", "-map_chapters", "-1",
              *encoder, output.absolute()], 600)
    except ValueError as exc:
        raise ValueError(f"Could not encode the edited audio as {codec.upper()}. "
                         "Check the audio format and available disk space, or download the WAV.") from exc
    except RuntimeError as exc:
        raise RuntimeError("Audio export failed. Check FFmpeg and try a shorter recording.") from exc
    return output
