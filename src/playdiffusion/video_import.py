"""Import a movie's first soundtrack and put an edited WAV back into the movie."""

import json
import math
from pathlib import Path

import soundfile as sf

from .video_clip import _FFMPEG, _MAX_SECONDS, _MOVIE, _aligned_audio, _probe, _run


def source_audio_codec(path):
    """Return the codec of the same first audio stream used for editing."""
    if not path or not Path(path).is_file():
        raise ValueError("Choose the original audio or video file.")
    formats = ("mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,wav,w64,mp3,flac,ogg,aac,"
               "ac3,eac3,aiff,caf,ape,asf,wv,au")
    try:
        data = json.loads(_run([
            "ffprobe", "-v", "error", "-protocol_whitelist", "file", "-format_whitelist", formats,
            "-max_streams", "64", "-max_pixels", "33554432", "-threads", "2",
            "-select_streams", "a:0", "-show_entries", "stream=codec_name", "-of", "json",
            "-i", Path(path).resolve(),
        ], 20))
    except ValueError as error:
        raise ValueError("Could not identify the original audio codec. Choose an explicit output format.") from error
    streams = data.get("streams")
    if not streams or not streams[0].get("codec_name"):
        raise ValueError("No readable audio track in the original file.")
    return streams[0]["codec_name"]


def audio_encoder_options(codec, channels, sample_rate):
    """Choose a supported encoder and rate without silently discarding channels."""
    encoders = {"aac": "aac", "alac": "alac", "mp3": "libmp3lame",
                "ac3": "ac3", "eac3": "eac3", "opus": "libopus"}
    if codec not in encoders:
        raise ValueError(f"Cannot encode {codec} in this container. Choose AAC or ALAC instead.")
    if not 1 <= channels <= {"mp3": 2, "ac3": 6, "eac3": 6}.get(codec, 8):
        raise ValueError(f"Cannot export {channels} channels as {codec}. Choose AAC or ALAC instead.")
    args = ["-c:a", encoders[codec]]
    if codec == "alac":
        # FFmpeg uses 24-bit ALAC with s32p. Its default can quantize a float WAV to 16 bits.
        args += ["-sample_fmt", "s32p"]
    elif codec == "mp3":
        args += ["-q:a", "2"]
    else:
        args += ["-b:a", f"{96 * max(2, channels)}k"]
    # WAVs with no speaker mask can default to layouts unsupported by these encoders.
    layout = {"alac": {3: "3.0", 7: "6.1(back)", 8: "7.1(wide)"},
              "opus": {3: "3.0", 4: "quad"}}.get(codec, {}).get(channels)
    if layout:
        args += ["-channel_layout", layout]
    dolby = (32000, 44100, 48000)
    mp3 = (8000, 11025, 12000, 16000, 22050, 24000, *dolby)
    supported = {"mp3": mp3, "aac": (*mp3, 64000, 88200, 96000), "ac3": dolby, "eac3": dolby,
                 "opus": (8000, 12000, 16000, 24000, 48000)}
    if codec in supported and sample_rate not in supported[codec]:
        args += ["-ar", "48000"]
    return args


def extract_edit_audio(path, destination):
    """Decode to a new native-rate, multichannel WAV on the movie timeline."""
    duration, audio = _probe(path)
    if not audio:
        raise ValueError("This video has no audio track. Choose a video with sound.")
    source, wave = Path(path).resolve(), Path(destination)
    rate, channels = int(audio["sample_rate"]), audio["channels"]
    # Unlike dubbing, an audio edit should keep a soundtrack extending past
    # the last video frame. Use packet timing to exclude an AAC encoder's
    # final padding and retain any initial silence before a late first packet.
    metadata = json.loads(_run([
        "ffprobe", "-v", "error", *_MOVIE, "-select_streams", "a:0", "-show_entries",
        "stream=start_time,sample_fmt:format=start_time", "-of", "json", "-i", source,
    ], 20))
    stream = metadata["streams"][0]
    sample_format = stream.get("sample_fmt", "").rstrip("p")
    codec, width = {"s16": ("pcm_s16le", 2), "s32": ("pcm_s32le", 4),
                    "dbl": ("pcm_f64le", 8)}.get(sample_format, ("pcm_f32le", 4))

    # The editors write ordinary RIFF WAV files. Cap even a missing or
    # corrupt stream duration before FFmpeg can fill the disk with silence.
    maximum = min(_MAX_SECONDS * rate, (2**32 - 4096) // (width * channels))
    picture = round(duration * rate)
    limit = maximum + 1
    if audio.get("duration"):
        origin = float(metadata["format"].get("start_time", 0))
        end = float(stream.get("start_time", origin)) - origin + float(audio["duration"])
        if not math.isfinite(end) or end > _MAX_SECONDS:
            raise ValueError("The soundtrack has an invalid or unsupported duration.")
        limit = max(picture, round(end * rate))
    if not 0 < picture <= maximum or (audio.get("duration") and limit > maximum):
        raise ValueError("The soundtrack is too large for a WAV file. Choose a shorter video.")

    # A track without a declared duration can still contain late dialogue.
    # Pad only as far as the picture and let such a track decode to EOF.
    filters = f"aresample={rate}:async=1:first_pts=0,apad=whole_len={picture},atrim=end_sample={limit}"
    _run([*_FFMPEG, *_MOVIE, "-i", source, "-map", "0:a:0", "-vn",
          "-map_metadata", "-1", "-map_chapters", "-1", "-fflags", "+bitexact",
          "-af", filters, "-c:a", codec, "-f", "wav", wave.resolve()], 600)
    result = sf.info(wave)
    if not picture <= result.frames <= maximum or result.channels != channels or result.samplerate != rate:
        raise ValueError("Could not decode the full soundtrack at its original sample rate and channel count.")
    return wave


def export_edit_video(video_path, edited_wav, destination, audio_format="aac"):
    """Copy the original picture into an MP4 with one edited track on the movie clock."""
    if audio_format not in ("original", "aac", "alac"):
        raise ValueError("Choose the original audio codec, AAC or ALAC for the MP4.")
    duration, _ = _probe(video_path)
    if not edited_wav or not Path(edited_wav).is_file():
        raise ValueError("Generate the edited soundtrack before exporting the video.")
    wave, output = Path(edited_wav).resolve(), Path(destination)
    if output.exists() or output.is_symlink():
        raise ValueError("Choose a new file for the edited MP4. The destination already exists.")
    try:
        info = sf.info(wave)
    except (OSError, RuntimeError) as error:
        raise ValueError("Could not read the edited WAV soundtrack.") from error
    if (info.format not in ("WAV", "WAVEX") or info.frames <= 0 or not 1 <= info.channels <= 8
            or not 8000 <= info.samplerate <= 192000):
        raise ValueError("Use a nonempty WAV soundtrack with 1–8 channels and a sample rate of 8–192 kHz.")
    codec = source_audio_codec(video_path) if audio_format == "original" else audio_format
    options = audio_encoder_options(codec, info.channels, info.samplerate)
    # The imported WAV already contains any silence before a late first packet.
    # Trim or pad only its tail, streaming even a long movie in one pass.
    _run([*_FFMPEG, *_MOVIE, "-i", Path(video_path).resolve(),
          "-protocol_whitelist", "file", "-f", "wav", "-i", wave,
          "-map", "0:V:0", "-map", "1:a:0", "-map_chapters", "-1", "-c:v", "copy",
          "-af", _aligned_audio(info.samplerate, round(duration * info.samplerate)), *options,
          "-movflags", "+faststart", "-f", "mp4", output.resolve()], 600)
    return output
