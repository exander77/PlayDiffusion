"""Prepare short, silent model inputs and put dubbed audio back on the video clock."""

import json
import math
import subprocess
from contextlib import ExitStack
from pathlib import Path
from threading import Timer

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


# Restrict demuxing, including probing, to self-contained local movie files.
# In particular a playlist must never cause a fetch of a second file or URL.
_MOVIE = ["-protocol_whitelist", "file", "-format_whitelist", "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm",
          "-max_streams", "64", "-max_pixels", "33554432", "-threads", "2"]
_FFMPEG = ["ffmpeg", "-nostdin", "-v", "error", "-n", "-filter_threads", "2", "-filter_complex_threads", "2"]
_MAX_SECONDS = 12 * 60 * 60


def _run(args, timeout):
    try:
        return subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True, check=True,
                              timeout=timeout).stdout
    except FileNotFoundError as e:
        raise RuntimeError("Install ffmpeg and ffprobe to work with video.") from e
    except subprocess.TimeoutExpired as e:
        raise RuntimeError("Video processing timed out. Try a shorter recording.") from e
    except subprocess.CalledProcessError as e:
        raise ValueError("Could not process this video. Try a self-contained H.264 MP4 file.") from e


def _probe(path):
    if not path or not Path(path).is_file():
        raise ValueError("Upload an MP4, MOV, MKV or WebM video.")
    data = json.loads(_run(["ffprobe", "-v", "error", *_MOVIE, "-show_entries",
                            "stream=codec_type,duration,width,height,sample_rate,channels:"
                            "stream_disposition=attached_pic:format=duration",
                            "-of", "json", "-i", Path(path).resolve()], 20))
    streams = data.get("streams", [])
    video = next((s for s in streams if s["codec_type"] == "video"
                  and not s.get("disposition", {}).get("attached_pic")), None)
    if not video or not video.get("width") or not video.get("height"):
        raise ValueError("The upload has no playable video stream.")
    duration = float(video.get("duration") or data["format"].get("duration") or 0)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("The video needs a known duration.")
    if duration > _MAX_SECONDS:
        # A corrupt timestamp must not make apad create a huge silent soundtrack.
        raise ValueError("Use a video up to 12 hours long.")
    audio = next((s for s in streams if s["codec_type"] == "audio"), None)
    if audio and not (8000 <= int(audio.get("sample_rate", 0)) <= 192000 and 1 <= audio.get("channels", 0) <= 8):
        raise ValueError("Use video audio with 1–8 channels and a sample rate between 8 and 192 kHz.")
    return duration, audio


def probe_video(path):
    """Return the playable video duration in seconds, ignoring any longer soundtrack."""
    return _probe(path)[0]


def _check_times(start, end):
    if not all(type(t) in (int, float) and 0 <= t <= _MAX_SECONDS for t in (start, end)):
        raise ValueError("Choose finite start and end times inside the video.")


def _check_selection(start, end):
    _check_times(start, end)
    if not .5 - 1e-8 <= end - start <= 10 + 1e-8:
        raise ValueError("Choose a clip between 0.5 and 10 seconds.")


def _selection(path, start, end):
    _check_selection(start, end)
    duration, audio = _probe(path)
    if end > duration + 1e-8:
        raise ValueError(f"The selected clip ends after the video ({duration:.3f} seconds).")
    return duration, audio


def _aligned_audio(rate, count):
    # Keep silence before a late first packet and beyond a short soundtrack.
    return f"aresample={rate}:async=1:first_pts=0,apad=whole_len={count},atrim=end_sample={count}"


def extract_track(path, destination):
    """Write a deterministic mono analysis WAV at the video clock's origin."""
    duration, audio = _probe(path)
    if not audio:
        raise ValueError("This video has no audio track. Use manual dubbing to add dialogue.")
    wave = Path(destination)
    # Never round a final ASR timestamp beyond the last video frame.
    count = math.floor(duration * 16000 + 1e-8)
    _run([*_FFMPEG, *_MOVIE, "-i", Path(path).resolve(), "-map", "0:a:0", "-vn",
          "-map_metadata", "-1", "-map_chapters", "-1", "-fflags", "+bitexact",
          "-af", _aligned_audio(16000, count), "-ac", "1", "-c:a", "pcm_s16le",
          "-f", "wav", wave.resolve()], 600)
    if sf.info(wave).frames != count:
        raise ValueError("Could not decode the full soundtrack for analysis.")
    return wave


def _wav_args(audio, start, end, wave):
    rate = int(audio["sample_rate"])
    count = round(end * rate) - round(start * rate)
    return ["-map", "0:a:0", "-map_metadata", "-1", "-vn", "-af",
            _aligned_audio(rate, count), "-c:a", "pcm_f32le", wave.resolve()]


def extract_selection_audio(path, start, end, directory):
    """Recover the original native-rate audio for a cached take without re-encoding video."""
    _, audio = _selection(path, start, end)
    if not audio:
        return None
    wave = Path(directory) / "source.wav"
    _run([*_FFMPEG, *_MOVIE, "-ss", f"{start:.9f}", "-i", Path(path).resolve(),
          *_wav_args(audio, start, end, wave)], 90)
    return wave


def render_clip(path, start, end, directory):
    """Return a silent MP4 for the model and the corresponding source WAV, if present."""
    _, audio = _selection(path, start, end)
    movie, wave = Path(directory) / "clip.mp4", Path(directory) / "source.wav"
    # CineDub reads the whole selection before resizing it for its visual encoders.
    # Downscale only this temporary copy. Its visual timing is quantized to 25 fps.
    filters = ("fps=25:start_time=0,scale=w='min(iw,960)':h='min(ih,540)':"
               "force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1")
    args = [*_FFMPEG, *_MOVIE, "-ss", f"{start:.9f}", "-i", Path(path).resolve(),
            "-map", "0:V:0", "-map_metadata", "-1", "-map_chapters", "-1",
            "-t", str(end - start), "-vf", filters, "-an", "-c:v", "libx264",
            "-threads", "2", "-preset", "veryfast", "-pix_fmt", "yuv420p", movie.resolve()]
    if audio:
        args += _wav_args(audio, start, end, wave)
    _run(args, 90)
    if abs(probe_video(movie) - (end - start)) > .05:
        raise ValueError("Could not decode the full video selection. Try another interval.")
    return movie, wave if audio else None


def _patch_bytes(path, count, rate, channels):
    """Trim or pad to absolute sample boundaries so rounding never shifts a later line."""
    with sf.SoundFile(path) as patch:
        if (patch.format not in ("WAV", "WAVEX") or patch.channels not in (1, 2)
                or not len(patch) or not 8000 <= patch.samplerate <= 192000):
            raise ValueError("The dubbed audio must be a nonempty mono or stereo WAV.")
        data = patch.read(math.ceil(count * patch.samplerate / rate), dtype="float32", always_2d=True)
        if patch.samplerate != rate:
            data = resample_poly(data, rate, patch.samplerate, axis=0)
    if not np.isfinite(data).all():
        raise ValueError("The dubbed audio contains invalid samples.")
    if channels == 1 and data.shape[1] == 2:
        data = data.mean(axis=1, keepdims=True)
    result = np.zeros((count, channels), dtype="<f4")
    result[:len(data)] = data[:count]  # Broadcast a mono take to both stereo channels.
    return result.tobytes()


def _transfer(source, target, size):
    """Drain exactly this many PCM bytes, skipping regions being overwritten."""
    while size:
        chunk = source.read(min(size, 1 << 20))
        if not chunk:
            raise ValueError("Could not decode the full soundtrack for export.")
        if target is not None:
            target.write(chunk)
        size -= len(chunk)


def _assemble(decode_args, mux_args, spans, total, rate, channels):
    # Stream PCM once. Thousands of edits still need only two FFmpeg processes,
    # one open patch at a time and no full-length intermediate PCM file.
    with ExitStack() as stack:
        def start(args, **opts):
            child = stack.enter_context(subprocess.Popen(args, stderr=subprocess.DEVNULL, **opts))
            stack.callback(child.kill)
            return child

        decoder = start(decode_args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
        encoder = start(mux_args, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL)
        # Bound blocking reads and writes as well as process shutdown.
        timer = Timer(600, lambda: (decoder.kill(), encoder.kill()))
        timer.start()
        stack.callback(timer.cancel)
        stride = channels * 4
        cursor = 0
        try:
            with encoder.stdin as out:
                for first, last, patch in spans:
                    _transfer(decoder.stdout, out, (first - cursor) * stride)
                    _transfer(decoder.stdout, None, (last - first) * stride)
                    out.write(_patch_bytes(patch, last - first, rate, channels))
                    cursor = last
                _transfer(decoder.stdout, out, (total - cursor) * stride)
            if decoder.wait() or encoder.wait():
                raise ValueError("Could not export this video. Try a self-contained H.264 MP4 file.")
        except BrokenPipeError as error:
            raise ValueError("Could not write the MP4. Check disk space and video codec support.") from error


def replace_clips_audio(path, patches, output_path):
    """Apply disjoint (start, end, WAV) patches in one AAC encode, copying the original picture."""
    duration, audio = _probe(path)
    edits = list(patches)
    if not edits:
        raise ValueError("Generate at least one dubbed line before exporting.")
    for start, end, _ in edits:
        _check_times(start, end)
        if not 0 < end - start <= 10 + 1e-8 or end > duration + 1e-8:
            raise ValueError("Each dubbed line must fit inside the video and last up to 10 seconds.")
    edits.sort(key=lambda item: item[0])
    if any(b[0] < a[1] for a, b in zip(edits, edits[1:])):
        raise ValueError("Dubbed lines overlap. Review the selected intervals before exporting.")

    if audio:
        rate, channels = int(audio["sample_rate"]), min(2, audio["channels"])
    else:
        mix = sf.info(edits[0][2])
        rate, channels = mix.samplerate, min(2, mix.channels)
    if rate not in (8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000, 64000, 88200, 96000):
        rate = 48000
    total = round(duration * rate)
    spans = [(round(start * rate), min(total, round(end * rate)), wave) for start, end, wave in edits]
    if any(last <= first for first, last, _ in spans):
        raise ValueError("The dubbed interval is shorter than one audio sample.")
    movie, output = Path(path).resolve(), Path(output_path)
    source = ([*_MOVIE, "-i", movie, "-map", "0:a:0"] if audio
              else ["-f", "lavfi", "-i", f"anullsrc=r={rate}:cl={'mono' if channels == 1 else 'stereo'}"])
    decode = [*_FFMPEG, *source, "-vn", "-af", _aligned_audio(rate, total), "-ac", str(channels),
              "-f", "f32le", "pipe:1"]
    mux = [*_FFMPEG, *_MOVIE, "-i", movie, "-f", "f32le", "-ar", str(rate), "-ac", str(channels),
           "-i", "pipe:0", "-map", "0:V:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
           "-b:a", "192k", "-movflags", "+faststart", "-f", "mp4", output.resolve()]
    _assemble(decode, mux, spans, total, rate, channels)
    return output


def replace_clip_audio(path, mix_wav, start, end, output_path):
    """Copy the original video into an MP4 with one AAC track and a sample-timed edit."""
    _check_selection(start, end)
    return replace_clips_audio(path, [(start, end, mix_wav)], output_path)


def preview(movie, wave, output):
    """Combine the normalized temporary movie and a trusted local WAV for playback."""
    if not wave:
        return movie
    _run([*_FFMPEG, "-i", movie, "-i", wave, "-map", "0:v:0", "-map", "1:a:0",
          "-c:v", "copy", "-c:a", "aac", "-ac", "2", "-b:a", "192k", "-movflags", "+faststart",
          "-f", "mp4", output], 30)
    return output
