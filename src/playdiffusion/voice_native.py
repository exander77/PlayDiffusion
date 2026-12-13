"""Use native speech tokens to convert selected utterances on their original clock."""

import numpy as np
import torch
from scipy.signal import resample_poly
from torchaudio.functional import resample

from playdiffusion.utils.audio_utils import get_vocoder_embedding
from playdiffusion.utils.save_audio import vocoder_samples


class NativeVoiceConverter:
    """Share one target voice embedding across the regions of a recording."""

    backend = "playdiffusion"

    def __init__(self, engine, reference_path):
        self.engine = engine
        self.embedding = get_vocoder_embedding(str(reference_path), engine.mm).to(engine.device)

    def convert_lines(self, sources, rate):
        """Give brief phrases context without including audio between selections."""
        guard = round(.16 * rate)
        parts, starts = [], []
        cursor = 0
        for source in sources:
            starts.append(cursor + guard)
            # Start each phrase on a fresh token even for partial last frames.
            frame = (len(source) * self.engine.frame_rate + rate - 1) // rate
            padded = round(frame * rate / self.engine.frame_rate)
            part = np.pad(source, (guard, guard + padded - len(source)))
            parts.append(part)
            cursor += len(part)
        output = self(np.concatenate(parts), rate)
        return [(output[a:a + len(x)], 0.) for a, x in zip(starts, sources, strict=True)]

    @torch.inference_mode()
    def __call__(self, source, rate):
        """Return one mono float waveform at the source rate and exact sample count."""
        source = np.asarray(source)
        if source.ndim != 1 or not source.size or source.dtype.kind != "f" or not np.isfinite(source).all():
            raise ValueError("Voice conversion requires a nonempty, finite mono waveform in floating point.")
        if not isinstance(rate, (int, np.integer)) or rate < 16000:
            raise ValueError("PlayDiffusion voice conversion requires a sample rate of at least 16000 Hz.")

        mm = self.engine.mm
        token_rate = self.engine.frame_rate
        encoder_rate = mm.speech_tokenizer_sample_rate
        audio = torch.from_numpy(np.ascontiguousarray(source, dtype=np.float32)).to(self.engine.device)
        audio = resample(audio, int(rate), encoder_rate)
        # XLS-R needs a 25 ms analysis window for each 20 ms token. Only
        # pad the end so the selected utterance stays on its original clock.
        hop = encoder_rate // token_rate
        frames = (audio.numel() + hop - 1) // hop
        padding = frames * hop + hop // 4 - audio.numel()
        tokens = mm.speech_tokenizer.waveform_to_units(torch.nn.functional.pad(audio, (0, padding)))
        if tokens.shape != (1, frames):
            raise RuntimeError("The speech tokenizer returned an unexpected number of frames.")

        vocoder = mm.vocoder
        decoded = vocoder_samples(vocoder(tokens, self.embedding).float())
        native_rate = vocoder.output_frequency
        expected = frames * native_rate // token_rate
        if decoded.shape not in ((1, expected), (1, 1, expected)):
            raise RuntimeError("The vocoder returned an unexpected shape or duration for the selected speech.")
        samples = decoded.reshape(-1)
        if native_rate != rate:
            samples = resample_poly(samples, int(rate), native_rate)
        samples = samples[:len(source)]
        if len(samples) != len(source) or not np.isfinite(samples).all():
            raise RuntimeError("The converted speech is incomplete or contains non-finite samples.")
        return samples
