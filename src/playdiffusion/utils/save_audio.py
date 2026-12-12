import numpy as np
import soundfile as sf


def vocoder_samples(gen):
    """Validate the waveform before mixing or encoding it."""
    gen_np = gen.cpu().numpy()
    if not np.isfinite(gen_np).all():
        raise ValueError("gen_np contains NaN or inf values")
    if gen_np.shape[0] != 1:
        raise ValueError(f"gen_np has unexpected shape {gen_np.shape}")
    return gen_np


def make_16bit_pcm(gen):
    """Return a 16-bit PCM array from the vocoder output."""
    samples = vocoder_samples(gen)
    return (samples * 32768).clip(-32768, 32767).astype("int16")


def save_audio(fname, gen, output_frequency):
    """
    save 16-bit PCM audio file from play_tts vocoder output tensor gen to fname
    """
    gen_np = make_16bit_pcm(gen)
    sf.write(fname, np.squeeze(gen_np[0]), output_frequency, subtype='PCM_16')
