"""Lossless WAV storage for local edits and their excerpts."""

import numpy as np


# libsndfile left-aligns 8-bit and 24-bit PCM in the next wider integer.
_WAV_DTYPES = {
    "PCM_U8": "int16",
    "PCM_16": "int16",
    "PCM_24": "int32",
    "PCM_32": "int32",
    "FLOAT": "float32",
    "DOUBLE": "float64",
}


def wav_subtype(source_subtype):
    """Keep the original PCM precision, or store decoded compressed audio as float."""
    if source_subtype == "PCM_S8":
        return "PCM_U8"
    return source_subtype if source_subtype in _WAV_DTYPES else "FLOAT"


def sample_dtype(subtype):
    return _WAV_DTYPES[wav_subtype(subtype)]


def normalized_samples(samples):
    """Convert only the excerpt being processed, including all 32 PCM bits."""
    if samples.dtype.kind == "i":
        return samples.astype(np.float64) / -int(np.iinfo(samples.dtype).min)
    return samples.astype(np.float64, copy=False)


def encode_patch(patch, subtype):
    """Round the floating-point mix to its destination precision once."""
    dtype = np.dtype(sample_dtype(subtype))
    if dtype.kind == "f":
        return patch.astype(dtype)
    # Round before left-aligning to avoid truncating low bits on WAV write.
    padding = {"PCM_U8": 8, "PCM_24": 8}.get(subtype, 0)
    scale = 1 << (np.iinfo(dtype).bits - padding - 1)
    quantized = np.clip(np.rint(patch * scale), -scale, scale - 1)
    return quantized.astype(dtype) << padding
