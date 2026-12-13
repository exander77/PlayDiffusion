"""MioCodec 25 Hz v2 voice conversion with its integrated 44.1 kHz decoder."""

from functools import lru_cache

import torch
from miocodec import MioCodecModel, load_audio


RATE = 44100
FRAME = RATE // 25
SUPPORTS_REFERENCE_CONTEXT = True


@lru_cache(maxsize=1)
def _load_model():
    model = MioCodecModel.from_pretrained(
        "Aratako/MioCodec-25Hz-44.1kHz-v2",
        revision="67faba34153fe74e6665991c432a7327e23c5c1c",
    )
    if model.config.sample_rate != RATE or not model.config.use_wave_decoder:
        raise RuntimeError("Expected the 44.1 kHz MioCodec v2 wave decoder.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return model.eval().to(device), device


def _decode_with_context(model, speech, target):
    """Keep the original content tokens, giving the decoder up to 2 s of target speech on each side."""
    src = model.encode(speech, return_content=True, return_global=False)
    ref = model.encode(target, return_content=True, return_global=True)
    # Encode separately so the reference cannot change how the source is
    # tokenized. Crop in whole 40 ms frames, including for short references.
    context = ref.content_embedding
    count = min(2 * RATE // FRAME, len(context))
    if not count or len(src.content_embedding) * FRAME != len(speech):
        raise RuntimeError("Unexpected MioCodec content token count.")
    tokens = torch.cat((context[-count:], src.content_embedding, context[:count]))
    samples = model.decode(content_embedding=tokens, global_embedding=ref.global_embedding,
                           target_audio_length=len(tokens) * FRAME)
    if samples.shape != (len(tokens) * FRAME,):
        raise RuntimeError("MioCodec returned an unexpected number of samples.")
    return samples[count * FRAME:-count * FRAME]


@torch.inference_mode()
def convert(source, reference, *, reference_context=False):
    model, device = _load_model()
    speech = load_audio(str(source), sample_rate=RATE).to(device)
    target = load_audio(str(reference), sample_rate=RATE).to(device)

    # MioCodec floors the number of iSTFT frames. Complete the last 40 ms
    # content token, then trim the generated tail without moving the onset.
    length = speech.numel()
    if length % FRAME:
        speech = torch.nn.functional.pad(speech, (0, -length % FRAME))
    samples = (_decode_with_context(model, speech, target) if reference_context
               else model.voice_conversion(speech, target))
    if samples.shape != speech.shape:
        raise RuntimeError("MioCodec returned an unexpected number of samples.")
    return RATE, samples[:length].float().cpu().numpy()
