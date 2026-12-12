from typing import NamedTuple

import torch
from torch.nn.functional import pad
from torch.nn.utils.rnn import pad_sequence

from playdiffusion.models.speech_tokenizer.kmeans import KmeansModel
from playdiffusion.models.speech_tokenizer.xlsr_encoder import load_xlsr_encoder
from playdiffusion.utils.gpu_memory_manager import GPUMemoryManager


class WaveformBatch(NamedTuple):
    seqs: torch.Tensor
    lengths: torch.Tensor | None


class SpeechEncoder(torch.nn.Module):
    """Extract the intermediate representations of the PlayHT XLS-R encoder."""

    def __init__(
        self,
        checkpoint: str | None = "data/checkpoints/xlsr2_1b_v2_custom.pt",
        max_layer: int | None = 35,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
        eval: bool = True,
    ) -> None:
        super().__init__()
        if device is None:
            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        self.model = load_xlsr_encoder(device, dtype, max_layer, checkpoint)
        if eval:
            self.eval()

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    @torch.inference_mode()
    def forward(self, batch: WaveformBatch) -> tuple[torch.Tensor, torch.Tensor | None]:
        return self.model(batch.seqs, batch.lengths)


class SpeechTokenizer(torch.nn.Module):
    """Quantize the layer 35 XLS-R features with the pretrained k-means codebook."""

    def __init__(
        self,
        checkpoint: str | None = "data/checkpoints/xlsr2_1b_v2_custom.pt",
        kmeans_layer_checkpoint: str = "data/checkpoints/kmeans_10k.npy",
        dtype: torch.dtype = torch.float16,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.encoder = SpeechEncoder(dtype=dtype, device=device, checkpoint=checkpoint)
        self.kmeans = KmeansModel(kmeans_layer_checkpoint, self.device, self.dtype)
        self.gpu_memory_manager = GPUMemoryManager(threshold_percent=85, min_interval_seconds=1)

    @property
    def device(self):
        return self.encoder.device

    @property
    def dtype(self):
        return self.encoder.dtype

    def create_batch(self, x: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...]) -> WaveformBatch:
        waves = [x] if isinstance(x, torch.Tensor) and x.ndim == 1 else list(x)
        lengths = [wave.size(0) for wave in waves]
        seqs = pad_sequence(waves, batch_first=True, padding_value=1)
        # Match the training collater, including the final sample of odd-length inputs.
        if seqs.size(1) % 2:
            seqs = pad(seqs, (0, 1), value=1)
        if all(length == seqs.size(1) for length in lengths):
            return WaveformBatch(seqs, None)
        return WaveformBatch(seqs, torch.tensor(lengths, device=seqs.device))

    @torch.inference_mode()
    def forward(self, batch: WaveformBatch) -> tuple[torch.Tensor, torch.Tensor | None]:
        features, lengths = self.encoder(batch)
        units = self.kmeans(features)
        if self.device.type == "cuda":
            self.gpu_memory_manager.check_and_cleanup()
        return units, lengths

    @torch.inference_mode()
    def waveform_to_units(self, waveform: torch.Tensor) -> torch.Tensor:
        waveform = waveform.to(device=self.device, dtype=self.dtype)
        units, _ = self(self.create_batch(waveform))
        return units
