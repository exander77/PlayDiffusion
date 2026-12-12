"""Load the fairseq2 XLS-R checkpoint into torchaudio's Wav2Vec2 encoder."""

import torch
from torchaudio.models import Wav2Vec2Model, wav2vec2_model


def _checkpoint_key(name: str) -> str:
    """Map a torchaudio encoder parameter to the published PlayHT checkpoint."""
    prefixes = {
        "feature_extractor.conv_layers.": "encoder_frontend.feature_extractor.layers.",
        "encoder.feature_projection.layer_norm.": "encoder_frontend.post_extract_layer_norm.",
        "encoder.feature_projection.projection.": "encoder_frontend.model_dim_proj.",
        "encoder.transformer.pos_conv_embed.conv.": "encoder_frontend.pos_encoder.conv.",
        "encoder.transformer.layer_norm.": "encoder.layer_norm.",
    }
    for prefix, source in prefixes.items():
        if name.startswith(prefix):
            suffix = name.removeprefix(prefix)
            if suffix == "parametrizations.weight.original0":
                suffix = "weight_g"
            elif suffix == "parametrizations.weight.original1":
                suffix = "weight_v"
            return source + suffix

    layer, suffix = name.removeprefix("encoder.transformer.layers.").split(".", 1)
    module, parameter = suffix.rsplit(".", 1)
    modules = {
        "layer_norm": "self_attn_layer_norm",
        "attention.q_proj": "self_attn.q_proj",
        "attention.k_proj": "self_attn.k_proj",
        "attention.v_proj": "self_attn.v_proj",
        "attention.out_proj": "self_attn.output_proj",
        "final_layer_norm": "ffn_layer_norm",
        "feed_forward.intermediate_dense": "ffn.inner_proj",
        "feed_forward.output_dense": "ffn.output_proj",
    }
    return f"encoder.layers.{layer}.{modules[module]}.{parameter}"


def load_xlsr_encoder(
    device: torch.device, dtype: torch.dtype, max_layer: int | None = 35,
    checkpoint: str | None = None,
) -> Wav2Vec2Model:
    # Construct only the layers used by the speech tokenizer. Building on meta
    # avoids allocating a second copy of this billion-parameter checkpoint.
    with torch.device("meta" if checkpoint is not None else "cpu"):
        model = wav2vec2_model(
            extractor_mode="layer_norm",
            extractor_conv_layer_config=None,
            extractor_conv_bias=True,
            encoder_embed_dim=1280,
            encoder_projection_dropout=0.0,
            encoder_pos_conv_kernel=128,
            encoder_pos_conv_groups=16,
            encoder_num_layers=48 if max_layer is None else max_layer,
            encoder_num_heads=16,
            encoder_attention_dropout=0.1,
            encoder_ff_interm_features=5120,
            encoder_ff_interm_dropout=0.0,
            encoder_dropout=0.1,
            encoder_layer_norm_first=True,
            encoder_layer_drop=0.0,
            aux_num_out=None,
        )
        if max_layer is not None:
            # The trained final LayerNorm belongs after layer 48. Units are
            # quantized directly from the intermediate layer's residual stream.
            model.encoder.transformer.layer_norm = torch.nn.Identity()

    if checkpoint is None:
        return model.to(device=device, dtype=dtype)

    source = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    state = {
        name: source[_checkpoint_key(name)].to(device=device, dtype=dtype)
        for name in model.state_dict()
    }
    model.load_state_dict(state, strict=True, assign=True)
    return model
