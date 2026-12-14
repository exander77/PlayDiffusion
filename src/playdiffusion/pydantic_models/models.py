from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, StrictInt

class BaseInput(BaseModel):
    output_text: str = Field(
        description="Text to inpaint",
    )
    num_steps: int = Field(
        default=30,
        ge=1,
        le=100,
        description="Number of steps to take in the inpainting process",
    )
    init_temp: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Initial temperature for the inpainting process",
    )
    init_diversity: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Initial diversity for the inpainting process",
    )
    guidance: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Guidance for the inpainting process",
    )
    rescale: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Rescale for the inpainting process",
    )
    topk: int = Field(
        default=25,
        ge=1,
        le=100,
        description="Top-k for the inpainting process",
    )
    audio_token_syllable_ratio: Optional[float] = Field(
        default=None,
        ge=5.0,
        le=25.0,
        description="Ratio of audio tokens to syllables in the input text; if not provided, \
            it will be calculated automatically",
    )


class InpaintInput(BaseInput):
    inpaint_backend: Literal["playdiffusion", "f5-tts", "cosyvoice-tts", "cosyvoice-rl",
                             "qwen-tts", "firered-instruct", "voicecraft"] = "playdiffusion"
    regenerate_word_range: Optional[tuple[StrictInt, StrictInt]] = Field(
        default=None, description="Regenerate this zero-based ASR word range (start inclusive, "
                                  "end exclusive) in addition to changes in the output transcript.",
    )
    regenerate_word_ranges: list[tuple[StrictInt, StrictInt]] = Field(
        default_factory=list,
        description="Regenerate these zero-based ASR word ranges (start inclusive, end exclusive) "
                    "alongside regenerate_word_range and any edits in the output transcript.",
    )
    local_edit: bool = Field(
        default=True,
        description="Process audio near each change. Set to false to resynthesize the full recording.",
    )
    reference_context: Literal["both", "before", "after"] = Field(
        default="both",
        description="Use neighboring speech on both sides, before or after a local edit as model context.",
    )
    allow_full_fallback: bool = Field(
        default=True,
        description="Allow PlayDiffusion to resynthesize the entire recording if a local text edit lacks word timings.",
    )
    keep_video_sync: bool = Field(
        default=False,
        description="Fit each local edit to its original duration so later audio stays in sync.",
    )
    preserve_neighbor_words: bool = Field(
        default=True,
        description="Use adjacent words as context for timestamped local single-word substitutions. "
                    "Set to false to regenerate adjacent words along with the replacement.",
    )
    audio_diagnostics: bool = Field(
        default=False,
        description="Save local edit excerpts and diagnostic metadata on the server.",
    )
    audio: str = Field(
        description="URL to the audio file to inpaint",
    )
    input_text: str = Field(
        description="Text of the input audio",
    )
    input_word_times: List[Dict] = Field(
        description="Word times of the input audio; each word is a dictionary with the \
            word, start time, and end time",
        examples=[
            [
                {"word": "Hello", "start": 0.0, "end": 0.5},
                {"word": "world", "start": 0.5, "end": 1.0},
            ]
        ],
        default=[],
    )

    @property
    def has_word_selection(self) -> bool:
        return self.regenerate_word_range is not None or bool(self.regenerate_word_ranges)


class TTSInput(BaseInput):
    voice: str = Field(
        description="URL to the voice resource to use for TTS",
    )

class RVCInput(BaseModel):
    source_speech: str = Field(
        description="URL to the voice resource to use for speech semantics",
    )
    target_voice: str = Field(
        description="URL to the target voice",
    )

