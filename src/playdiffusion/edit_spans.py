from dataclasses import dataclass


@dataclass(frozen=True)
class EditSpan:
    """Half-open intervals in seconds on the source and rendered audio timelines."""

    input_start: float
    input_end: float
    output_start: float
    output_end: float
