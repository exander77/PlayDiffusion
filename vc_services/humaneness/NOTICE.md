# Humaneness Voice Converter credits

This service adapts [LAION's Humaneness Voice Converter](https://huggingface.co/laion/Humaneness-Voice-Converter/tree/735e5e5f9fad9ed444ff953ad73f9719f8079588)
and its bundled [Humaneness Ears Medium](https://huggingface.co/laion/humaneness-ears-base-medium)
score predictor. LAION releases its additions and weights under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The image includes LAION’s original attribution in `/opt/humaneness/LAION-NOTICE.md`.

The service replaces the command-line interface with a single-take WAV endpoint, uses
a static predictor import, adapts the Whisper layer call to Transformers 4.46 and pads
short clips. The runtime keeps model weights in memory between requests.

[Resemble AI and contributors](https://github.com/resemble-ai/chatterbox) provide the
original Chatterbox components under the MIT license. The image retains their
license in `/opt/chatterbox-vc/LICENSE` and Perth's in `/opt/perth/LICENSE`.
