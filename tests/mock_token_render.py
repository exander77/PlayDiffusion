import jiwer

from playdiffusion.edit_spans import EditSpan


TOKEN_RATE = 50
GROWTH_TOKENS = 6


def report_token_span(request, edit_spans, growth_tokens=0):
    """Report the single dynamically buffered region in these mock excerpts."""
    chunks = jiwer.process_words(request.input_text, request.output_text).alignments[0]
    changed = [chunk for chunk in chunks if chunk.type != "equal"]
    times = request.input_word_times
    # All words in these fixtures are separated by a short pause. The inpainter
    # includes one neighbouring word on each side and merges adjacent regions.
    first = max(0, changed[0].ref_start_idx - 1)
    last = min(len(times) - 1, changed[-1].ref_end_idx)
    start = int(times[first]["start"] * TOKEN_RATE)
    end = int(times[last]["end"] * TOKEN_RATE)
    edit_spans.append(EditSpan(start / TOKEN_RATE, end / TOKEN_RATE,
                               start / TOKEN_RATE, (end + growth_tokens) / TOKEN_RATE))
