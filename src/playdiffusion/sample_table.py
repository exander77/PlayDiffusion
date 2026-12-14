"""Editable sentence choices for a target voice, independent of the source cast."""

import json
from html import escape

from .voice_speakers import UNCERTAIN


def render(plan, selected=()):
    """Keep the same versioned wire format as voice_editor.read_lines."""
    if not plan:
        return "", ""
    chosen = set(selected or ())
    names = [*plan["speakers"], UNCERTAIN]
    rows, values = [], []
    speakers = set()
    count, duration = 0, 0.
    for i, (key, (line, (start, end))) in enumerate(plan["sentences"].items(), 1):
        times, _, text = line.partition(" · ")
        name = plan["labels"][key]
        current = name if name in plan["speakers"] else UNCERTAIN
        checked = key in chosen and current != UNCERTAIN
        values.append([current, checked])
        if checked:
            speakers.add(current)
            count += 1
            duration += end - start
        options = "".join(f'<option value="{escape(s)}"{" selected" if s == current else ""}>{escape(s)}</option>'
                          for s in names)
        state = ' disabled title="Assign a speaker first"' if current == UNCERTAIN else " checked" if checked else ""
        rows.append(
            f'<tr data-seconds="{end - start}"><td><button type="button" class="sentence-play" data-sample="true" '
            f'data-number="{i}" data-start="{start}" data-end="{end}" aria-label="Play reference sentence {i}">'
            f'▶ Play</button></td><td><small>#{i} · {escape(times)}</small><div>{escape(text)}</div></td>'
            f'<td><select aria-label="Speaker for reference sentence {i}">{options}</select></td>'
            f'<td><input type="checkbox" aria-label="Use reference sentence {i}"{state}></td></tr>'
        )
    summary = (f'{count} {"line" if count == 1 else "lines"} selected · {duration:.2f} s · '
               f'{len(speakers)} {"speaker" if len(speakers) == 1 else "speakers"}')
    table = (
        f'<div class="sample-count" role="status">{summary}</div>'
        f'<div class="sentence-scroll" data-sample="true" data-recording="{escape(plan["roster_id"])}" '
        f'data-version="{escape(plan["version"])}"><table aria-label="Reference sentences"><thead><tr>'
        '<th>Play</th><th>Reference sentence</th><th>Speaker</th><th>Use</th></tr></thead><tbody>'
        + "".join(rows) + '</tbody></table></div><div role="status" class="sentence-status"></div>'
    )
    return json.dumps([plan["version"], values], ensure_ascii=False, separators=(",", ":")), table
