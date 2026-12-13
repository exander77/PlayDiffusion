"""Choose between already mixed takes of the same line on the source clock."""

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class TakePlan:
    variants: list
    compare: Callable
    balanced: bool = False
    word_check: Callable | None = None

    def select(self, source, mixes, rate):
        comparisons = [self.compare(source, None, mix, rate) for mix in mixes]
        scores = [result.get("final_vs_target") for result in comparisons]
        winner, reports = pick_take(source, mixes, rate, scores)
        if self.balanced:
            from .voice_quality import balanced_choice

            words = self.word_check(source, mixes, rate) if self.word_check is not None else None
            winner, checked = balanced_choice(source, mixes, rate, reports, words)
        for report, (_, description, overrides) in zip(reports, self.variants, strict=True):
            report.update(description=description, overrides=overrides)
        measured = comparisons[winner]
        selection = {"selected": winner + 1, "candidates": reports,
                     "short_clip": bool(measured.get("short_clip", len(source) < 2 * rate))}
        if self.balanced:
            selection.update(balanced=True, word_check_used=checked, balanced_score=reports[winner]["balanced_score"])
        original = measured.get("original_vs_target")
        if original is not None and np.isfinite(original):
            selection["original_vs_target"] = float(original)
        return winner, selection


def pick_take(original, candidates, rate, similarities):
    """Return the chosen index and scalar diagnostics in candidate order.

    Prefer measured takes, then fewer large level excursions, a closer
    target voice, and a smaller mean level error. Exact ties keep the first
    render. If every line is too short to score, use levels alone.
    """
    if not len(candidates) or len(candidates) != len(similarities):
        raise ValueError("Provide at least one take and one similarity value per take.")
    if not len(original) or rate <= 0:
        raise ValueError("A nonempty source and positive sample rate are required.")
    block = max(1, round(.02 * rate))
    starts = np.arange(0, len(original), block)
    sizes = np.minimum(block, len(original) - starts)
    full = len(original) // block

    def levels(samples):
        if samples.shape != original.shape or not np.isfinite(samples).all():
            raise ValueError("Takes must be finite and have the same shape as the source.")
        # Average channel power so opposite-polarity channels cannot cancel.
        power = np.square(samples.reshape(len(samples), -1), dtype=np.float64).mean(axis=1)
        return 10 * np.log10(np.maximum(np.add.reduceat(power, starts) / sizes, 1e-7))

    baseline = levels(original)
    reports = []
    ranks = []
    for take, similarity in zip(candidates, similarities, strict=True):
        score = float(similarity) if similarity is not None and np.isfinite(similarity) else None
        delta = levels(take) - baseline
        error = float(np.average(np.abs(delta), weights=sizes))
        # Ignore uniform gain and never let a partial final block skew the median.
        relative = np.abs(delta[:full] - np.median(delta[:full])) if full else np.empty(0)
        outliers = int(np.count_nonzero(relative > 12))
        reports.append(dict(target_similarity=score, level_outlier_windows=outliers, mean_level_error_db=error))
        # One shifted consonant can move a single window. Give it the benefit
        # of the doubt unless its level is more than 24 dB off.
        penalty = 0 if outliers == 1 and relative.max() <= 24 else outliers
        ranks.append((score is None, penalty, -score if score is not None else 0., error))
    return min(range(len(ranks)), key=ranks.__getitem__), reports
