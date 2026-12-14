"""Group the original sentence intervals without changing the ASR timeline."""

import math
from numbers import Real

import numpy as np


UNCERTAIN = "Uncertain"
# Cosine thresholds for the WeSpeaker VoxCeleb ResNet34 embeddings.
_MIN_SIMILARITY = 0.30
_MIN_MARGIN = 0.08
_SHORT_SECONDS = 1.0
_MIN_INTERVAL = .6  # Minimum usable duration in speaker_embeddings._read_sentence.
_EPS = 1e-8


def _detection_windows(sentences, count):
    """Pool punctuation-split phrases for embedding only, preserving every editable line."""
    windows, aliases = {}, {}
    previous = None
    for key, (label, (start, end)) in sentences.items():
        if previous is not None:
            preceding, (left, right) = windows[previous]
            # A continuous phrase can be punctuated as two lines, leaving
            # neither long enough to establish the speaker's voice.
            if (preceding.endswith(".") and 0 <= start - right <= .04 + _EPS
                    and _MIN_INTERVAL - _EPS <= right - left < _SHORT_SECONDS - _EPS
                    and 0 < end - start < _MIN_INTERVAL - _EPS and end - left >= _SHORT_SECONDS - _EPS
                    and len(label.partition(" · ")[2].split()) >= 2):
                windows[previous] = (preceding, (left, end))
                aliases[key] = previous
                previous = None
                continue
        windows[key] = (label, (start, end))
        previous = key
    if count > len(windows):
        return sentences, {}
    return windows, aliases


def _cluster(vectors, count):
    """Average linkage avoids joining two voices through one similar pair of lines."""
    from scipy.cluster.hierarchy import cut_tree, fcluster, linkage

    if len(vectors) == 1 or count == 1:
        return np.zeros(len(vectors), dtype=int)
    tree = linkage(vectors, method="average", metric="cosine")
    if count:
        return cut_tree(tree, n_clusters=count).ravel()
    return fcluster(tree, 1 - _MIN_SIMILARITY, criterion="distance") - 1


def _group_unmatched(vectors, centers):
    """Find a recurring voice whose replies are all shorter than a second."""
    clusters = _cluster(vectors, 0)
    sizes = np.bincount(clusters)
    sums = np.zeros((len(sizes), vectors.shape[1]))
    np.add.at(sums, clusters, vectors)
    candidates = sums / np.maximum(np.linalg.norm(sums, axis=1, keepdims=True), _EPS)
    candidates[sizes < 2] = 0
    rivals = np.vstack((centers, candidates))
    result = np.full(len(vectors), -1)
    for i, group in enumerate(clusters):
        if sizes[group] < 2:
            continue
        # A reply cannot be evidence for itself. Require a clear match to
        # the remaining replies over both established and new voices.
        others = sums[group] - vectors[i]
        score = others @ vectors[i] / max(np.linalg.norm(others), _EPS)
        scores = rivals @ vectors[i]
        scores[len(centers) + group] = -1
        if score >= _MIN_SIMILARITY and score - scores.max() >= _MIN_MARGIN:
            result[i] = len(centers) + group
    accepted = np.bincount(clusters[result >= 0], minlength=len(sizes))
    result[accepted[clusters] < 2] = -1
    return result


def _group_lines(vectors, lengths, count):
    # Short replies can sound alike even across speakers. Whenever possible,
    # establish the voices from longer lines before matching short replies.
    anchors = lengths >= _SHORT_SECONDS - _EPS
    if not anchors.any() or count > anchors.sum() or count == 1:
        anchors[:] = True
    groups = np.full(len(vectors), -1)
    groups[anchors] = _cluster(vectors[anchors], count)
    if anchors.all():
        if not count:
            sizes = np.bincount(groups)
            groups[(lengths < _SHORT_SECONDS - _EPS) & (sizes[groups] == 1)] = -1
        return groups

    centers = np.zeros((groups.max() + 1, vectors.shape[1]))
    np.add.at(centers, groups[anchors], vectors[anchors])
    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), _EPS)
    unmatched = []
    for i in np.flatnonzero(~anchors):
        scores = centers @ vectors[i]
        best = scores.argmax()
        if scores[best] < _MIN_SIMILARITY:
            unmatched.append(i)
            continue
        if len(scores) > 1 and scores[best] - np.partition(scores, -2)[-2] < _MIN_MARGIN:
            continue
        groups[i] = best
    if not count and len(unmatched) >= 2:
        groups[unmatched] = _group_unmatched(vectors[unmatched], centers)
    return groups


def detect_speakers(index, speaker_count=0):
    """Label sentences in recording order. No audio or embeddings leave the recording session."""
    if not index or not index.get("source") or not index.get("sentences"):
        raise ValueError("Load a transcript before detecting speakers.")
    if (isinstance(speaker_count, bool) or not isinstance(speaker_count, Real)
            or not 0 <= speaker_count < math.inf or int(speaker_count) != speaker_count):
        raise ValueError("Enter a whole number of speakers or 0 for automatic detection.")
    count = int(speaker_count)
    sentences = index["sentences"]
    if count > len(sentences):
        raise ValueError("The speaker count exceeds the number of sentences.")

    from .speaker_embeddings import embed_sentences

    windows, aliases = _detection_windows(sentences, count)
    intervals = [interval for _, interval in windows.values()]
    vectors = np.asarray(embed_sentences(index["source"], intervals), dtype=np.float64)
    if vectors.ndim != 2 or vectors.shape[0] != len(intervals) or vectors.shape[1] == 0:
        raise ValueError("Speaker detection returned incomplete sentence data.")
    norms = np.linalg.norm(vectors, axis=1)
    valid = np.isfinite(norms) & (norms > 1e-8)
    if count > valid.sum():
        raise ValueError("Too few sentences contain usable speech for this speaker count. Try 0 for automatic detection.")
    result = dict.fromkeys(sentences, UNCERTAIN)
    if not valid.any():
        return result

    lengths = np.array([end - start for start, end in intervals])
    clusters = _group_lines(vectors[valid] / norms[valid, None], lengths[valid], count)
    labels = {}
    usable = (key for key, keep in zip(windows, valid, strict=True) if keep)
    for key, cluster in zip(usable, clusters, strict=True):
        if cluster >= 0:
            result[key] = labels.setdefault(cluster, f"Speaker {len(labels) + 1}")
    for key, window in aliases.items():
        result[key] = result[window]
    return result


def speaker_selection(index, labels, selected, groups, convert: bool):
    """Add or remove entire speaker groups, retaining other individual choices."""
    sentences = index.get("sentences") if index else None
    if not sentences or not labels:
        raise ValueError("Detect speakers before selecting a speaker group.")
    chosen = set(selected or ())
    if labels.keys() != sentences.keys() or not chosen.issubset(sentences):
        raise ValueError("These selections belong to an older transcript. Select the sentences again.")
    groups = {groups} if isinstance(groups, str) else set(groups or ())
    if not groups or not groups.issubset(set(labels.values()) - {UNCERTAIN}):
        raise ValueError("Choose a detected speaker. Select uncertain sentences individually.")
    matches = {key for key, label in labels.items() if label in groups}
    chosen = chosen | matches if convert else chosen - matches
    return [key for key in sentences if key in chosen]
