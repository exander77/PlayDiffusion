"""Group the original sentence intervals without changing the ASR timeline."""

import math
from numbers import Real

import numpy as np


UNCERTAIN = "Uncertain"
# Cosine thresholds for the WeSpeaker VoxCeleb ResNet34 embeddings.
_MIN_SIMILARITY = 0.30
_MIN_MARGIN = 0.08
_SHORT_SECONDS = 1.0


def _cluster(vectors, count):
    """Average linkage avoids joining two voices through one similar pair of lines."""
    from scipy.cluster.hierarchy import cut_tree, fcluster, linkage

    if len(vectors) == 1 or count == 1:
        return np.zeros(len(vectors), dtype=int)
    tree = linkage(vectors, method="average", metric="cosine")
    if count:
        return cut_tree(tree, n_clusters=count).ravel()
    return fcluster(tree, 1 - _MIN_SIMILARITY, criterion="distance") - 1


def _group_lines(vectors, lengths, count):
    # Short replies can sound alike even across speakers. Whenever possible,
    # establish the voices from longer lines before matching short replies.
    anchors = lengths >= _SHORT_SECONDS
    if not anchors.any() or count > anchors.sum() or count == 1:
        anchors[:] = True
    groups = np.full(len(vectors), -1)
    groups[anchors] = _cluster(vectors[anchors], count)
    if anchors.all():
        if not count:
            sizes = np.bincount(groups)
            groups[(lengths < _SHORT_SECONDS) & (sizes[groups] == 1)] = -1
        return groups

    centers = np.zeros((groups.max() + 1, vectors.shape[1]))
    np.add.at(centers, groups[anchors], vectors[anchors])
    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-8)
    for i in np.flatnonzero(~anchors):
        scores = centers @ vectors[i]
        best = scores.argmax()
        if scores[best] < _MIN_SIMILARITY:
            continue
        if len(scores) > 1 and scores[best] - np.partition(scores, -2)[-2] < _MIN_MARGIN:
            continue
        groups[i] = best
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

    intervals = [interval for _, interval in sentences.values()]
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
    usable = (key for key, keep in zip(sentences, valid, strict=True) if keep)
    for key, cluster in zip(usable, clusters, strict=True):
        if cluster >= 0:
            result[key] = labels.setdefault(cluster, f"Speaker {len(labels) + 1}")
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
