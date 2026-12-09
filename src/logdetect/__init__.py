"""Log cut table (current build).

The whole log stream shares one cut point, fitted once on the collected events.
It keeps the shipped table at two bytes and is right while one event type
dominates, but the types with different score scales are not served.
"""

from __future__ import annotations

_MAGIC = b"LD0"


def _best_cut(rows):
    ordered = sorted(rows)
    total = len(ordered)
    positives = sum(1 for _, label in ordered if label)
    if total == 0 or positives == 0:
        return 1.0
    negatives = total - positives
    best = -1.0
    best_cut = 1.0
    below_pos = 0
    below_neg = 0
    for index in range(total):
        if ordered[index][1]:
            below_pos += 1
        else:
            below_neg += 1
        tp = positives - below_pos
        fn = below_pos
        fp = negatives - below_neg
        denom = 2 * tp + fp + fn
        score = (2.0 * tp) / denom if denom else 0.0
        if score > best:
            best = score
            if index + 1 < total:
                best_cut = (ordered[index][0] + ordered[index + 1][0]) / 2.0
            else:
                best_cut = ordered[index][0] + 0.01
    return best_cut


def fit(samples):
    rows = [(float(sample["score"]), 1 if sample["incident"] else 0) for sample in samples]
    cut = _best_cut(rows)
    return {"cut": int(round(min(1.0, max(0.0, cut)) * 255))}


def score(model, queries):
    cut = model["cut"] / 255.0
    return [1 if float(q["score"]) > cut else 0 for q in queries]


def serialize(model):
    return _MAGIC + bytes([int(model["cut"])])


def deserialize(data):
    if not data.startswith(_MAGIC) or len(data) != len(_MAGIC) + 1:
        raise ValueError("bad log table")
    return {"cut": data[len(_MAGIC)]}
