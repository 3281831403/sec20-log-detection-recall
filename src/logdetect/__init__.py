"""Per-event-type log cut table.

The threshold table answers the duty question directly: for an event type
and its score, alert or not.  Each event type owns one cut point and the
shipped table is a raw byte array with one byte per type: byte ``b`` encodes
the cut ``b / 255`` on the normalized score scale.  The type index is the
byte index, so a table with ``k`` types is exactly ``k`` bytes and stays
under the 24-byte cap whenever ``k <= 24`` (the workloads here use 4, 10,
12 or 14 types).

A single shared cut serves only one dominant scale.  With several types
whose score scales differ, the shared cut makes quiet types (high boundary)
almost never fire and noisy types (low boundary) flood the queue, and the
per-type-averaged recall collapses.  Here every type gets its own boundary
fitted from its labeled samples.

Boundary estimates are variance-aware shrunk toward the cross-type center:
well-sampled types with genuinely different scales keep their own cut, while
sparse types whose apparent separation is just sampling noise pool with the
center instead of carrying a random personal threshold.  Everything is
deterministic and uses the Python standard library only.
"""

from __future__ import annotations

# Coefficient of the boundary-estimation variance proxy:
# var(cut_hat) ~= _NOISE_C / n_rows for one type.
_NOISE_C = 0.05

# Default byte for a query type that has no table entry (neutral 0.5 cut).
_DEFAULT_BYTE = 128


def _f1_cut(rows):
    """Cut maximizing empirical F1 of the rule ``score > cut`` for one type."""
    ordered = sorted(rows)
    total = len(ordered)
    positives = sum(1 for _, label in ordered if label)
    if total == 0:
        return 0.5
    if positives == 0:
        return 1.0
    if positives == total:
        return 0.0
    negatives = total - positives
    best_f1 = -1.0
    best_cut = 0.5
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
        f1 = (2.0 * tp) / denom if denom else 0.0
        if f1 > best_f1:
            best_f1 = f1
            if index + 1 < total:
                best_cut = (ordered[index][0] + ordered[index + 1][0]) / 2.0
            else:
                best_cut = ordered[index][0] + 0.01
    return min(1.0, max(0.0, best_cut))


def _crossing_cut(rows, bins=12):
    """Estimate the 0.5 conditional-rate crossing with smoothed bins.

    Labels are a monotone function of the score apart from a narrow noisy
    band around the boundary, so the smoothed positive rate crosses 0.5 at
    the type's cut.  Bin rates are Laplace-smoothed and a centered 3-bin
    moving average suppresses count noise; the crossing is interpolated.
    """
    counts = [0] * bins
    positive = [0] * bins
    for score, label in rows:
        x = min(1.0, max(0.0, float(score)))
        k = int(x * bins)
        if k >= bins:
            k = bins - 1
        counts[k] += 1
        positive[k] += label
    rate = [
        (positive[k] + 0.5) / (counts[k] + 1.0) if counts[k] else 0.5
        for k in range(bins)
    ]
    smoothed = []
    for k in range(bins):
        lo = max(0, k - 1)
        hi = min(bins, k + 2)
        smoothed.append(sum(rate[lo:hi]) / (hi - lo))
    centers = [(k + 0.5) / bins for k in range(bins)]
    for k in range(bins - 1):
        if smoothed[k] <= 0.5 < smoothed[k + 1] and smoothed[k + 1] != smoothed[k]:
            frac = (0.5 - smoothed[k]) / (smoothed[k + 1] - smoothed[k])
            return centers[k] + frac * (centers[k + 1] - centers[k])
    return _f1_cut(rows)


def _type_cut(rows):
    """Ensemble boundary estimate and the number of rows behind it."""
    return 0.5 * _f1_cut(rows) + 0.5 * _crossing_cut(rows), len(rows)


def fit(samples):
    """Build the one-byte-per-type cut table from labeled samples."""
    by_type = {}
    max_type = -1
    for sample in samples:
        etype = int(sample["etype"])
        if etype > max_type:
            max_type = etype
        by_type.setdefault(etype, []).append(
            (float(sample["score"]), 1 if sample["incident"] else 0)
        )

    if max_type < 0:
        return {"cuts": bytes([_DEFAULT_BYTE])}

    raw_cut = {}
    row_count = {}
    for etype in range(max_type + 1):
        rows = by_type.get(etype)
        if rows:
            cut, n_rows = _type_cut(rows)
            raw_cut[etype] = cut
            row_count[etype] = n_rows

    known = list(raw_cut)
    total_rows = sum(row_count[e] for e in known)
    if known:
        # Precision-weighted center of the type boundaries.
        center = sum(row_count[e] * raw_cut[e] for e in known) / total_rows
        # Method-of-moments split of observed boundary spread into genuine
        # between-type scale difference and per-type estimation noise.
        observed_var = (
            sum(row_count[e] * (raw_cut[e] - center) ** 2 for e in known)
            / total_rows
        )
        noise_var = _NOISE_C * len(known) / total_rows
        between_var = max(0.0, observed_var - noise_var)
    else:
        center = 0.5
        between_var = 0.0

    table = bytearray(max_type + 1)
    for etype in range(max_type + 1):
        if etype not in raw_cut:
            cut = center
        else:
            n_rows = row_count[etype]
            type_noise_var = _NOISE_C / n_rows
            # Posterior weight on the type's own estimate; the rest pools to
            # the center.  Large when scales truly differ, ~0 for a sparse
            # type whose boundary is not distinguishable from noise.
            own_weight = between_var / (between_var + type_noise_var)
            cut = center + own_weight * (raw_cut[etype] - center)
        byte = int(round(cut * 255.0))
        table[etype] = max(0, min(255, byte))

    return {"cuts": bytes(table)}


def score(model, queries):
    """Return 0/1 alert decisions for each query against the table."""
    cuts = model["cuts"]
    predictions = []
    for query in queries:
        etype = int(query["etype"])
        byte = cuts[etype] if etype < len(cuts) else _DEFAULT_BYTE
        predictions.append(1 if float(query["score"]) > byte / 255.0 else 0)
    return predictions


def serialize(model):
    """Serialize the table as its raw bytes (one byte per event type)."""
    return bytes(model["cuts"])


def deserialize(data):
    """Restore a table from the raw bytes produced by :func:`serialize`."""
    return {"cuts": bytes(data)}
