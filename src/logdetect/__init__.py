"""Per-event-type cut table for the log alerting stream.

The baseline shipped one cut for the whole stream.  Score scales differ by
event type (the catalog here spans roughly a 3x range of cut positions), so
a single shared cut makes quiet, high-cut types almost never alert while
low-cut, noisy types flood the queue; the per-type-averaged recall then
collapses and operators mute whole classes -- including the quiet classes
where a missed incident (e.g. a privilege escalation) costs far more than an
extra alert.

This module instead fits **one cut byte per event type**.  The shipped table
is the frame ``LD1`` followed by one threshold byte per type id: byte ``i``
is the cut for ``etype == i`` and the decision is ``score > byte / 255``.
With the 3-byte magic the frame is ``3 + n`` bytes, so up to 21 types fit
the 24-byte ceiling (the acceptance workloads use at most 14).

Each type's byte is chosen deterministically by a 256-point grid search over
the *deployed* byte resolution, maximising that type's sample F1 (the same
recall/precision balance the acceptance score uses, with recall averaged per
type).  Ties keep the smallest cut byte, i.e. the recall-favouring edge of
the optimum plateau, matching the asymmetry that a missed alert weighs more
than a duplicate one.  ``fit`` already stores quantised bytes, so scoring
the fitted model and scoring a deserialised table are exactly identical.
"""

from __future__ import annotations

from bisect import bisect_right

_MAGIC = b"LD1"
_MAGIC_LEN = len(_MAGIC)
SIZE_MAX = 24
# A neutral 0.50 cut for a type with no usable evidence (empty rows or a
# single label class).  Normal workloads always have evidence per type.
_DEFAULT_CUT_BYTE = 128


def _best_cut_byte(rows):
    """Pick the threshold byte in ``[0, 255]`` maximising sample F1.

    ``rows`` is an iterable of ``(score, incident_label)``.  The evaluation
    rule is ``pred = 1 iff score > byte / 255``, so the grid optimises the
    exact quantised boundary that will be shipped rather than a continuous
    midpoint that would only be rounded afterwards.

    The scan walks bytes ascending and replaces the choice only on a strictly
    larger F1; equal-F1 plateaus therefore resolve to the smallest byte (the
    most alerting, recall-favouring cut).
    """
    ordered = sorted(rows)
    total = len(ordered)
    if total == 0:
        return _DEFAULT_CUT_BYTE

    scores = [row[0] for row in ordered]
    prefix_pos = [0]
    for _score, label in ordered:
        prefix_pos.append(prefix_pos[-1] + (1 if label else 0))

    positives = prefix_pos[-1]
    if positives == 0 or positives == total:
        # No discriminative signal inside this type's samples.
        return _DEFAULT_CUT_BYTE
    negatives = total - positives

    best_f1 = -1.0
    best_byte = _DEFAULT_CUT_BYTE
    for byte in range(256):
        cut = byte / 255.0
        below = bisect_right(scores, cut)  # rows with score <= cut predict 0
        below_pos = prefix_pos[below]
        tp = positives - below_pos
        fn = below_pos
        fp = negatives - (below - below_pos)
        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_byte = byte
    return best_byte


def fit(samples):
    """Fit a positional cut-byte table from labelled collected events.

    Returns a model dict ``{"cuts": [b_for_type_0, ...]}`` whose list index
    is the event type id.  Type ids are expected to be the contiguous
    ``0..n-1`` catalog ids used by the workload; any index missing from the
    samples is filled with the pooled cut for the whole stream.
    """
    by_type = {}
    all_rows = []
    max_type = -1
    for sample in samples:
        etype = int(sample["etype"])
        row = (float(sample["score"]), 1 if sample["incident"] else 0)
        by_type.setdefault(etype, []).append(row)
        all_rows.append(row)
        if etype > max_type:
            max_type = etype

    if max_type < 0:
        return {"cuts": [_DEFAULT_CUT_BYTE]}

    table_size = max_type + 1
    pooled_byte = _best_cut_byte(all_rows)
    cuts = [pooled_byte] * table_size
    for etype, rows in by_type.items():
        if 0 <= etype < table_size:
            cuts[etype] = _best_cut_byte(rows)
    return {"cuts": cuts}


def score(model, queries):
    """Predict ``0/1`` for each query using its event type's cut byte."""
    cuts = model["cuts"]
    preds = []
    for query in queries:
        etype = int(query["etype"])
        if 0 <= etype < len(cuts):
            cut_byte = cuts[etype]
        else:
            # Unknown type (never seen at fit time): neutral shared cut.
            cut_byte = _DEFAULT_CUT_BYTE
        preds.append(1 if float(query["score"]) > cut_byte / 255.0 else 0)
    return preds


def serialize(model):
    """Serialise the table as ``_MAGIC`` + one cut byte per type."""
    return _MAGIC + bytes(int(cut_byte) & 0xFF for cut_byte in model["cuts"])


def deserialize(data):
    """Restore a table from :func:`serialize` bytes."""
    raw = bytes(data)
    if not raw.startswith(_MAGIC) or len(raw) <= _MAGIC_LEN:
        raise ValueError("bad log table")
    return {"cuts": list(raw[_MAGIC_LEN:])}
