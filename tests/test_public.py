"""Public acceptance tests for sec20-log-detection-recall.

Every case restores the shipped table from its bytes and only then scores, so
the byte ceiling and the quality floor are both checked in the same run.
"""

from __future__ import annotations

import random

import logdetect as mod

QUALITY_MIN = 0.92
SIZE_MAX = 24


def _cuts(space, dist):
    if space <= 4:
        return [0.50] * space
    return [0.18 + 0.06 * ((etype * 7 + dist) % 10) for etype in range(space)]


def make_workload(seed, dist=0, n_samples=None, n_queries=None, space=None):
    if space is None:
        space = 12
    if n_samples is None:
        n_samples = 1800
    if n_queries is None:
        n_queries = 720
    rng = random.Random(seed)
    cuts = _cuts(space, dist)
    def draw():
        etype = rng.randrange(space)
        value = rng.random()
        label = 1 if value > cuts[etype] else 0
        if abs(value - cuts[etype]) < 0.05 and rng.random() < 0.22:
            label = 1 - label
        return etype, value, label

    samples = []
    for _ in range(n_samples):
        etype, value, label = draw()
        samples.append({"etype": etype, "score": value, "incident": label})
    queries = []
    truth = []
    for _ in range(n_queries):
        etype, value, label = draw()
        queries.append({"etype": etype, "score": value})
        truth.append(label)
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(preds, truth, queries):
    tp = fp = fn = 0
    hit = {}
    total = {}
    for pred, want, query in zip(preds, truth, queries):
        etype = int(query["etype"])
        total[etype] = total.get(etype, 0) + (1 if want else 0)
        if pred and want:
            tp += 1
            hit[etype] = hit.get(etype, 0) + 1
        elif pred and not want:
            fp += 1
        elif want and not pred:
            fn += 1
    recalls = []
    for etype, positives in total.items():
        if positives:
            recalls.append(hit.get(etype, 0) / float(positives))
    if not recalls or tp == 0:
        return 0.0
    macro_recall = sum(recalls) / len(recalls)
    precision = tp / float(tp + fp)
    if macro_recall + precision == 0.0:
        return 0.0
    return 2.0 * macro_recall * precision / (macro_recall + precision)



def _check_shape(preds, queries):
    assert isinstance(preds, list)
    assert len(preds) == len(queries)
    for value in preds:
        assert isinstance(value, int) and not isinstance(value, bool)
        assert value in (0, 1)


def measure(module, seed, **kw):
    work = make_workload(seed, **kw)
    model = module.fit(work["samples"])
    data = module.serialize(model)
    assert isinstance(data, (bytes, bytearray)), "serialize must return bytes"
    assert len(data) > 0
    restored = module.deserialize(bytes(data))
    before = module.score(model, work["queries"])
    preds = module.score(restored, work["queries"])
    assert preds == before, "the restored table must behave the same"
    _check_shape(preds, work["queries"])
    return quality_of(preds, work["truth"], work["queries"]), len(data)


def _assert_balanced(seed, **kw):
    quality, size = measure(mod, seed, **kw)
    assert quality >= QUALITY_MIN
    assert size <= SIZE_MAX

def test_mixed_event_types():
    _assert_balanced(121, dist=0, space=10)

def test_quiet_event_types():
    _assert_balanced(122, dist=1, space=12)

def test_noisy_event_types():
    _assert_balanced(123, dist=2, space=14)

def test_wide_event_types():
    _assert_balanced(124, dist=3, space=12, n_samples=2600, n_queries=1000)

def test_log_table_is_stable():
    first = measure(mod, 125, dist=1, space=12)
    second = measure(mod, 125, dist=1, space=12)
    assert first == second
    assert first[0] >= QUALITY_MIN
    assert first[1] <= SIZE_MAX
