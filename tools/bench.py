"""Benchmark the current build at two workload scales.

Usage:
    python tools/bench.py --scale small
    python tools/bench.py --scale large

Standard library only.  Prints measured quality and size next to both
acceptance thresholds, with a verdict per case.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

import logdetect as mod

QUALITY_MIN = 0.92
SIZE_MAX = 24

SCALES = {
    "small": [
        {"dist": 0, "kwargs": {"space": 4, "n_samples": 240, "n_queries": 120}},
    ],
    "large": [
        {"dist": 0, "kwargs": {"space": 10, "n_samples": 1800, "n_queries": 720}},
        {"dist": 2, "kwargs": {"space": 14, "n_samples": 2200, "n_queries": 900}},
        {"dist": 1, "kwargs": {"space": 12, "n_samples": 2000, "n_queries": 800}},
    ],
}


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


def run(scale):
    cases = SCALES[scale]
    print("scale=%s cases=%d" % (scale, len(cases)))
    bad = 0
    for index, case in enumerate(cases):
        dist = case["dist"]
        params = dict(case["kwargs"])
        seed = 7000 + 17 * index
        quality, size = measure(mod, seed, dist=dist, **params)
        quality_ok = quality >= QUALITY_MIN
        size_ok = size <= SIZE_MAX
        print(
            "  dist=%d space=%s quality=%.4f (min %.2f %s) size=%d (max %d %s) %s"
            % (
                dist,
                params.get("space", "-"),
                quality,
                QUALITY_MIN,
                "ok" if quality_ok else "FAIL",
                size,
                SIZE_MAX,
                "ok" if size_ok else "FAIL",
                "ok" if quality_ok and size_ok else "FAIL",
            )
        )
        if not (quality_ok and size_ok):
            bad += 1
    print("  summary: %d/%d cases pass" % (len(cases) - bad, len(cases)))
    return 0 if bad == 0 else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description="benchmark the current build")
    parser.add_argument("--scale", choices=("small", "large"), default="small")
    args = parser.parse_args(argv)
    return run(args.scale)


if __name__ == "__main__":
    sys.exit(main())
