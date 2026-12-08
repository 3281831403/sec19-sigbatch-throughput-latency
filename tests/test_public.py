"""Public acceptance tests for sec19-sigbatch-throughput-latency.

Every test builds a deterministic benchmark table, fits the model, serializes
it, restores it and predicts latency through the restored copy. Functional
checks run first; the two objectives are then asserted together: the prediction
quality and the serialized model size.
"""

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import sec19_sigbatch_throughput_latency as mod

QUALITY_MIN = 0.94
SIZE_MAX = 160


def make_workload(seed, points=200, base=150.0, per_sig=0.05, quad=5e-4, rel=0.02,
                  batch_max=2000, repeat=1, queries=60):
    rnd = random.Random(seed)
    samples = []
    for index in range(points):
        batch = rnd.randint(1, batch_max)
        ripple = ((index * 37 + seed * 11) % 23) / 11.0 - 1.0
        value = base + per_sig * batch + quad * batch * batch
        samples.append((batch, value * (1.0 + rel * ripple)))
    qs = [rnd.randint(1, batch_max) for _ in range(queries)]
    if repeat > 1:
        qs = qs + qs[:15]
    truth = [base + per_sig * batch + quad * batch * batch for batch in qs]
    return {"samples": samples, "queries": qs, "truth": truth}


def quality_of(preds, truth):
    mean = sum(abs(float(value)) for value in truth) / len(truth)
    error = sum(abs(float(pred) - float(actual)) for pred, actual in zip(preds, truth)) / len(truth)
    return max(0.0, 1.0 - error / max(1e-9, mean))


def check_preds(preds, workload):
    assert len(preds) == len(workload["queries"]), "answer count must match query count"
    for value in preds:
        assert isinstance(value, float) and math.isfinite(value), "invalid latency value"
    assert len({round(float(value), 6) for value in preds}) >= 3, "model must respond to inputs"


def check_functional():
    probe = {"samples": [(10, 12.0), (20, 22.0), (40, 42.0), (80, 82.0)],
             "queries": [10, 20, 40, 80]}
    model = mod.fit(probe["samples"])
    preds = mod.score(mod.deserialize(mod.serialize(model)), probe["queries"])
    check_preds(preds, probe)
    assert preds[0] < preds[1] < preds[2] < preds[3], f"latency must grow with batch: {preds}"


def evaluate(seed, **kwargs):
    workload = make_workload(seed, **kwargs)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    check_preds(preds, workload)
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, **kwargs):
    quality, size = evaluate(seed, **kwargs)
    assert quality >= QUALITY_MIN, f"quality {quality:.4f} below {QUALITY_MIN} for seed {seed}"
    assert size <= SIZE_MAX, f"size {size} above {SIZE_MAX} for seed {seed}"


def test_latency_prediction_baseline():
    check_functional()
    assert_balanced(7901)


def test_wide_batch_range():
    check_functional()
    assert_balanced(7902, batch_max=3000)


def test_very_wide_batch_range():
    check_functional()
    assert_balanced(7903, batch_max=4000, points=250)


def test_roundtrip_is_stable_and_deterministic():
    check_functional()
    workload = make_workload(7904, batch_max=1800)
    first = mod.fit(workload["samples"])
    second = mod.fit(workload["samples"])
    data_first = mod.serialize(first)
    data_second = mod.serialize(second)
    assert data_first == data_second, "serialization must be deterministic"
    preds = mod.score(mod.deserialize(data_first), workload["queries"])
    again = mod.score(mod.deserialize(data_second), workload["queries"])
    for left, right in zip(preds, again):
        assert abs(left - right) <= 1e-9, "restored model must score identically"
    check_preds(preds, workload)
    quality = quality_of(preds, workload["truth"])
    assert quality >= QUALITY_MIN, f"quality {quality:.4f} below {QUALITY_MIN}"
    assert len(data_first) <= SIZE_MAX, f"size {len(data_first)} above {SIZE_MAX}"


def test_noisy_benchmark_with_repeats():
    check_functional()
    assert_balanced(7905, points=240, rel=0.05, batch_max=2200, repeat=2)