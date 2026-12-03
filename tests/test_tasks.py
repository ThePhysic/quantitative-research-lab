from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from qlab import p1_adapter
from qlab.benchmark import direct, rolling
from qlab.tasks import _design, causal_features, grade, observe, prepare, research_report, solve, verify_report


def panel(phi, seed, n=2200):
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    innovations = rng.normal(0., 0.012, n)
    for i in range(1, n):
        x[i] = phi * x[i-1] + innovations[i]
    days = pd.bdate_range("2005-01-03", periods=n)
    return pd.DataFrame({"date": days, "asset": "TEST", "close": np.exp(x),
                         "available_at": days.tz_localize("UTC") + pd.Timedelta(hours=22)})


def test_known_signal_null_and_future_mutation(tmp_path):
    out = []
    for phi in [0.75, 1.0]:
        f = panel(phi, 1609)
        cut = f.date.iloc[1450].strftime("%Y-%m-%d")
        public, hidden = prepare(f, tmp_path/"candidate", tmp_path/"evaluator", cut, "TEST")
        ref = solve(public)
        result = grade(public, hidden, ref)
        assert result["methodology_pass"]
        report = research_report(result)
        assert verify_report(result, report)
        assert not verify_report(result, dict(report, model_squared_error="guaranteed improvement"))
        assert max(pd.Timestamp(row["available_at"]) for row in public["training"]) < pd.Timestamp(cut, tz="UTC")
        out.append(result["out_of_sample"]["baseline_minus_model_mse"])
        mutated = f.copy()
        mutated.loc[mutated.date >= cut, "close"] *= 1.5
        public2, _ = prepare(mutated, tmp_path/"candidate2", tmp_path/"evaluator2", cut, "TEST")
        assert public2 == public and solve(public2) == ref
        bad = deepcopy(ref)
        bad["last_feature"] += 1.0
        assert not grade(public, hidden, bad)["methodology_pass"]
        for invalid in [[], {}, "NaN", [ref["baseline"]], True]:
            assert not grade(public, hidden, dict(ref, baseline=invalid))["methodology_pass"]
    # Known reversible process improves substantially more than unforecastable
    # iid random-walk increments on the identical, fixed simulation shocks.
    assert out[0] > 0 and out[0] > out[1] + 1e-6


def test_purged_release_boundary_and_direct_independent_features(tmp_path):
    f = panel(.8, 29, 350)
    t = f.date.dt.to_period("W-FRI").dt.end_time.dt.normalize() + pd.Timedelta(days=4, hours=22)
    f["available_at"] = t.dt.tz_localize("UTC")
    packet, key = prepare(f, tmp_path/"public", tmp_path/"private", str(f.date.iloc[230].date()), "TEST")
    rows = key["full"]
    design = _design(rows, 20)
    assert len({rows[r[0]]["available_at"] for r in design}) == len(design)
    as_of = packet["training"][51]["available_at"]
    read = observe(packet, {"as_of": as_of, "limit": 7})
    assert len(read["records"]) == 7 and all(r["available_at"] <= as_of for r in read["records"])
    for req in [{"as_of": packet["cutoff"], "limit": 7}, {"as_of": as_of, "limit": 999},
                {"as_of": as_of, "limit": 1, "file": "key.json"}]:
        with pytest.raises(ValueError):
            observe(packet, req)
    for i, entry, exit_, *_ in design:
        assert rows[i]["available_at"] < rows[entry]["fixing_time"] < rows[exit_]["fixing_time"]
    a, b = _design(rows, 20), _design(rows, 20, independent=True)
    np.testing.assert_allclose(a, b, atol=1e-8)
    with pytest.raises(ValueError):
        prepare(f, tmp_path/"bad", tmp_path/"bad"/"private", str(f.date.iloc[230].date()), "TEST")


def test_temporal_contamination_detector_and_optimized_reference():
    close = panel(.75, 13, 300).close.to_numpy()
    altered = close.copy()
    altered[151:] *= 1.3
    np.testing.assert_allclose(causal_features(close, 20)[:151], causal_features(altered, 20)[:151],
                               equal_nan=True)
    # Positive leakage control: a centered estimator must fail the same audit.
    def leaky(v):
        return pd.Series(v).rolling(20, center=True).mean().to_numpy()
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(leaky(close)[:151], leaky(altered)[:151], equal_nan=True)
    for window in [10, 20, 60, 120]:
        np.testing.assert_allclose(direct(close, window), rolling(close, window), equal_nan=True, atol=1e-8)


@pytest.mark.parametrize("split", ["train", "validation", "test"])
def test_p1_reference_and_incorrect_research_trajectories(split):
    for seed in range(8):
        ep = p1_adapter.build({"split": split, "seed": seed})
        assert "actions" in ep.observe() and not ep.verify()["success"]
        first = ep.reference()
        ep.step(first)
        ep.step(ep.reference())
        assert ep.verify()["success"] and ep.verify()["reward"] == 1
        with pytest.raises(ValueError):
            ep.step(0)
        other = p1_adapter.build({"split": split, "seed": seed})
        other.step((first + 1) % 3)
        other.step(other.reference())
        assert other.verify()["violations"] == ["causal_feature"]
