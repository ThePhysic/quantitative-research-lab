from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event

import numpy as np
import pandas as pd
import pytest

from qlab import p1_adapter, tasks
from qlab.benchmark import benchmark, direct, rolling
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
        target = tmp_path / str(phi)
        f = panel(phi, 1609)
        cut = f.date.iloc[1450].strftime("%Y-%m-%d")
        public, hidden = prepare(f, target/"candidate", target/"evaluator", cut, "TEST")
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
        public2, _ = prepare(mutated, target/"candidate2", target/"evaluator2", cut, "TEST")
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


def test_late_fixing_delays_the_contiguous_history_and_isolates_packets(tmp_path):
    frame = panel(.8, 32, 350)
    frame.loc[200, "available_at"] = frame.available_at.iloc[231]
    cut = str(frame.date.iloc[216].date())
    public, private = tmp_path/"candidate", tmp_path/"evaluator"
    packet, key = prepare(frame, public, private, cut, "TEST")
    assert len(packet["training"]) == 200
    assert [r["available_at"] for r in key["full"][200:232]] == [frame.available_at.iloc[231].isoformat()] * 32
    response = observe(packet, {"as_of": packet["training"][-1]["available_at"], "limit": 1})
    response["records"][0]["close"] = 0
    assert packet["training"][-1]["close"] > 0
    assert prepare(frame, public, private, cut, "TEST") == (packet, key)
    changed = frame.copy()
    changed.loc[210, "close"] *= 2
    assert prepare(changed, tmp_path/"new", tmp_path/"key2", cut, "TEST")[0] == packet
    with pytest.raises(ValueError, match="different key"):
        prepare(changed, public, private, cut, "TEST")
    with pytest.raises(ValueError, match="candidate directory"):
        prepare(frame, private, public, cut, "TEST")
    assert sorted(p.name for p in public.iterdir()) == ["task.json"]


@pytest.mark.parametrize("reversed_roles", [False, True])
def test_simultaneous_role_claims_are_immutable(tmp_path, monkeypatch, reversed_roles):
    source = panel(.8, 32, 350)
    cutoff = str(source.date.iloc[216].date())
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    # Both complete their stages and initial validations before either publishes.
    barrier = Barrier(2)
    original = Path.rename
    def simultaneous(stage, dest):
        if dest == a:
            barrier.wait(timeout=15)
        return original(stage, dest)
    monkeypatch.setattr(Path, "rename", simultaneous)
    pairs = [(a, b), (b, a) if reversed_roles else (a, b)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(prepare, source, c, e, cutoff, "TEST") for c, e in pairs]
        winners = [pair for pair, future in zip(pairs, futures) if future.exception() is None]
        failures = [future.exception() for future in futures if future.exception() is not None]
    assert len(winners) == (1 if reversed_roles else 2)
    assert all(isinstance(err, ValueError) for err in failures)
    candidate, evaluator = winners[0]
    assert list(candidate.iterdir()) == [candidate / "task.json"]
    assert list(evaluator.iterdir()) == [evaluator / "key.json"]
    assert set(tmp_path.iterdir()) == {a, b}


def test_packet_rerun_and_recovery_preserve_private_auxiliary_files(tmp_path):
    source = panel(.8, 32, 350)
    cutoff = str(source.date.iloc[216].date())
    candidate, evaluator = tmp_path / "candidate", tmp_path / "evaluator"
    (tmp_path / "task.json").write_text('{"unrelated": true}', encoding="utf-8")
    evaluator.mkdir()
    notes = evaluator / "notes.txt"
    notes.write_text("retain", encoding="utf-8")
    with pytest.raises(ValueError, match="unrecognized"):
        prepare(source, candidate, evaluator, cutoff, "TEST")
    assert not candidate.exists()
    notes.unlink()
    prepare(source, candidate, evaluator, cutoff, "TEST")
    notes.write_text("retain", encoding="utf-8")
    original_time = (evaluator / "key.json").stat().st_mtime_ns
    recovered = tmp_path / "second-candidate"
    prepare(source, recovered, evaluator, cutoff, "TEST")
    assert (recovered / "task.json").read_bytes() == (candidate / "task.json").read_bytes()
    assert notes.read_text(encoding="utf-8") == "retain"
    assert (evaluator / "key.json").stat().st_mtime_ns == original_time
    with pytest.raises(ValueError, match="existing candidate directory"):
        prepare(source, tmp_path / "another-candidate", candidate / "future", cutoff, "TEST")
    assert list(candidate.iterdir()) == [candidate / "task.json"]


def test_concurrent_ancestor_claim_leaves_only_the_candidate_packet(tmp_path, monkeypatch):
    source = panel(.8, 32, 350)
    cutoff = str(source.date.iloc[216].date())
    candidate = tmp_path / "candidate"
    nested = candidate / "nested" / "evaluator"
    inspected, proceed = Event(), Event()
    original = tasks._check_candidate_ancestors
    def pause_after_first_check(directory):
        original(directory)
        if directory == nested and not inspected.is_set():
            inspected.set()
            assert proceed.wait(timeout=15)
    monkeypatch.setattr(tasks, "_check_candidate_ancestors", pause_after_first_check)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(tasks._publish_role, nested, "key.json", {"private": True})
        assert inspected.wait(timeout=15)
        try:
            prepare(source, candidate, tmp_path / "real-evaluator", cutoff, "TEST")
        finally:
            proceed.set()
        with pytest.raises(ValueError, match="existing candidate directory"):
            future.result()
    assert list(candidate.iterdir()) == [candidate / "task.json"]


def test_optimized_variance_survives_transition_to_nearly_constant_prices():
    rng = np.random.default_rng(202)
    history = np.exp(rng.normal(4, .4, 4100))
    for width in (1e-7, 1e-9, 1e-11, 1e-13, 0):
        prices = np.r_[history, 100*np.exp(rng.normal(0, width, 120)), 101.]
        np.testing.assert_allclose(rolling(prices, 120), direct(prices, 120),
                                   rtol=1e-12, atol=1e-12, equal_nan=True)


def test_benchmark_identifies_dates_assets_and_vacuous_runs():
    frame = panel(.5, 2, 24)
    first = benchmark(frame, 1)
    assert first["valid"] > 0
    assert first["input_sha256"] == benchmark(frame.iloc[::-1], 1)["input_sha256"]
    shifted = frame.assign(date=frame.date + pd.Timedelta(days=1))
    for other in (shifted, frame.assign(asset="OTHER")):
        assert first["input_sha256"] != benchmark(other, 1)["input_sha256"]
    with pytest.raises(ValueError, match="no finite"):
        benchmark(frame.assign(close=1.), 1)
