"""Executable research tasks with separate candidate and evaluator artifacts.

The candidate interface is data and JSON only. The evaluator accepts coefficients
and a finite feature vocabulary, never executable candidate code.
"""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from .features import prior_log_deviation


VERSION = "p5.mean-reversion/1"
FEATURES = ["intercept", "negative_deviation"]


def dump(path, value):
    content = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stage:
        tmp = Path(stage.name)
    try:
        tmp.write_text(content, encoding="utf-8", newline="\n")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def causal_features(levels, window):
    """Deviation of today's log rate from preceding levels; sample SD, ddof=1."""
    if not 2 <= window <= 100:
        raise ValueError("task lookback must be in [2, 100]")
    return -prior_log_deviation(levels, window)


def _reference_x(levels, end, window):
    # Independent direct calculation, also used at each hidden decision.
    if end < window:
        return None
    previous = np.log(np.asarray(levels[end-window:end], dtype=float))
    scale = previous.std(ddof=1)
    if scale <= 1.e-12:
        return None
    return float((previous.mean() - np.log(levels[end])) / scale)


def _rows(rows):
    frame = pd.DataFrame(rows)
    for col in ["available_at", "fixing_time"]:
        frame[col] = pd.to_datetime(frame[col], utc=True)
    if (frame.empty or frame.fixing_time.duplicated().any() or
            not frame.fixing_time.is_monotonic_increasing or
            not frame.available_at.is_monotonic_increasing or
            (frame.available_at < frame.fixing_time).any() or
            not (np.isfinite(frame.close) & (frame.close > 0)).all()):
        raise ValueError("invalid task chronology or prices")
    return frame


def _design(rows, window, independent=False):
    """Signal at release, enter at first strictly later fixing, exit one fixing later."""
    f = _rows(rows)
    prices = f.close.to_numpy()
    release = f.available_at.array.asi8
    fixing = f.fixing_time.array.asi8
    indices = np.flatnonzero(np.r_[release[:-1] != release[1:], True])
    fast = None if independent else causal_features(prices, window)
    result = []
    for i in indices:
        entry = np.searchsorted(fixing, release[i], side="right")
        if entry+1 >= len(f) or i < window:
            continue
        x = _reference_x(prices, i, window) if independent else fast[i]
        if x is None or not np.isfinite(x):
            continue
        result.append((i, int(entry), int(entry+1), float(x),
                       float(prices[entry+1] / prices[entry] - 1)))
    return result


def _fit(design):
    x = np.asarray([r[3] for r in design])
    y = np.asarray([r[4] for r in design])
    if len(y) < 20 or x.std() <= 1.e-10:
        raise ValueError("insufficient training examples or variation")
    coefficients = np.linalg.lstsq(np.column_stack([np.ones(len(x)), x]), y, rcond=None)[0]
    return coefficients, y.mean()


def _json_rows(frame):
    return [{"fixing_time": t.isoformat(), "available_at": a.isoformat(), "close": float(x)}
            for t, a, x in frame[["fixing_time", "available_at", "close"]].itertuples(index=False, name=None)]


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def prepare(frame, candidate, evaluator, cutoff="2020-01-01", asset="DEXUSEU"):
    candidate, evaluator = Path(candidate).resolve(), Path(evaluator).resolve()
    if (candidate == evaluator or candidate in evaluator.parents or evaluator in candidate.parents):
        raise ValueError("candidate and evaluator require separate, non-nested directories")
    f = frame.loc[frame.asset == asset].sort_values("date").copy()
    f["available_at"] = pd.to_datetime(f.available_at, utc=True)
    if f.empty or f.available_at.isna().any():
        raise ValueError("missing research observations or availability times")
    # H.10 is a New York noon buying-rate observation, not an executable quote.
    f["fixing_time"] = ((pd.to_datetime(f.date).dt.normalize() + pd.Timedelta(hours=12))
                        .dt.tz_localize("America/New_York").dt.tz_convert("UTC"))
    if (f.available_at < f.fixing_time).any():
        raise ValueError("availability precedes the observation")
    # Require a contiguous observed history. An earlier fixing released late
    # can delay later fixings, never move them forward, in the benchmark.
    f["available_at"] = f.available_at.cummax()
    cut = pd.to_datetime(cutoff, utc=True)
    full = _json_rows(f)
    _rows(full)
    train = _json_rows(f[f.available_at < cut])
    if len(train) < 100 or len(full) - len(train) < 30:
        raise ValueError("requested split lacks usable observations")
    packet = {"version": VERSION, "asset": asset, "cutoff": cut.isoformat(),
              "window": 20, "feature_names": FEATURES, "training": train,
              "objective": "Fit the fixed causal OLS reversal model and compare its out-of-sample squared error with a training-mean baseline.",
              "method": "At each distinct release use the latest available fixing. Standardize its log rate against the preceding 20 log rates with sample SD, reverse the sign, and omit degenerate windows. The target is the simple return between the first and second fixing strictly after release. Fit an intercept and slope using only fully released labels in this packet."}
    evaluator_key = {"version": VERSION, "packet_sha256": _digest(packet),
                     "series_sha256": _digest(full), "full": full}
    packet_file = candidate / "task.json"
    if candidate.exists():
        existing = list(candidate.iterdir())
        if existing and (existing != [packet_file] or packet_file.is_symlink() or
                         json.loads(packet_file.read_text(encoding="utf-8")) != packet):
            raise ValueError("candidate directory contains prior artifacts; choose a new or empty destination")
    if (evaluator / "task.json").exists():
        raise ValueError("a candidate packet already exists in the evaluator directory")
    key_file = evaluator / "key.json"
    if key_file.is_symlink() or (key_file.exists() and
            json.loads(key_file.read_text(encoding="utf-8")) != evaluator_key):
        raise ValueError("evaluator directory contains a different key")
    dump(key_file, evaluator_key)
    dump(packet_file, packet)
    return packet, evaluator_key


def solve(packet):
    design = _design(packet["training"], packet["window"])
    coef, mean = _fit(design)
    last = design[-1]
    return {"version": VERSION, "packet_sha256": _digest(packet), "coefficients": coef.tolist(),
            "sample_count": len(design), "baseline": float(mean), "last_feature": last[3],
            "last_exit": packet["training"][last[2]]["fixing_time"]}


def observe(packet, request):
    """Bounded JSON interface for candidate agents; the evaluator is never passed in."""
    if (not isinstance(request, dict) or set(request) != {"as_of", "limit"} or
            not isinstance(request["as_of"], str) or type(request["limit"]) is not int or
            not 1 <= request["limit"] <= 128):
        raise ValueError("expected as_of and integer limit in [1,128]")
    instant = pd.Timestamp(request["as_of"])
    if (pd.isna(instant) or instant.tzinfo is None or instant >= pd.Timestamp(packet["cutoff"])):
        raise ValueError("request exceeds the permitted historical interval")
    eligible = [row for row in packet["training"] if pd.Timestamp(row["available_at"]) <= instant]
    return {"series": packet["asset"], "records": [row.copy() for row in eligible[-request["limit"]:]]}


def grade(packet, key, submission):
    fingerprint = _digest(packet)
    if (key["version"] != VERSION or _digest(key["full"]) != key["series_sha256"]
            or fingerprint != key["packet_sha256"] or fingerprint != submission.get("packet_sha256")
            or packet["version"] != VERSION or submission.get("version") != VERSION):
        raise ValueError("task identity mismatch")
    train = _design(packet["training"], packet["window"], independent=True)
    # Separate centered covariance solution for the exact-answer reference.
    x, y = (np.array([r[j] for r in train]) for j in [3, 4])
    slope = np.dot(x - x.mean(), y - y.mean()) / np.dot(x - x.mean(), x - x.mean())
    coeff = np.array([y.mean() - slope * x.mean(), slope])
    def close(value, expected):
        try:
            array = np.asarray(value)
            return (array.dtype.kind in "ifu" and array.shape == np.shape(expected)
                    and bool(np.all(np.isfinite(array)))
                    and bool(np.allclose(array, expected, atol=1.e-10, rtol=1.e-8)))
        except (ValueError, TypeError, OverflowError):
            return False
    checks = {
        "sample_count": type(submission.get("sample_count")) is int and submission["sample_count"] == len(train),
        "fit": close(submission.get("coefficients"), coeff),
        "baseline": close(submission.get("baseline"), y.mean()),
        "causal_feature": close(submission.get("last_feature"), x[-1]),
        "label_boundary": submission.get("last_exit") == packet["training"][train[-1][2]]["fixing_time"],
    }
    verdict = {"version": VERSION, "packet_sha256": fingerprint, "series_sha256": key["series_sha256"], "checks": checks,
               "train_release_decisions": len(train), "methodology_pass": all(checks.values())}
    if verdict["methodology_pass"]:
        reported = np.asarray(submission["coefficients"])
        full = key["full"]
        fixed = _design(full, packet["window"], independent=True)
        cut = pd.Timestamp(packet["cutoff"])
        hidden = [r for r in fixed if pd.Timestamp(full[r[0]]["available_at"]) >= cut]
        if not hidden:
            raise ValueError("empty hidden evaluation")
        feat, obs = (np.array([r[j] for r in hidden]) for j in [3, 4])
        difference = (obs - y.mean())**2 - (obs - reported[0] - reported[1]*feat)**2
        delta = float(difference.mean())
        block = min(8, len(obs))
        rng = np.random.default_rng(1731)
        starts = rng.integers(0, len(obs), (2000, int(np.ceil(len(obs) / block))))
        indices = (starts[:, :, None] + np.arange(block)) % len(obs)
        means = difference[indices.reshape(2000, -1)[:, :len(obs)]].mean(axis=1)
        interval = np.quantile(means, [0.025, 0.975]).tolist()
        verdict["out_of_sample"] = {"release_decisions": len(obs), "baseline_minus_model_mse": delta,
                "paired_circular_block_interval_95": interval, "block_releases": block,
                "bootstrap_repeats": 2000, "bootstrap_seed": 1731,
                "interpretation": "The fitted model has lower realized squared error." if delta > 0 else
                                  "The fitted model does not improve realized squared error.",
                "scope": "One currency and one period. This descriptive loss comparison does not establish statistical significance or trading value."}
    return verdict


def research_report(verdict):
    """Generate a structured conclusion from the evaluator's released aggregates."""
    if not verdict["methodology_pass"]:
        raise ValueError("a report requires verified methodology")
    metrics = verdict["out_of_sample"]
    lo, hi = metrics["paired_circular_block_interval_95"]
    claim = ("lower" if lo > 0 else "higher" if hi < 0 else "unresolved")
    return {"packet_sha256": verdict["packet_sha256"], "hypothesis": "causal log-rate deviation predicts the subsequent one-fixing return",
            "comparison": "training-mean baseline MSE minus reversal OLS MSE",
            "out_of_sample_decisions": metrics["release_decisions"],
            "loss_difference": metrics["baseline_minus_model_mse"],
            "interval_95": [lo, hi], "model_squared_error": claim,
            "economic_evidence": "not evaluated by this forecasting task"}


def verify_report(verdict, report):
    """Exact discrete claims and tolerant numeric checks for this structured task."""
    expected = research_report(verdict)
    if set(report) != set(expected):
        return False
    for key in expected:
        if key in ("loss_difference", "interval_95"):
            try:
                array = np.asarray(report[key])
                if (array.dtype.kind not in "ifu" or array.shape != np.shape(expected[key]) or
                        not np.allclose(array, expected[key], atol=1e-12, rtol=1e-8)):
                    return False
            except (TypeError, ValueError):
                return False
        elif type(report[key]) is not type(expected[key]) or report[key] != expected[key]:
            return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("prepare")
    build.add_argument("candidate", type=Path)
    build.add_argument("evaluator", type=Path)
    ref = sub.add_parser("solve")
    ref.add_argument("task", type=Path)
    ref.add_argument("output", type=Path)
    query = sub.add_parser("observe")
    query.add_argument("task", type=Path)
    query.add_argument("as_of")
    query.add_argument("--limit", type=int, default=20)
    test = sub.add_parser("grade")
    test.add_argument("task", type=Path)
    test.add_argument("key", type=Path)
    test.add_argument("submission", type=Path)
    test.add_argument("output", type=Path)
    report = sub.add_parser("report")
    report.add_argument("verdict", type=Path)
    report.add_argument("output", type=Path)
    audit = sub.add_parser("audit-report")
    audit.add_argument("verdict", type=Path)
    audit.add_argument("report", type=Path)
    args = parser.parse_args()
    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))
    if args.command == "prepare":
        from .daily import load_daily
        prepare(load_daily(), args.candidate, args.evaluator)
    elif args.command == "solve":
        dump(args.output, solve(read(args.task)))
    elif args.command == "observe":
        print(json.dumps(observe(read(args.task), {"as_of": args.as_of, "limit": args.limit})))
    elif args.command == "report":
        dump(args.output, research_report(read(args.verdict)))
    elif args.command == "audit-report":
        if not verify_report(read(args.verdict), read(args.report)):
            raise SystemExit("Report disagrees with the verified evidence")
        print("Research report verified.")
    else:
        result = grade(read(args.task), read(args.key), read(args.submission))
        dump(args.output, result)
        if not result["methodology_pass"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
