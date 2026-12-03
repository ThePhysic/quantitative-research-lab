"""Time a real, multi-asset rolling feature workload against a direct implementation."""
import argparse
import cProfile
import hashlib
import json
import platform
import statistics
import time
import tracemalloc
from pathlib import Path
import pstats

import numpy as np
import pandas as pd

from .features import prior_log_deviation as rolling


WINDOWS = (10, 20, 60, 120)


def direct(series, window):
    values = np.log(np.asarray(series, dtype=float))
    out = np.full(len(values), np.nan)
    for t in range(window, len(values)):
        history = values[t-window:t]
        vol = history.std(ddof=1)
        if vol > 1e-12:
            out[t] = (values[t] - history.mean()) / vol
    return out


def workload(series):
    def run(fn):
        return np.concatenate([fn(values, w) for values in series for w in WINDOWS])
    return run


def measure(run, fn, repeats):
    durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = run(fn)
        durations.append(time.perf_counter() - start)
    # Measure allocation separately: tracing Python allocation slows direct loops.
    tracemalloc.start()
    try:
        run(fn)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    profiler = cProfile.Profile()
    profiler.runcall(run, fn)
    stats = pstats.Stats(profiler).strip_dirs().stats
    hot = sorted(stats.items(), key=lambda item: item[1][2], reverse=True)[:6]
    profile = [{"function": f"{key[0]}:{key[1]} {key[2]}", "calls": value[1],
                "self_seconds": value[2]} for key, value in hot]
    return result, {"seconds": durations, "median_seconds": statistics.median(durations),
                    "peak_traced_bytes": peak, "profile_separate_pass": profile}


def benchmark(frame, repeats=3):
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be positive")
    ordered = frame[["asset", "date", "close"]].sort_values(["asset", "date"])
    if (ordered.empty or ordered.isna().any().any() or ordered.duplicated(["asset", "date"]).any()
            or not np.isfinite(ordered.close).all() or (ordered.close <= 0).any()):
        raise ValueError("expected unique dated asset observations with positive finite prices")
    series = []
    fingerprint = hashlib.sha256()
    for asset, observations in ordered.groupby("asset", sort=True):
        prices = observations.close.to_numpy(dtype="<f8")
        dates = pd.DatetimeIndex(observations.date).as_unit("ns").asi8.astype("<i8")
        label = asset.encode("utf-8")
        fingerprint.update(len(label).to_bytes(8, "little") + label)
        fingerprint.update(len(dates).to_bytes(8, "little"))
        fingerprint.update(dates.tobytes())
        fingerprint.update(prices.tobytes())
        series.append(prices)
    run = workload(series)
    for fn in (direct, rolling):
        fn(series[0][:250], WINDOWS[0])
    a, baseline = measure(run, direct, repeats)
    b, optimized = measure(run, rolling, repeats)
    np.testing.assert_allclose(a, b, rtol=1e-7, atol=1e-8, equal_nan=True)
    if not np.isfinite(a).any():
        raise ValueError("benchmark has no finite reference outputs")
    return {"schema_version": 1, "workload": "Prior-window log-rate deviations, sample SD",
            "assets": sorted(frame.asset.unique()), "observations": len(frame),
            "lookbacks": list(WINDOWS), "outputs": len(a), "valid": int(np.isfinite(a).sum()),
            "first": str(frame.date.min()), "last": str(frame.date.max()), "frequency": "H.10 business-day fixes",
            "input_sha256": fingerprint.hexdigest(),
            "direct": baseline, "rolling": optimized,
            "max_abs_error": float(np.nanmax(np.abs(a-b))),
            "median_speedup": baseline["median_seconds"] / optimized["median_seconds"],
            "environment": {"system": platform.platform(), "cpu": platform.processor() or platform.machine(),
                            "python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__},
            "method": "Single process, one short warm-up per algorithm, fixed asset/window order. Timings include feature allocation and concatenation, exclude file IO. Traced peak is allocated memory visible to tracemalloc, measured in a separate pass and excludes resident input/interpreter memory."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/benchmark.json"))
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    from .daily import load_daily
    result = benchmark(load_daily(), args.repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
