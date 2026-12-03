"""Run the registered historical FX mean-reversion study from a prepared checkout."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from .mean_core import ASSETS, DEV, fit_forecasts, prepare
from .mean_portfolio import portfolios
from .mean_report import render
from .mean_stats import development_diagnostics, pair_study, summarize


def run(daily: pd.DataFrame, output: Path, *, audited_daily: pd.DataFrame | None = None) -> dict:
    root = Path(__file__).resolve().parents[1]
    protocol = (root / "configs" / "mean-protocol.md").read_text(encoding="utf-8")
    frame = daily.loc[daily.asset.isin(ASSETS), ["date", "asset", "available_at", "close"]].copy()
    frame["date"] = pd.to_datetime(frame.date, utc=True).dt.tz_localize(None)
    frame["available_at"] = pd.to_datetime(frame.available_at, utc=True)
    frame = frame.loc[frame.date.between("2001-01-01", "2025-12-31")].sort_values(["asset", "date"])
    if frame.duplicated(["asset", "date"]).any():
        raise ValueError("duplicate currency observations")
    processed = prepare(frame)
    pred, fits = fit_forecasts(processed)
    result = summarize(pred)
    result.update({"schema": "mean-reversion-study/1", "input_rows": len(frame),
                   "asset_units": "USD per foreign currency unit",
                   "first_date": str(frame.date.min().date()), "last_date": str(frame.date.max().date()),
                   "protocol_sha256": hashlib.sha256(protocol.encode()).hexdigest(),
                   "input_sha256": hashlib.sha256(frame.to_csv(index=False, lineterminator="\n",
                                                   float_format="%.17g").encode()).hexdigest(),
                   "fits": fits, "pair": pair_study(frame, processed),
                   "development_diagnostics": development_diagnostics(frame),
                   "portfolios": portfolios(processed, pred),
                   "python_version": platform.python_version(),
                   "versions": {p: version(p) for p in ("numpy","pandas","scipy","scikit-learn","matplotlib")}})
    output.mkdir(parents=True, exist_ok=True)
    (output/"study.json").write_text(json.dumps(result, allow_nan=False, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    dated = processed[processed.asset.eq(DEV[0])].set_index("decision").exit1.reindex(
        sorted(pred.query("horizon == 1 and fold == 'final' and asset in @DEV").decision.unique()))
    render(output, result, dated)
    if audited_daily is not None:
        from .mean_vintage import sensitivity, section
        audit = sensitivity(frame, audited_daily, processed, result)
        (output/"vintage.json").write_text(json.dumps(audit, allow_nan=False, indent=2, sort_keys=True)+"\n", encoding="utf-8")
        with (output/"paper.md").open("a", encoding="utf-8") as paper:
            paper.write("\n" + section(audit))
    trials = pd.DataFrame(result["errors"]).sort_values(["fold","horizon","sample","model"])
    trials.to_csv(output/"trials.csv", index=False, lineterminator="\n", float_format="%.12g")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/mean"))
    args = parser.parse_args()
    from .daily import load_daily

    from .daily_vintages import load_audited_daily
    run(load_daily(), args.output, audited_daily=load_audited_daily())
    print(args.output/"paper.md")


if __name__ == "__main__":
    main()
