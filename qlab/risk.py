"""Reproduce the FX risk study and independent displayed-liquidity stress."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from .risk_exports import make_export, primary_comparison, summarize_forecasts
from .risk_liquidity import summarize_quotes
from .risk_models import forecast
from .risk_report import write_paper

ROOT = Path(__file__).resolve().parents[1]


def summarize_liquidity(profiles, description):
    """Equal-date-weighted summarization of event-weighted session statistics."""
    rows = []
    for (asset, condition), group in profiles.groupby(["asset", "condition"]):
        rows.append(dict(asset=asset, condition=condition, dates=len(group),
                         quotes=int(group.quotes.sum()),
                         mean_bid_crossing_bps=float(group.mean_bid_crossing_bps.mean()),
                         mean_unpriced_fraction=float(group.mean_unpriced_fraction.mean()),
                         date_mean_median_spread_bps=float(group.median_spread_bps.mean()),
                         date_mean_median_bid_size=float(group.median_bid_size.mean())))
    return dict(source_description=description,
                size_convention="Native displayed bid quantity; session-median shock in same units",
                cost_convention="Bps versus midpoint for an immediate sale at best bid",
                profiles=rows, sessions=profiles.to_dict(orient="records"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, sort_keys=True) + "\n",
                    encoding="utf-8", newline="\n")


def run(daily, profiles, description, cfg, out):
    out.mkdir(parents=True, exist_ok=True)
    _, outputs = forecast(daily, cfg)
    scores = summarize_forecasts(outputs, cfg)
    primary = primary_comparison(outputs, cfg)
    liquidity = summarize_liquidity(profiles, description)
    fields = ["date", "asset", "close", "available_at"]
    ordered = daily.loc[daily.asset.isin(cfg["assets"]), fields].sort_values(["date", "asset"])
    provenance = {
        "daily_panel_sha256": hashlib.sha256(ordered.to_csv(index=False, lineterminator="\n",
            float_format="%.16g").encode()).hexdigest(),
        "liquidity_session_profiles_sha256": hashlib.sha256(profiles.sort_values(["date","asset","condition"])
            .to_csv(index=False, lineterminator="\n", float_format="%.16g").encode()).hexdigest(),
        "config_sha256": hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
    }
    export = make_export(daily, outputs, scores, liquidity, cfg, provenance)
    write_json(out / "scores.json", {"primary": primary, "scores": scores})
    write_json(out / "p6-v1.json", export)
    write_paper(out, outputs, scores, primary, export, cfg)
    return export


def main():
    from .daily import load_daily
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/risk.json")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/risk")
    from .risk_data import PROFILE_SNAPSHOT, canonical_profiles, load_profiles
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--quote-cache", type=Path, help="Rederive liquidity profiles from verified raw files")
    source.add_argument("--profiles", type=Path, default=PROFILE_SNAPSHOT, help="Frozen aggregate JSON snapshot")
    source.add_argument("--quotes", type=Path, help="Standardized CSV with date, asset, bid, ask, bid_size")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if args.quotes:
        profiles = summarize_quotes(pd.read_csv(args.quotes))
        description = "User-supplied sample of displayed top-of-book quotes."
    elif args.quote_cache is not None:
        profiles, description = canonical_profiles(args.quote_cache)
    else:
        profiles, description = load_profiles(args.profiles)
    run(load_daily(), profiles, description, cfg, args.out)


if __name__ == "__main__":
    main()
