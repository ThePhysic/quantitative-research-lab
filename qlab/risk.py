"""Reproduce the FX risk study and independent displayed-liquidity stress."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from .risk_exports import LIQUIDITY_SEMANTICS, make_export, primary_comparison, registered_fx, summarize_forecasts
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
    return dict(source_description=description, **LIQUIDITY_SEMANTICS,
                profiles=rows, sessions=profiles.to_dict(orient="records"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, sort_keys=True) + "\n",
                    encoding="utf-8", newline="\n")


def panel_digest(daily, assets):
    fields = ["date", "asset", "close", "available_at"]
    ordered = daily.loc[daily.asset.isin(assets), fields].sort_values(["date", "asset"])
    return hashlib.sha256(ordered.to_csv(index=False, lineterminator="\n", float_format="%.16g").encode()).hexdigest()


def vintage_sensitivity(reference_primary, reference_scores, reference_forecasts, daily, cfg, provenance):
    """Post-evaluation sensitivity using the same estimators and target intervals."""
    _, forecasts = forecast(daily, cfg)
    def test_intervals(frame):
        return frame.loc[frame.date >= cfg["test_start"], ["origin", "date"]].drop_duplicates().reset_index(drop=True)
    if not test_intervals(forecasts).equals(test_intervals(reference_forecasts)):
        raise ValueError("Alternative panel has different held-out forecast intervals")
    alternate_primary = primary_comparison(forecasts, cfg)["test"]
    alternate_scores = summarize_forecasts(forecasts, cfg)
    reference = reference_primary["test"]
    basket = {}
    for model in ["static", *(f"filtered_{w}" for w in cfg["tail_windows"])]:
        match = lambda row: row["model"] == model and row["split"] == "test" and row["asset"] == "equal_weight"
        original = next(row for row in reference_scores if match(row))
        adjusted = next(row for row in alternate_scores if match(row))
        basket[model] = {"current_exceptions": original["exceptions"], "audited_exceptions": adjusted["exceptions"],
                         "current_quantile_loss": original["mean_quantile_score"],
                         "audited_quantile_loss": adjusted["mean_quantile_score"]}
    result = {
        "current_primary": reference, "audited_primary": alternate_primary,
        "change_in_mean_qlike": alternate_primary["mean"] - reference["mean"],
        "equal_weight_basket": basket,
    }
    alternate_digest = panel_digest(daily, cfg["assets"])
    if registered_fx(provenance) and alternate_digest == "2ba8119eb9f00984e90a91b6db05deece08143c27b34413d1be61199f0685b80":
        from .daily_vintages import AUDIT_RECORD
        audit_text = AUDIT_RECORD.read_text(encoding="utf-8")
        result.update(classification="Post-evaluation vintage sensitivity on the same holdout",
                      archive_checks=json.loads(audit_text)["tally"]["held_out"],
                      archive_sha256_lf_utf8=hashlib.sha256(audit_text.encode()).hexdigest(),
                      audit_record="data/manifests/daily-vintage-audit.json")
    else:
        result.update(classification="Post-evaluation supplied-panel sensitivity on the same holdout",
                      alternative_daily_panel_sha256=alternate_digest)
    return result


def run(daily, profiles, description, cfg, out, audited_daily=None):
    out.mkdir(parents=True, exist_ok=True)
    _, outputs = forecast(daily, cfg)
    scores = summarize_forecasts(outputs, cfg)
    primary = primary_comparison(outputs, cfg)
    liquidity = summarize_liquidity(profiles, description)
    provenance = {
        "daily_panel_sha256": panel_digest(daily, cfg["assets"]),
        "liquidity_session_profiles_sha256": hashlib.sha256(profiles.sort_values(["date","asset","condition"])
            .to_csv(index=False, lineterminator="\n", float_format="%.16g").encode()).hexdigest(),
        "config_sha256": hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
    }
    export = make_export(daily, outputs, scores, liquidity, cfg, provenance)
    measurements = {"primary": primary, "scores": scores}
    if audited_daily is not None:
        measurements["vintage_sensitivity"] = vintage_sensitivity(primary, scores, outputs, audited_daily, cfg, provenance)
    write_json(out / "scores.json", measurements)
    write_json(out / "p6-v1.json", export)
    write_paper(out, outputs, scores, primary, export, cfg, measurements.get("vintage_sensitivity"))
    return export


def main():
    from .daily import load_daily
    from .daily_vintages import load_audited_daily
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
    run(load_daily(), profiles, description, cfg, args.out, audited_daily=load_audited_daily())


if __name__ == "__main__":
    main()
