"""Time-block inference, exploratory diagnostics, and sensitivity summaries."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .mean_core import ASSETS, DEV, FEATURE_GROUPS, point_features

MODELS = ("zero", "mean", *FEATURE_GROUPS)


def block_mean(values, *, n_boot=1999, block=8, seed=541):
    """Calendar-week cluster averages, retaining no-exposure weeks as missing."""
    v = np.asarray(values, dtype=float)
    if v.ndim != 1 or len(v) < 2 * block or not np.isfinite(v).any():
        raise ValueError("insufficient week clusters for the registered inference")
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(v), size=(n_boot, int(np.ceil(len(v) / block))))
    idx = (starts[:, :, None] + np.arange(block)) % len(v)
    bootstrap = np.nanmean(v[idx.reshape(n_boot, -1)[:, :len(v)]], axis=1)
    bootstrap = bootstrap[np.isfinite(bootstrap)]
    mean = np.nanmean(v)
    p = (1 + np.sum(bootstrap - mean >= mean)) / (1 + len(bootstrap))
    return {"mean": mean, "low": np.quantile(bootstrap, .025), "high": np.quantile(bootstrap, .975),
            "p": p, "weeks": int(np.isfinite(v).sum())}


def holm(pvalues):
    p = np.asarray(pvalues)
    order = np.argsort(p)
    corrected = np.empty_like(p, dtype=float)
    corrected[order] = np.minimum(1., np.maximum.accumulate((len(p)-np.arange(len(p))) * p[order]))
    return corrected.tolist()


def summarize(pred):
    summary, by_asset, by_regime = [], [], []
    pred = pred.assign(sample=np.where(pred.asset.isin(DEV), "fitted currencies", "CHF transfer"))
    for (fold, h, sample), group in pred.groupby(["fold", "horizon", "sample"]):
        y = group.actual.to_numpy()
        for name in MODELS:
            err = y - group[name].to_numpy()
            summary.append({"fold": fold, "horizon": int(h), "sample": sample, "model": name,
                            "rmse_bps": 1e4 * np.sqrt(np.mean(err**2)),
                            "r2_vs_zero": 1 - (err @ err)/(y @ y), "rows": len(y)})
    primary = pred[(pred.fold == "final") & (pred.horizon == 1) & pred.asset.isin(DEV)].copy()
    for (asset, year), rows in primary.groupby(["asset", primary.decision.dt.year]):
        y = rows.actual.to_numpy()
        by_asset.append({"asset": asset, "year": int(year), "rmse_bps": 1e4*np.sqrt(((rows.regime - y)**2).mean()),
                         "r2_vs_zero": 1 - np.mean((rows.regime - y)**2)/np.mean(y**2)})
    primary["signed_reversal"] = (-np.sign(primary.z20)*primary.actual).where(primary.z20.abs() >= 1)
    primary["mse_gain"] = (primary.actual-primary.linear20)**2 - (primary.actual-primary.regime)**2
    tests = {t: block_mean(primary.groupby("decision")[t].mean()) for t in ("signed_reversal", "mse_gain")}
    for t, adjusted in zip(tests.values(), holm([x["p"] for x in tests.values()])):
        t["holm_p"] = adjusted
    for flag, rows in primary.groupby("high_vol"):
        signed = rows.signed_reversal.dropna()
        by_regime.append({"regime": "high" if flag else "low",
                          "extreme_observations": len(signed), "reversal_bps": 1e4*signed.mean()})
    return {"errors": summary, "asset_year_errors": by_asset, "conditions": by_regime, "tests": tests}


def pair_study(daily, panel):
    cols = ["date", "available_at", "close"]
    a = daily[daily.asset.eq("DEXUSEU")][cols].merge(daily[daily.asset.eq("DEXUSUK")][cols], on="date",
                                                    suffixes=("_eu", "_gb"), validate="one_to_one")
    a["close"] = a.close_eu / a.close_gb
    a["available_at"] = pd.to_datetime(a[["available_at_eu", "available_at_gb"]].max(axis=1), utc=True).dt.tz_localize(None)
    a["date"] = pd.to_datetime(a.date, utc=True).dt.tz_localize(None)
    feat = point_features(a)
    obs = panel[panel.asset.eq(DEV[0])][["decision", "entry", "exit1"]].copy()
    obs = pd.merge_asof(obs.sort_values("decision"), feat.rename(columns={"date":"source_date"})[["available_at","source_date","z60"]],
                        left_on="decision", right_on="available_at", direction="backward")
    rate = a.set_index("date").close
    obs["y"] = obs.exit1.map(rate) / obs.entry.map(rate) - 1
    obs = obs[(obs.decision >= "2021") & (obs.exit1 < "2026") & obs.z60.notna() & obs.y.notna()
               & ((obs.decision-obs.source_date) <= pd.Timedelta(days=21))]
    signed = (-np.sign(obs.z60)*obs.y).where(obs.z60.abs() >= 1)
    interval = block_mean(signed)
    return {"weeks": len(obs), "extreme_weeks": interval["weeks"],
            "reversal_bps": 1e4*interval["mean"], "low_bps": 1e4*interval["low"], "high_bps": 1e4*interval["high"]}


def development_diagnostics(daily):
    d = daily[daily.asset.isin(DEV) & (pd.to_datetime(daily.date) < "2012")].copy()
    diagnostics = []
    for asset, rows in d.groupby("asset"):
        log_return = np.log(rows.sort_values("date").close).diff().dropna()
        diagnostics.append({"asset": asset, "return_observations": len(log_return),
                            "lag1": log_return.autocorr(1), "abs_lag1": log_return.abs().autocorr(1),
                            "excess_kurtosis": log_return.kurt()})
    return diagnostics
