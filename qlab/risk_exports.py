"""Construct and validate P6 research calibration artifacts."""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from .risk_models import build_panel, circular_interval, drawdown


def summarize_forecasts(outputs, cfg):
    rows = []
    outputs = outputs.assign(split=np.where(outputs.date < pd.Timestamp(cfg["test_start"]), "validation", "test"))
    for (split, asset, model), group in outputs.groupby(["split", "asset", "model"], sort=True):
        hits = group.exception.to_numpy()
        tail = group.loc[hits]
        # Never bridge the split or instrument boundary when measuring clustering.
        prior = hits[:-1]
        hit_interval = circular_interval(hits, cfg["block_length"], cfg["bootstrap_repetitions"], cfg["seed"])
        rows.append(dict(split=split, asset=asset, model=model, n=len(group),
                         exceptions=int(hits.sum()), exception_rate=float(hits.mean()),
                         calibration_ci95=hit_interval,
                         conditional_after_exception=float(hits[1:][prior].mean()) if prior.any() else None,
                         mean_exception_loss=float(tail.loss.mean()) if len(tail) else None,
                         mean_es_on_exceptions=float(tail.es.mean()) if len(tail) else None,
                         mean_qlike=float(group.qlike.mean()),
                         mean_quantile_score=float(((cfg["confidence"] -
                            (group.loss < group["var"]).astype(float)) * (group.loss - group["var"])).mean())))
    return rows


def primary_comparison(outputs, cfg):
    sub = outputs[outputs.asset.isin(cfg["assets"])]
    daily = sub.groupby(["date", "model"]).qlike.mean().unstack()
    delta = daily[f"filtered_{cfg['tail_windows'][0]}"] - daily["static"]
    result = {}
    for name, data in (("validation", delta[delta.index < cfg["test_start"]]),
                       ("test", delta[delta.index >= cfg["test_start"]])):
        result[name] = dict(n_dates=len(data), mean=float(data.mean()), intervals={
            str(length): circular_interval(data, length, cfg["bootstrap_repetitions"], cfg["seed"])
            for length in (10, cfg["block_length"], 40)})
    return result


def stress_scenarios(returns, cfg):
    scenarios = []
    stress_day = pd.Series(False, index=returns.index)
    for start, end in cfg["stress_windows"].values():
        stress_day.loc[start:end] = True
    for name, (start, end) in cfg["stress_windows"].items():
        sub = returns.loc[start:end]
        if len(sub) < 2:
            raise ValueError(f"Empty stress window {name}")
        worst = sub.equal_weight.idxmin()
        # Match the length of each event, excluding rolling windows touching
        # any registered stress episode. Overlapping windows are descriptive.
        n = len(sub)
        ordinary = stress_day.rolling(n).sum().eq(0)
        pair_corr = pd.concat(
            [returns[a].rolling(n).corr(returns[b]) for a, b in combinations(cfg["assets"], 2)], axis=1)
        ordinary_mean_corr = pair_corr.dropna().mean(axis=1).loc[ordinary]
        if ordinary_mean_corr.empty:
            raise ValueError(f"No ordinary windows comparable in length to {name}")
        scenarios.append(dict(
            ordinary_correlation=dict(n_windows=len(ordinary_mean_corr),
                median=float(ordinary_mean_corr.median()),
                p10=float(ordinary_mean_corr.quantile(.1)),
                p90=float(ordinary_mean_corr.quantile(.9))),
            name=name, start=str(sub.index.min().date()), end=str(sub.index.max().date()),
            n_intervals=len(sub), compounded_change=(1 + sub).prod().sub(1).to_dict(),
            max_drawdown=sub.apply(drawdown).to_dict(),
            daily_correlation=sub[cfg["assets"]].corr().to_numpy().tolist(),
            worst_basket_interval=dict(end=str(worst.date()), shocks=sub.loc[worst].to_dict())))
    return scenarios


def make_export(daily, outputs, evaluations, liquidity, cfg, provenance):
    assets = cfg["assets"]
    ret, _, ready = build_panel(daily, assets)
    latest = outputs[(outputs.date == outputs.date.max()) &
                     (outputs.model == f"filtered_{cfg['tail_windows'][0]}")]
    origin = latest.origin.iloc[0]
    known = ret.loc[ready < origin]
    cov_sample = known[assets].tail(250)
    calibration = {row["asset"]: row for row in evaluations
                   if row["split"] == "test" and row["model"] == latest.model.iloc[0]}
    profiles = {}
    for row in latest.itertuples(index=False):
        item = calibration[row.asset]
        profiles[row.asset] = {
            "sigma_per_interval": float(np.sqrt(row.variance)),
            "var_loss_fraction": row.var, "es_loss_fraction": row.es,
            "calibration": {"test_intervals": item["n"],
                            "exceptions": item["exceptions"],
                            "exception_rate_ci95": item["calibration_ci95"]}}
    export = {
        "schema_version": "1.0.0", "study_id": cfg["study_id"], "provenance": provenance,
        "asset_order": assets, "forecast_origin_utc": origin.isoformat() + "Z",
        "last_publication_used_utc": latest.latest_available_at.iloc[0].isoformat() + "Z",
        "forecast_mark_date": latest.date.iloc[0].date().isoformat(),
        "confidence": cfg["confidence"], "horizon": "one joint observed FX mark interval",
        "currency": "USD", "loss_convention": "negative simple USD spot return on long asset",
        "assumptions": ["Zero conditional mean", "No carry, fees or funding",
                        "Fixed six-currency universe", "Equal-weight basket rebalanced each joint date",
                        "Forecasts use modeled release availability of current-vintage H.10 data"],
        "volatility_decay": cfg["ewma_lambda"], "filtered_history": cfg["tail_windows"][0],
        "profiles": profiles,
        "dependence": {"observations": len(cov_sample), "first": str(cov_sample.index[0].date()),
                       "last": str(cov_sample.index[-1].date()),
                       "covariance": cov_sample.cov().to_numpy().tolist(),
                       "correlation": cov_sample.corr().to_numpy().tolist()},
        "stress_scenarios": stress_scenarios(ret, cfg),
        "liquidity": liquidity,
    }
    validate_export(export)
    return export


def validate_export(obj):
    """Validate the v1 contract before writing or consuming a calibration."""
    if obj["schema_version"] != "1.0.0" or not 0 < obj["confidence"] < 1:
        raise ValueError("Unknown version or invalid confidence")
    assets = obj["asset_order"]
    if len(set(assets)) != len(assets) or set(obj["profiles"]) != set(assets) | {"equal_weight"}:
        raise ValueError("Inconsistent instrument axis")
    published, origin = map(pd.Timestamp, [obj["last_publication_used_utc"], obj["forecast_origin_utc"]])
    if published >= origin or origin.tzinfo is None or not obj["provenance"]:
        raise ValueError("Invalid availability or provenance")
    for asset, profile in obj["profiles"].items():
        sigma, q, es = (profile[key] for key in ("sigma_per_interval", "var_loss_fraction", "es_loss_fraction"))
        if not np.isfinite([sigma, q, es]).all() or sigma <= 0 or es < q - 1e-14:
            raise ValueError(f"Invalid scale or upper-tail integral in {asset}")
        low, high = profile["calibration"]["exception_rate_ci95"]
        if not 0 <= low <= high <= 1:
            raise ValueError("Invalid interval")
    for name in ("covariance", "correlation"):
        matrix = np.asarray(obj["dependence"][name], dtype=float)
        if (matrix.shape != (len(assets), len(assets)) or not np.isfinite(matrix).all()
                or not np.allclose(matrix, matrix.T) or np.linalg.eigvalsh(matrix).min() < -1e-12):
            raise ValueError(f"Invalid {name} matrix")
        if name == "correlation" and not np.allclose(np.diag(matrix), 1):
            raise ValueError("Invalid correlation diagonal")

    dependence = obj["dependence"]
    if dependence["observations"] < 2 or pd.Timestamp(dependence["last"], tz="UTC") >= origin:
        raise ValueError("Invalid historical covariance window")
    for scenario in obj["stress_scenarios"]:
        sub_assets = set(assets) | {"equal_weight"}
        shock = scenario["worst_basket_interval"]["shocks"]
        if (scenario["n_intervals"] < 2 or set(shock) != sub_assets
                or not np.isfinite(list(shock.values())).all()):
            raise ValueError("Invalid stress interval")
        ordinary = scenario["ordinary_correlation"]
        if (ordinary["n_windows"] < 1 or
                not -1.00000001 <= ordinary["p10"] <= ordinary["median"] <= ordinary["p90"] <= 1.00000001):
            raise ValueError("Invalid ordinary-window correlation profile")
        corr = np.asarray(scenario["daily_correlation"])
        if (corr.shape != (len(assets), len(assets)) or not np.isfinite(corr).all()
                or not np.allclose(corr, corr.T) or not np.allclose(np.diag(corr), 1)):
            raise ValueError("Invalid stress dependence")
        for field in ("compounded_change", "max_drawdown"):
            values = scenario[field]
            if set(values) != sub_assets or not np.isfinite(list(values.values())).all():
                raise ValueError("Invalid scenario axis or values")
        if any(not -1 <= value <= 0 for value in scenario["max_drawdown"].values()):
            raise ValueError("Invalid signed spot drawdown")
    if not obj["liquidity"]["profiles"]:
        raise ValueError("Empty liquidity profiles")
    for row in obj["liquidity"]["profiles"]:
        if (row["dates"] < 1 or row["quotes"] < row["dates"]
                or not np.isfinite(row["mean_bid_crossing_bps"])
                or row["mean_bid_crossing_bps"] < 0
                or not 0 <= row["mean_unpriced_fraction"] <= 1):
            raise ValueError("Invalid quote capacity or cost")
