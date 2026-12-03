"""Construct and validate P6 research calibration artifacts."""
from __future__ import annotations

from itertools import combinations
from numbers import Integral
import re

import numpy as np
import pandas as pd

from .risk_models import build_panel, circular_interval, drawdown

# Normalized inputs of the FX comparison registered in bd1a629.
REGISTERED_STUDY = "risk-fx-liquidity-v1"
REGISTERED_CONFIG = "51dff0493cd43eb9a2598acdc692e86b55e5b506b0413f8954ad3e6010e56066"
REGISTERED_PANEL = "c309998c8918fbf5b5cafe6080be2766afc4bb8910b8c9561a7e1c33e22c37e5"
REGISTERED_LIQUIDITY = "7d3a89e1931db4420d196171280c95f72352725d286df3570ede743b7fa25002"
SPOT_SEMANTICS = {
    "horizon": "one joint observed FX mark interval",
    "currency": "USD",
    "loss_convention": "negative simple USD spot return on long asset",
}
LIQUIDITY_SEMANTICS = {
    "size_convention": "Native displayed bid quantity; session-median shock in same units",
    "cost_convention": "Bps versus midpoint for an immediate sale at best bid",
}


def registered_fx(provenance):
    return (provenance.get("config_sha256") == REGISTERED_CONFIG
            and provenance.get("daily_panel_sha256") == REGISTERED_PANEL)


def registered_bundle(provenance):
    return registered_fx(provenance) and provenance.get("liquidity_session_profiles_sha256") == REGISTERED_LIQUIDITY


def _assumptions(assets, provenance):
    return ["Zero conditional mean", "No carry, fees or funding",
            "Fixed six-currency universe" if len(assets) == 6 else f"Fixed {len(assets)}-currency universe",
            "Equal-weight basket rebalanced each joint date",
            "Forecasts use modeled release availability of current-vintage H.10 data"
            if provenance.get("daily_panel_sha256") == REGISTERED_PANEL else
            "Forecasts use the supplied observation availability timestamps"]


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
    study_id = cfg["study_id"]
    if study_id == REGISTERED_STUDY and not registered_bundle(provenance):
        suffix = "-".join(provenance[k][:12] for k in ("config_sha256", "daily_panel_sha256", "liquidity_session_profiles_sha256"))
        study_id = f"{study_id}-exploratory-{suffix}"
    export = {
        "schema_version": "1.0.0", "study_id": study_id, "provenance": provenance,
        "asset_order": assets, "forecast_origin_utc": origin.isoformat() + "Z",
        "last_publication_used_utc": latest.latest_available_at.iloc[0].isoformat() + "Z",
        "forecast_mark_date": latest.date.iloc[0].date().isoformat(),
        "confidence": cfg["confidence"], **SPOT_SEMANTICS,
        "assumptions": _assumptions(assets, provenance),
        "volatility_decay": cfg["ewma_lambda"], "filtered_history": cfg["tail_windows"][0],
        "profiles": profiles,
        "dependence": {"observations": len(cov_sample), "first": str(cov_sample.index[0].date()),
                       "last": str(cov_sample.index[-1].date()),
                       "covariance": cov_sample.cov().to_numpy().tolist(),
                       "correlation": cov_sample.corr().to_numpy().tolist()},
        "stress_scenarios": stress_scenarios(ret.loc[:cfg["test_end"]], cfg),
        "liquidity": liquidity,
    }
    validate_export(export)
    return export


def _utc_instant(value):
    instant = pd.Timestamp(value)
    if pd.isna(instant) or instant.tzinfo is None:
        raise ValueError("Expected a timezone-aware instant")
    return instant.tz_convert("UTC")


def _mark_date(value):
    day = pd.Timestamp(value)
    if pd.isna(day) or day.tzinfo is not None or day != day.normalize():
        raise ValueError("Expected an observation date")
    return day.tz_localize("UTC")


def _count(value, minimum):
    return isinstance(value, Integral) and not isinstance(value, bool) and value >= minimum


def _matrix(values, size, name):
    matrix = np.asarray(values, dtype=float)
    if (matrix.shape != (size, size) or not np.isfinite(matrix).all()
            or not np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-14)
            or np.linalg.eigvalsh(matrix).min() < -1e-12 * np.max(np.abs(matrix))):
        raise ValueError(f"Invalid {name} matrix")
    if name == "correlation" and not np.allclose(np.diag(matrix), 1, atol=1e-12, rtol=0):
        raise ValueError("Invalid correlation diagonal")
    return matrix


def validate_export(obj):
    """Validate the v1 contract before writing or consuming a calibration."""
    if obj["schema_version"] != "1.0.0" or not 0 < obj["confidence"] < 1:
        raise ValueError("Unknown version or invalid confidence")
    assets = obj["asset_order"]
    if (not isinstance(assets, list) or not all(isinstance(a, str) and a.strip() for a in assets)
            or len(assets) < 2 or "equal_weight" in assets or len(set(assets)) != len(assets)
            or set(obj["profiles"]) != set(assets) | {"equal_weight"}):
        raise ValueError("Inconsistent instrument axis")
    published, origin = map(_utc_instant, [obj["last_publication_used_utc"], obj["forecast_origin_utc"]])
    mark = _mark_date(obj["forecast_mark_date"])
    digests = ("daily_panel_sha256", "liquidity_session_profiles_sha256", "config_sha256")
    if (published >= origin or origin >= mark or
            any(not re.fullmatch("[0-9a-fA-F]{64}", str(obj["provenance"].get(k, ""))) for k in digests)):
        raise ValueError("Invalid availability or provenance")
    study_id = obj.get("study_id")
    if (not isinstance(study_id, str) or not study_id.strip()
            or (study_id == REGISTERED_STUDY) != registered_bundle(obj["provenance"])):
        raise ValueError("Invalid study identifier for the supplied provenance")
    if any(obj.get(key) != value for key, value in SPOT_SEMANTICS.items()):
        raise ValueError("Invalid spot forecast horizon, currency or loss convention")
    assumptions = obj.get("assumptions")
    if (not isinstance(assumptions, list) or not all(isinstance(a, str) for a in assumptions)
            or sorted(assumptions) != sorted(_assumptions(assets, obj["provenance"]))):
        raise ValueError("Inconsistent spot risk assumptions")
    if not (0 < obj["volatility_decay"] < 1 and _count(obj["filtered_history"], 1)):
        raise ValueError("Invalid volatility filter parameters")
    for asset, profile in obj["profiles"].items():
        sigma, q, es = (profile[key] for key in ("sigma_per_interval", "var_loss_fraction", "es_loss_fraction"))
        if not np.isfinite([sigma, q, es]).all() or sigma <= 0 or es < q - 1e-14:
            raise ValueError(f"Invalid scale or upper-tail integral in {asset}")
        calibration = profile["calibration"]
        low, high = calibration["exception_rate_ci95"]
        count, hits = calibration["test_intervals"], calibration["exceptions"]
        if not (_count(count, 1) and _count(hits, 0) and hits <= count and 0 <= low <= high <= 1):
            raise ValueError("Invalid exception count or interval")
    dependence = obj["dependence"]
    first, last = map(_mark_date, (dependence["first"], dependence["last"]))
    if not (_count(dependence["observations"], 2) and first < last <= published):
        raise ValueError("Invalid historical covariance window")
    size = len(assets)
    covariance = _matrix(dependence["covariance"], size, "covariance")
    correlation = _matrix(dependence["correlation"], size, "correlation")
    if (np.diag(covariance) <= 0).any():
        raise ValueError("Nonpositive historical variance")
    sd = np.sqrt(np.diag(covariance))
    if not np.allclose(covariance / np.outer(sd, sd), correlation, rtol=1e-8, atol=1e-12):
        raise ValueError("Covariance and correlation disagree")
    for scenario in obj["stress_scenarios"]:
        sub_assets = set(assets) | {"equal_weight"}
        shock = scenario["worst_basket_interval"]["shocks"]
        start, end, worst = map(_mark_date, (scenario["start"], scenario["end"], scenario["worst_basket_interval"]["end"]))
        if (not _count(scenario["n_intervals"], 2) or not start <= worst <= end <= mark or start == end
                or set(shock) != sub_assets
                or not np.isfinite(list(shock.values())).all() or min(shock.values()) < -1):
            raise ValueError("Invalid stress interval")
        if not np.isclose(shock["equal_weight"], np.mean([shock[a] for a in assets]), atol=1e-14, rtol=1e-10):
            raise ValueError("Inconsistent equal-weight stress shock")
        ordinary = scenario["ordinary_correlation"]
        if (not _count(ordinary["n_windows"], 1) or
                not -1.00000001 <= ordinary["p10"] <= ordinary["median"] <= ordinary["p90"] <= 1.00000001):
            raise ValueError("Invalid ordinary-window correlation profile")
        _matrix(scenario["daily_correlation"], size, "correlation")
        for field in ("compounded_change", "max_drawdown"):
            values = scenario[field]
            if set(values) != sub_assets or not np.isfinite(list(values.values())).all():
                raise ValueError("Invalid scenario axis or values")
        if any(not -1 <= value <= 0 for value in scenario["max_drawdown"].values()):
            raise ValueError("Invalid signed spot drawdown")
        if min(scenario["compounded_change"].values()) < -1:
            raise ValueError("Invalid compounded long spot return")
    liquidity = obj["liquidity"]
    description = liquidity.get("source_description")
    if (not isinstance(description, str) or not description.strip()
            or any(liquidity.get(key) != value for key, value in LIQUIDITY_SEMANTICS.items())):
        raise ValueError("Invalid liquidity source or unit convention")
    if not liquidity["profiles"] or not liquidity["sessions"]:
        raise ValueError("Empty liquidity profiles or sessions")
    keys = ["asset", "condition"]
    profiles = pd.DataFrame(liquidity["profiles"]).set_index(keys).sort_index()
    sessions = pd.DataFrame(liquidity["sessions"])
    if (not profiles.index.is_unique or sessions.duplicated([*keys, "date"]).any()
            or sessions[[*keys, "date"]].isna().any().any()):
        raise ValueError("Missing or duplicate liquidity identity")
    for day in sessions.date.unique():
        _mark_date(day)
    for column, strict in (("median_spread_bps", False), ("mean_bid_crossing_bps", False),
                           ("median_bid_size", True), ("shock_size", True)):
        values = sessions[column].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values <= 0 if strict else values < 0).any():
            raise ValueError(f"Invalid session {column}")
    if (not sessions.mean_unpriced_fraction.between(0, 1).all() or
            not all(_count(n, 1) for n in sessions.quotes)):
        raise ValueError("Invalid session capacity or count")
    all_quotes = sessions.loc[sessions.condition == "all"].set_index(["asset", "date"])
    reference_sizes = all_quotes.median_bid_size.reindex(pd.MultiIndex.from_frame(sessions[["asset", "date"]]))
    if not np.allclose(sessions.shock_size, reference_sizes, rtol=1e-12, atol=0):
        raise ValueError("Shock size differs from the session median bid quantity in native units")
    derived = sessions.groupby(keys).agg(
        dates=("date", "size"), quotes=("quotes", "sum"), mean_bid_crossing_bps=("mean_bid_crossing_bps", "mean"),
        mean_unpriced_fraction=("mean_unpriced_fraction", "mean"),
        date_mean_median_spread_bps=("median_spread_bps", "mean"), date_mean_median_bid_size=("median_bid_size", "mean"))
    if (not profiles.index.equals(derived.index) or not profiles[["dates", "quotes"]].equals(derived[["dates", "quotes"]])
            or not np.allclose(profiles[derived.columns], derived, atol=1e-14, rtol=1e-10)):
        raise ValueError("Liquidity summaries disagree with session data")
