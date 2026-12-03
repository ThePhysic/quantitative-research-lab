"""Spot return forecasts, empirical tail integration and dependent uncertainty."""
from __future__ import annotations

import numpy as np
import pandas as pd


def empirical_tail(losses: np.ndarray, confidence: float) -> tuple[np.ndarray, np.ndarray]:
    """Inverse empirical CDF and integral of the upper tail, down axis 0."""
    values = np.asarray(losses, dtype=float)
    if not 0 < confidence < 1 or values.ndim < 1 or not len(values):
        raise ValueError("Need observations and confidence strictly between zero and one")
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite loss")
    # Decimal probabilities such as .975 can differ by one ulp at an integer rank.
    mass = round(len(values) * (1 - confidence), 12)
    if not mass:
        raise ValueError("Tail probability below numeric resolution")
    whole = int(mass)
    cutoff = len(values) - whole - 1
    ranked = np.partition(values, cutoff, axis=0)
    var = ranked[cutoff]
    es = (ranked[cutoff + 1:].sum(axis=0) + (mass - whole) * var) / mass
    return var, es


def circular_interval(values, length, repetitions, seed):
    """Percentile interval for a date-level sample mean with circular blocks."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all() or not 1 <= length <= len(values):
        raise ValueError("Invalid bootstrap sample or block length")
    rng = np.random.default_rng(seed)
    n = len(values)
    blocks, residual = divmod(n, length)
    sums = np.r_[0., np.cumsum(np.tile(values, 2))]
    starts = rng.integers(0, n, size=(repetitions, blocks))
    samples = (sums[starts + length] - sums[starts]).sum(axis=1)
    if residual:
        last = rng.integers(0, n, size=repetitions)
        samples += sums[last + residual] - sums[last]
    return np.quantile(samples / n, [.025, .975]).tolist()


def build_panel(daily, assets):
    """A complete joint panel; an endpoint becomes usable when all marks are available."""
    selected = daily.loc[daily.asset.isin(assets)].copy()
    if selected.duplicated(["asset", "date"]).any():
        raise ValueError("Duplicate mark")
    prices = selected.pivot(index="date", columns="asset", values="close")[assets].dropna().sort_index()
    if prices.empty or not np.isfinite(prices).all().all() or (prices <= 0).any().any():
        raise ValueError("Expected positive finite joint prices")
    availability = selected.pivot(index="date", columns="asset", values="available_at").loc[prices.index, assets]
    if availability.isna().any().any():
        raise ValueError("Missing availability")
    dates = pd.to_datetime(prices.index, utc=True).tz_localize(None)
    times = availability.apply(lambda column: pd.to_datetime(column, utc=True).dt.tz_localize(None))
    if times.lt(pd.Series(dates, index=times.index), axis=0).any().any():
        raise ValueError("Marks reported available before observation")
    ready = pd.DatetimeIndex(times.max(axis=1).cummax())
    returns = prices.pct_change(fill_method=None).iloc[1:].copy()
    returns.index = dates[1:]
    returns["equal_weight"] = returns.mean(axis=1)
    return returns, dates[:-1], ready[1:]


def forecast(daily, cfg):
    returns, origins, ready = build_panel(daily, cfg["assets"])
    r = returns.to_numpy()
    # A row ending today starts at the previous joint mark. Use only observations
    # published strictly before the beginning of that prior date.
    known = ready.searchsorted(origins, side="left") - 1
    squared = r**2
    decay = cfg["ewma_lambda"]
    burn = cfg["burn_in"]
    if len(r) <= burn or burn < 1 or not 0 < decay < 1:
        raise ValueError("Insufficient history or invalid EWMA configuration")
    variance = np.full_like(r, np.nan)
    variance[burn - 1] = squared[:burn].mean(axis=0)
    for i in range(burn, len(r)):
        variance[i] = decay * variance[i - 1] + (1 - decay) * squared[i]
    ex_ante = np.full_like(r, np.nan)
    usable = known >= burn - 1
    ex_ante[usable] = variance[known[usable]]
    if (ex_ante[usable] <= 0).any():
        raise ValueError("Zero-variance asset cannot be volatility filtered")
    normalized = -r / np.sqrt(ex_ante)
    fit = ready <= pd.Timestamp(cfg["static_end"])
    if fit.sum() < burn:
        raise ValueError("Insufficient static calibration")
    static_var = squared[fit].mean(axis=0)
    static_q, static_es = empirical_tail(-r[fit], cfg["confidence"])
    windows = cfg["tail_windows"]
    frames = []
    start, end = map(pd.Timestamp, (cfg["validation_start"], cfg["test_end"]))
    for i in np.where((returns.index >= start) & (returns.index <= end))[0]:
        last = known[i]
        if last < np.flatnonzero(fit)[-1]:
            # The static calibration had not yet been published at this origin.
            continue
        forecasts = [("static", static_var, static_q, static_es)]
        for window in windows:
            sample = normalized[last - window + 1:last + 1]
            if len(sample) != window or not np.isfinite(sample).all():
                raise ValueError("Insufficient filtered history for the registered design")
            q, es = empirical_tail(sample, cfg["confidence"])
            sd = np.sqrt(ex_ante[i])
            forecasts.append((f"filtered_{window}", ex_ante[i], sd * q, sd * es))
        for name, var, q, es in forecasts:
            frames.append((returns.index[i], origins[i], ready[last], name, r[i], var, q, es))
    if not frames:
        raise ValueError("No evaluable forecasts")
    # Flatten once, preserving asset order in each date/model group.
    days, origin, used, model, realised, var, q, es = zip(*frames)
    nassets = len(returns.columns)
    long = pd.DataFrame({
        "date": np.repeat(days, nassets), "origin": np.repeat(origin, nassets),
        "latest_available_at": np.repeat(used, nassets), "model": np.repeat(model, nassets),
        "asset": np.tile(returns.columns, len(frames)), "return": np.concatenate(realised),
        "variance": np.concatenate(var), "var": np.concatenate(q), "es": np.concatenate(es),
    })
    long["loss"] = -long["return"]
    long["exception"] = long.loss > long["var"]
    long["qlike"] = np.log(long.variance) + long["return"]**2 / long.variance
    return returns, long


def drawdown(simple_returns):
    wealth = np.r_[1., np.cumprod(1 + np.asarray(simple_returns))]
    return float(np.min(wealth / np.maximum.accumulate(wealth) - 1))
