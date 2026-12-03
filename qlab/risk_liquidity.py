"""Descriptive liquidity stress under a displayed top-level capacity limit."""
from __future__ import annotations

import numpy as np
import pandas as pd


def summarize_quotes(quotes):
    """Return date profiles from same-instrument quotes with natural bid units.

    The liquidation size is the session median displayed quantity. It defines a
    retrospective shock in native size units, never a predictive trading signal.
    """
    required = ["bid", "ask", "bid_size"]
    if quotes[["asset", "date"]].isna().any().any():
        raise ValueError("Quotes require an asset and session date")
    quotes = quotes.copy()
    sessions = pd.to_datetime(quotes.date, utc=True, format="mixed")
    if sessions.isna().any() or not sessions.eq(sessions.dt.normalize()).all():
        raise ValueError("Expected a UTC session date")
    quotes["date"] = sessions
    rows = []
    for (asset, session), group in quotes.groupby(["asset", "date"], sort=True):
        values = group[required].to_numpy(dtype=float)
        if not len(values) or not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError("Nonpositive or nonfinite top-of-book quote")
        bid, ask, size = values.T
        if (ask < bid).any():
            raise ValueError("Crossed quote")
        mid = (bid + ask) / 2
        spread = 1e4 * (ask - bid) / mid
        shock = float(np.median(size))
        conditions = {"all": np.ones(len(size), bool), "shallow": size <= np.quantile(size, .1)}
        if "receipt_time" in group:
            times = pd.DatetimeIndex(pd.to_datetime(group.receipt_time, utc=True))
            if times.hasnans or not times.is_monotonic_increasing:
                raise ValueError("Receipt times must be present and ordered within session")
            if not (times.normalize() == session).all():
                raise ValueError("Receipt time outside the declared UTC session")
            marks = pd.Series(np.log(mid), index=times).resample("1min").last()
            prior_vol = marks.diff().pow(2).rolling(5, min_periods=5).sum().shift(1)
            # The statistic uses only completed minutes. The session median is
            # retrospective and is used solely to group observed conditions.
            median = prior_vol.median()
            if pd.notna(median):
                quote_vol = prior_vol.reindex(times.floor("min")).to_numpy()
                conditions["quiet"] = quote_vol <= median
                conditions["active"] = quote_vol > median
        for condition, mask in conditions.items():
            if not mask.any():
                continue
            capacity = size[mask]
            shortfall = np.maximum(0, 1 - capacity / shock)
            rows.append({
                "asset": str(asset), "date": str(pd.Timestamp(session).date()),
                "condition": condition, "quotes": int(mask.sum()),
                "median_spread_bps": float(np.median(spread[mask])),
                "median_bid_size": float(np.median(capacity)), "shock_size": shock,
                "mean_bid_crossing_bps": float(np.mean(spread[mask] / 2)),
                "mean_unpriced_fraction": float(shortfall.mean()),
            })
    if not rows:
        raise ValueError("No quotes available")
    return pd.DataFrame(rows)
