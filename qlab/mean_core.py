"""Availability-aware construction and chronological estimation for the FX study."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from threadpoolctl import threadpool_limits

from .validation import fold_masks


DEV = ("DEXUSEU", "DEXUSUK", "DEXUSAL", "DEXCAUS", "DEXJPUS")
TRANSFER = "DEXSZUS"
ASSETS = (*DEV, TRANSFER)
FOLDS = (("validation-1", 2012, 2015), ("validation-2", 2015, 2018),
         ("validation-3", 2018, 2021), ("final", 2021, 2026))
FEATURE_GROUPS = {
    "linear20": ["z20"],
    "linear60": ["z60"],
    "median20": ["median_z"],
    "regime": ["z20", "high_vol", "z_interaction"],
    "boost": ["z20", "z60", "median_z", "vol20", "high_vol", "momentum5"],
}


def point_features(history: pd.DataFrame) -> pd.DataFrame:
    """Each row's availability covers the entire history needed by its windows."""
    h = history.sort_values("date").reset_index(drop=True).copy()
    if h.date.isna().any() or h.date.duplicated().any() or not np.isfinite(h.close).all() or (h.close <= 0).any():
        raise ValueError("need one finite positive rate per observation date")
    if h.available_at.isna().any() or (h.available_at < h.date).any():
        raise ValueError("invalid source availability")
    x = np.log(h.close)
    for n in (20, 60):
        window = x.rolling(n)
        scale = window.std().replace(0.0, np.nan)
        h[f"z{n}"] = (x - window.mean()) / scale
        if n == 20:
            h["median_z"] = (x - window.median()) / scale
    h["vol20"] = x.diff().rolling(20).std()
    threshold = h.vol20.rolling(252).median()
    h["high_vol"] = (h.vol20 > threshold).where(threshold.notna()).astype(float)
    h["z_interaction"] = h.z20 * h.high_vol
    h["momentum5"] = x.diff(5)
    # Waiting for delayed earlier inputs is conservative even after the window expires.
    h["available_at"] = h.available_at.cummax()
    return h


def prepare(daily: pd.DataFrame) -> pd.DataFrame:
    d = daily.loc[daily.asset.isin(ASSETS), ["asset", "date", "close", "available_at"]].copy()
    for col in ("date", "available_at"):
        d[col] = pd.to_datetime(d[col], utc=True).dt.tz_localize(None)
    d["date"] = d.date.dt.normalize()
    if set(d.asset) != set(ASSETS):
        raise ValueError("the registered six currencies are required")
    weekly = pd.DataFrame({"decision": pd.date_range(d.date.min(), d.date.max(), freq="W-FRI")
                                        + pd.Timedelta(hours=23, minutes=59)})
    # Shared fixing dates ensure all comparison portfolios use identical valuation times.
    dev_rows = d[d.asset.isin(DEV)]
    common = dev_rows.pivot(index="date", columns="asset", values="close").dropna()
    entries = pd.merge_asof(weekly, common.reset_index()[["date"]],
                            left_on="decision", right_on="date", direction="forward",
                            tolerance=pd.Timedelta(days=7))
    frames = []
    for asset in ASSETS:
        a = d[d.asset.eq(asset)]
        cur = point_features(a)
        cur = cur.rename(columns={"date": "source_date"}).sort_values(
            ["available_at", "source_date"])
        panel = pd.merge_asof(weekly, cur, left_on="decision", right_on="available_at",
                              direction="backward")
        panel["asset"] = asset
        stale = (panel.decision - panel.source_date) > pd.Timedelta(days=21)
        cols = sorted({k for vs in FEATURE_GROUPS.values() for k in vs})
        panel.loc[stale, cols] = np.nan
        if asset == TRANSFER:
            transfer_entries = pd.merge_asof(weekly, a[["date"]].sort_values("date"),
                left_on="decision", right_on="date", direction="forward", tolerance=pd.Timedelta(days=7))
            panel["entry"] = transfer_entries.date
        else:
            panel["entry"] = entries.date
        lookup = a.set_index("date")
        panel["entry_px"] = panel.entry.map(lookup.close)
        entry_avail = panel.entry.map(lookup.available_at)
        for h in (1, 4):
            panel[f"exit{h}"] = panel.entry.shift(-h)
            panel[f"ret{h}"] = panel.entry_px.shift(-h) / panel.entry_px - 1
            panel[f"known{h}"] = pd.concat(
                [entry_avail, entry_avail.shift(-h)], axis=1).max(axis=1)
        frames.append(panel)
    return pd.concat(frames, ignore_index=True).sort_values(["decision", "asset"])


def fit_forecasts(panel: pd.DataFrame, *, training_panel: pd.DataFrame | None = None) -> tuple[pd.DataFrame, list]:
    """Optionally reproduce original fits against an independently constructed evaluation vintage."""
    forecasts, fits = [], []
    cols = sorted({k for vs in FEATURE_GROUPS.values() for k in vs})
    for h in (1, 4):
        clean = panel.dropna(subset=[*cols, f"ret{h}", f"known{h}"])
        training = clean if training_panel is None else training_panel.dropna(subset=[*cols, f"ret{h}", f"known{h}"])
        for fold, start, stop in FOLDS:
            cutoff = pd.Timestamp(year=start, month=1, day=1)
            end = pd.Timestamp(year=stop, month=1, day=1)
            bounds = dict(start=cutoff, stop=end, decision="decision",
                          label_end=f"exit{h}", label_available=f"known{h}")
            train_mask, eval_mask = fold_masks(clean, **bounds)
            if training_panel is not None:
                train_mask, _ = fold_masks(training, **bounds)
            train = training[training.asset.isin(DEV) & train_mask]
            test = clean[eval_mask]
            if fold != "final":
                test = test[test.asset.isin(DEV)]
            if train.empty or test.empty:
                raise ValueError(f"missing training or evaluation data for {fold}")
            out = test[["decision", "asset", "entry", "entry_px", "z20", "high_vol"]].copy()
            out["actual"] = test[f"ret{h}"]
            out["horizon"] = h
            out["fold"] = fold
            out["zero"] = 0.0
            out["mean"] = train[f"ret{h}"].mean()
            y = train[f"ret{h}"]
            for name, features in FEATURE_GROUPS.items():
                if name == "boost":
                    model = HistGradientBoostingRegressor(max_iter=60, learning_rate=.06,
                        max_leaf_nodes=7, min_samples_leaf=60, l2_regularization=1.,
                        early_stopping=False, random_state=541)
                else:
                    model = LinearRegression()
                with threadpool_limits(limits=1):
                    model.fit(train[features], y)
                    out[name] = model.predict(test[features])
                fits.append({"horizon": h, "fold": fold, "model": name,
                    "rows": len(train), "latest_label_available": str(train[f"known{h}"].max()),
                    "coefficients": {} if name == "boost" else dict(zip(features, model.coef_)),
                    "evaluated_rows": len(test)})
            forecasts.append(out)
    return pd.concat(forecasts, ignore_index=True), fits
