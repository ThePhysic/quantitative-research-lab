"""Predeclared probabilistic baselines, calibration and executable spot scenarios."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .micro_features import BASE, BOOK, FLOW, FULL, SECOND


def fitted_models(train, label, seed):
    y = train[label].to_numpy(int)
    if not np.array_equal(np.unique(y), [0, 1, 2]):
        raise ValueError("Training requires down, flat and up examples")
    priors = np.bincount(y, minlength=3) / len(y)

    def fixed(w):
        return lambda x: np.tile(w, (len(x), 1))

    def rule(x):
        # A signed microprice departure implies a larger probability on the same side.
        d = x.imbalance.to_numpy()
        rows = np.tile([0.25,0.50,0.25], (len(x),1))
        rows[d > 0.30] = [0.15,0.30,0.55]
        rows[d < -0.30] = [0.55,0.30,0.15]
        return rows

    result = {"training_class_prior":fixed(priors), "fixed_no_change":fixed([0,1,0]),
              "imbalance_microprice_rule":rule}

    def predictor(model, columns):
        model.fit(train[columns], y)
        return lambda x: model.predict_proba(x[columns])

    for name, columns in {"linear_history_spread":BASE, "linear_history_book":BASE+BOOK,
                          "linear_history_flow":BASE+FLOW, "linear_full":FULL}.items():
        result[name] = predictor(make_pipeline(StandardScaler(), LogisticRegression(C=1.0,max_iter=300)),
                                 columns)
    tree = HistGradientBoostingClassifier(max_iter=60, learning_rate=0.08, max_leaf_nodes=15,
                                          min_samples_leaf=50, early_stopping=False, random_state=seed)
    result["boost_full"] = predictor(tree, FULL)
    return result


def metrics(y, probs):
    y = np.asarray(y)
    probs = np.asarray(probs, dtype=float)
    if y.ndim != 1 or not len(y) or not np.isin(y, [0, 1, 2]).all():
        raise ValueError("Expected nonempty down, flat or up labels")
    if (probs.shape != (len(y), 3) or not np.isfinite(probs).all() or
            (probs < 0).any() or (probs > 1).any() or
            not np.allclose(probs.sum(axis=1), 1, atol=1e-12, rtol=0)):
        raise ValueError("Expected one three-class probability distribution per label")
    y = y.astype(int)
    chosen = np.argmax(probs, axis=1)
    true = np.eye(3)[y]
    recalls = [(chosen[y == k] == k).mean() for k in range(3) if (y == k).any()]
    return dict(n=len(y), brier=float(np.square(true-probs).sum(axis=1).mean()),
                log_loss=float(-np.log(np.maximum(probs[np.arange(len(y)), y], 1e-15)).mean()),
                accuracy=float(np.mean(chosen == y)), balanced_accuracy=float(np.mean(recalls)),
                up_frequency=float(np.mean(y == 2)), up_probability=float(probs[:,2].mean()),
                flat_frequency=float(np.mean(y == 1)))


SCENARIOS = (
    ("touch_zero_fee", 0, 0, 1000, 0),
    ("one_bp", 1, 0, 1000, 0),
    ("five_bp", 5, 0, 1000, 0),
    ("latency_250ms", 1, 250, 1000, 0),
    ("latency_1s", 1, 1000, 1000, 0),
    ("large_depth_limited", 1, 250, 100000, 0),
    ("extra_slippage", 1, 250, 1000, 1),
)


def replay(book, decisions, buy, fee_bp, latency_ms, budget, slippage_bp, hold_seconds=5,
           *, require_source_time=False):
    """One long intent at a time. Resting exits use fresh bids until inventory is exhausted."""
    t, bid, ask, bq, aq = book[:, :5].T
    if require_source_time and book.shape[1] != 6:
        raise ValueError("Source-clock sensitivity requires snapshot source timestamps")
    source_time = book[:, 5] if require_source_time else None

    def next_eligible(index, cutoff):
        # Source clocks can move backwards between increasing receipt timestamps.
        if source_time is not None:
            while index < len(t) and source_time[index] <= cutoff:
                index += 1
        return index
    busy_until = -np.inf
    cash = 0.0
    bought = 0.0
    sold = 0.0
    units = 0.0
    orders = fills = partial = 0
    delay = latency_ms * 1000
    fees = 0.
    for when in decisions[buy]:
        if when <= busy_until:
            continue
        orders += 1
        # Strictly later observed quotes on both legs, even in zero-latency control.
        entry_cutoff = when + delay
        i = next_eligible(t.searchsorted(entry_cutoff, side="right"), entry_cutoff)
        if i == len(t):
            break
        fill_px = ask[i] * (1 + slippage_bp / 10000)
        desired = budget / (fill_px * (1 + fee_bp / 10000))
        units = min(desired, aq[i])
        partial += int(units < desired)
        spent = units * fill_px
        bought += spent
        fees += spent * fee_bp / 10000
        cash -= spent
        fills += 1
        exit_cutoff = t[i] + hold_seconds * SECOND + delay
        j = next_eligible(t.searchsorted(exit_cutoff, side="right"), exit_cutoff)
        while units > 0 and j < len(t):
            quantity = min(units, bq[j])
            proceeds = quantity * bid[j] * (1 - slippage_bp/10000)
            fees += proceeds * fee_bp / 10000
            cash += proceeds
            sold += proceeds
            units -= quantity
            busy_until = t[j]
            j = next_eligible(j + 1, exit_cutoff)
        if units > 0:
            break
    mark = units * bid[-1]
    return dict(orders=orders, entries=fills, depth_limited_entries=partial,
                terminal_positions=int(units > 0), bought_usd=bought, sold_usd=sold,
                terminal_mark_usd=mark, fees_usd=fees, pnl_usd=cash+mark-fees)
