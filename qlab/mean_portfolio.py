"""Constrained, historical-information-only currency allocation and cash accounting."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize, brentq

from .mean_core import DEV


def allocation(mu: np.ndarray, cov: np.ndarray, shrinkage: float = .5) -> np.ndarray:
    mu, cov = np.asarray(mu), np.asarray(cov)
    n = len(mu)
    if cov.shape != (n, n) or not 0 <= shrinkage <= 1 or not np.isfinite(mu).all() or not np.isfinite(cov).all():
        raise ValueError("invalid covariance, expected return, or shrinkage")
    sigma = (1 - shrinkage) * cov + shrinkage * np.diag(np.diag(cov))
    if not np.allclose(sigma, sigma.T) or np.linalg.eigvalsh(sigma).min() < -1e-12:
        raise ValueError("invalid covariance matrix")
    # Uniform positive multiplier improves numerical convergence at weekly FX scales.
    result = minimize(lambda w: 1e4 * (10 * w @ sigma @ w - w @ mu),
                      np.zeros(n), jac=lambda w: 1e4 * (20 * sigma @ w - mu),
                      bounds=[(0., .35)] * n, method="SLSQP",
                      constraints=[{"type": "ineq", "fun": lambda w: 1 - np.sum(w),
                                    "jac": lambda w: -np.ones(n)}],
                      options={"ftol": 1e-10, "maxiter": 200})
    if not result.success:
        raise ValueError(f"allocation failed: {result.message}")
    w = np.clip(result.x, 0., .35)
    return w / max(w.sum(), 1.)


def account(weights: np.ndarray, returns: np.ndarray, cost_bps: float) -> dict:
    """Rebalance to *post-cost* equity weights, mark, and liquidate at final mark."""
    weights, returns = np.asarray(weights), np.asarray(returns)
    if (weights.shape != returns.shape or weights.ndim != 2 or not len(weights)
        or not np.isfinite(weights).all() or not np.isfinite(returns).all()
        or (returns <= -1).any() or (weights < 0).any() or (weights.sum(axis=1) > 1 + 1e-9).any()
        or not 0 <= cost_bps < 10_000):
        raise ValueError("invalid long-only simulation inputs")
    rate = cost_bps / 10_000
    positions = np.zeros(weights.shape[1])
    cash, costs, turnover = 1., 0., 0.
    contribution = np.zeros_like(positions)
    path = []
    for w, ret in zip(weights, returns):
        equity = cash + positions.sum()
        if not np.isfinite(equity) or equity <= 0:
            raise ArithmeticError("portfolio wealth outside the finite positive range")
        # Work in units of current equity so that solver precision is independent of wealth.
        w = w / max(1., w.sum())
        prior_weights = positions / equity
        # Selling everything leaves cash plus the net liquidation value. Holding a
        # target position avoids its sale cost; new purchases incur a fee as well.
        liquidated = cash / equity + (1. - rate) * prior_weights.sum()
        target_cash = max(0., 1. - w.sum())
        def budget(fraction):
            buys = np.maximum(fraction * w - prior_weights, 0.).sum()
            return fraction * (target_cash + (1. - rate) * w.sum()) + 2 * rate * buys - liquidated
        fraction = (1. if rate == 0 or budget(1.) <= 0 else
                    brentq(budget, 0., 1., xtol=np.nextafter(0., 1.)))
        post = fraction * equity
        value = post * w
        traded = np.abs(value - positions).sum()
        fees = rate * traded
        cash = post * target_cash
        gain = value * ret
        positions = value * (1. + ret)
        contribution += gain
        turnover += traded / equity
        costs += fees
        path.append(cash + positions.sum())
    liquidation = positions.sum() * rate
    turnover += positions.sum() / path[-1]
    path[-1] = cash + positions.sum() * (1. - rate)
    costs += liquidation
    if not np.isclose(1 + contribution.sum() - costs, path[-1], atol=2e-11, rtol=1e-11):
        raise ArithmeticError("asset and cost attribution do not reconcile")
    return {"total_return": path[-1]-1, "total_cost": costs, "turnover": turnover,
            "contribution": contribution.tolist(), "path": path}


def portfolios(panel, predictions):
    q = predictions.query("fold == 'final' and horizon == 1").loc[lambda z: z.asset.isin(DEV)]
    mu = q.pivot(index="decision", columns="asset", values="regime").reindex(columns=DEV)
    ret = q.pivot(index="decision", columns="asset", values="actual").reindex(columns=DEV)
    if mu.isna().any().any() or ret.isna().any().any() or (mu.index.to_series().diff().dropna() != pd.Timedelta(days=7)).any():
        raise ValueError("portfolio requires contiguous complete valuation weeks")
    source = panel[panel.asset.isin(DEV)]
    outcomes = source.pivot(index="decision", columns="asset", values="ret1").reindex(columns=DEV)
    known = source.groupby("decision").known1.max()
    schedules = {"equal": [], "shrink50": [], "shrink0": []}
    for date, row in mu.iterrows():
        history = outcomes.loc[known.lt(date)].dropna().tail(52)
        if len(history) < 52:
            raise ValueError("short historical covariance window")
        cov = history.cov().to_numpy()
        schedules["equal"].append(np.full(len(DEV), 1/len(DEV)))
        for name, shrink in (("shrink50", .5), ("shrink0", 0.)):
            schedules[name].append(allocation(row.to_numpy(), cov, shrink))
    results = {}
    data = ret.to_numpy()
    for name, schedule in schedules.items():
        w = np.asarray(schedule)
        scenarios = {str(b): account(w, data, b) for b in (0, 2, 10)}
        basket = data.mean(axis=1)
        gross_return = np.diff(np.log([1., *scenarios["0"]["path"]]))
        basket_log = np.log1p(basket)
        beta = np.cov(gross_return, basket_log)[0, 1] / basket_log.var(ddof=1)
        break_even = None
        if scenarios["0"]["total_return"] > 0 and account(w, data, 1000)["total_return"] <= 0:
            break_even = brentq(lambda b: account(w, data, b)["total_return"], 0., 1000.)
        results[name] = {"scenarios": scenarios, "mean_invested": w.sum(axis=1).mean(),
                         "mean_largest_weight": w.max(axis=1).mean(),
                         "beta_to_equal_fx": beta, "break_even_bps": break_even}
    return results
