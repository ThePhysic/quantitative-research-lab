"""Independent checks for availability, financial accounting and research inference."""
import numpy as np
import pandas as pd
import pytest

from qlab.mean_core import ASSETS, prepare, point_features
from qlab.mean_portfolio import account, allocation
from qlab.mean_stats import MODELS, block_mean, holm, summarize


def observations():
    dates = pd.bdate_range("2010-01-01", periods=420)
    rng = np.random.default_rng(303)
    rows = []
    for asset in ASSETS:
        rates = np.exp(rng.normal(0, .01, len(dates)).cumsum())
        rows.append(pd.DataFrame({"asset": asset, "date": dates, "available_at": dates + pd.Timedelta(days=9),
                                  "close": rates}))
    return pd.concat(rows, ignore_index=True)


def test_future_release_cannot_change_features_or_weekly_entry_time():
    d = observations()
    before = prepare(d)
    t = before.decision.unique()[-8]
    d.loc[d.available_at > t, "close"] *= 1.618
    after = prepare(d)
    past = before.decision <= t
    cols = ["z20", "z60", "median_z", "high_vol", "vol20", "z_interaction", "source_date"]
    pd.testing.assert_frame_equal(before.loc[past, cols], after.loc[past, cols])
    valid = before.dropna(subset=["z20", "entry"])
    assert (valid.available_at <= valid.decision).all()
    assert (valid.decision < valid.entry).all()
    assert (valid.dropna(subset=["exit1"]).entry < valid.dropna(subset=["exit1"]).exit1).all()


def test_delayed_older_input_is_not_exposed_in_rolling_feature():
    d = observations()
    d = d[d.asset.eq(ASSETS[0])].reset_index(drop=True)
    late = d.loc[354, "date"] + pd.Timedelta(days=21)
    d.loc[354, "available_at"] = late
    f = point_features(d)
    assert f.loc[354:360, "available_at"].ge(late).all()


def test_account_rebalances_to_post_cost_budget_and_liquidates():
    # $1 buys at $1 with 1% fee, then liquidates at $1.1 with 1% fee.
    result = account(np.ones((1, 1)), np.array([[.1]]), 100.)
    assert result["path"][-1] == pytest.approx(1.1*.99/1.01)
    assert sum(result["contribution"]) - result["total_cost"] == pytest.approx(result["total_return"])
    cash = account(np.zeros((1, 1)), np.array([[.1]]), 100.)
    assert cash["total_return"] == 0.


def test_optimal_weights_obey_cash_and_asset_caps():
    w = allocation(np.array([.008, .008, .008, .008, -.009]), np.eye(5)*.0001)
    assert np.all(w >= 0) and w.max() <= .35 and w.sum() <= 1+1e-12
    assert w[:4] == pytest.approx([.25]*4, abs=1e-5)
    assert w[-1] < 1e-8


@pytest.mark.parametrize(("weeks", "bps"), [(150, 1000.), (14, 9000.)])
def test_cash_accounting_retains_relative_precision_as_wealth_falls(weeks, bps):
    weights = np.eye(2)[np.arange(weeks) % 2]
    result = account(weights, np.zeros_like(weights), bps)
    rate = bps / 10_000
    # Each dollar in an asset nets (1-rate) when sold; replacing it costs (1+rate).
    expected = ((1-rate) / (1+rate)) ** weeks
    assert result["path"][-1] == pytest.approx(expected, rel=1e-12, abs=0)
    assert result["turnover"] == pytest.approx((2 * weeks + rate) / (1+rate))


def test_resampling_and_multiplicity_math():
    assert holm([.04, .005, .2]) == pytest.approx([.08, .015, .2])
    x = block_mean(np.arange(40)-19.5, n_boot=299)
    assert x["mean"] == 0 and x["low"] < 0 < x["high"]
    assert x == block_mean(np.arange(40)-19.5, n_boot=299)


def test_unknown_week_and_invalid_observation_are_distinct_in_inference():
    x = np.full(25, np.nan)
    x[0] = .02
    with np.errstate(all="raise"):
        assert block_mean(x, n_boot=100)["mean"] == .02
    x[-1] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        block_mean(x)
    with pytest.raises(ValueError, match="positive integers"):
        block_mean(x, block=0)
    with pytest.raises(ValueError, match="probabilities"):
        holm([-.1, .2])


def test_bootstrap_resamples_calendar_time_across_a_gap_in_observations():
    weeks = pd.date_range("2021-01-01", periods=40, freq="W-FRI")
    outcomes = np.sin(np.arange(len(weeks)) / 8)
    outcomes[13:23] = np.nan
    frame = pd.DataFrame({"decision": weeks, "asset": ASSETS[0], "fold": "final", "horizon": 1,
                          "actual": outcomes, "z20": -2., "high_vol": 0., **dict.fromkeys(MODELS, 0.)})
    recorded = summarize(frame.dropna())["tests"]["signed_reversal"]
    expected = block_mean(outcomes)
    assert recorded["weeks"] == expected["weeks"]
    assert (recorded["low"], recorded["high"]) == pytest.approx((expected["low"], expected["high"]))


def test_feature_input_requires_dated_observations():
    series = observations()
    series = series[series.asset.eq(ASSETS[0])].copy()
    series.loc[series.index[0], "date"] = pd.NaT
    with pytest.raises(ValueError, match="date"):
        point_features(series)

def test_final_targets_and_transfer_asset_never_change_fitted_models():
    from qlab.mean_core import FEATURE_GROUPS, TRANSFER, fit_forecasts

    dates = pd.date_range("2001-01-05", "2025-12-31", freq="28D")
    rng = np.random.default_rng(109)
    frames = []
    for asset in ASSETS:
        p = pd.DataFrame({"asset": asset, "decision": dates, "entry": dates + pd.Timedelta(days=3),
                          "entry_px": 1.})
        for name in sorted({f for field in FEATURE_GROUPS.values() for f in field}):
            p[name] = rng.normal(size=len(p))
        for horizon in (1, 4):
            p[f"ret{horizon}"] = rng.normal(0, .01, len(p))
            p[f"exit{horizon}"] = p.entry + pd.Timedelta(weeks=horizon)
            p[f"known{horizon}"] = p[f"exit{horizon}"] + pd.Timedelta(days=9)
        frames.append(p)
    sample = pd.concat(frames, ignore_index=True)
    registered_training = sample.copy()
    before, fit_before = fit_forecasts(sample)
    changed = sample.asset.eq(TRANSFER) | sample.decision.ge("2021-01-01")
    sample.loc[changed, ["ret1", "ret4"]] *= -100
    after, fit_after = fit_forecasts(sample)
    assert fit_before == fit_after
    assert not before.actual.equals(after.actual)
    pd.testing.assert_frame_equal(before.drop(columns="actual"), after.drop(columns="actual"))


    # A vintage review can change formerly eligible training labels. In the
    # fixed-fit sensitivity, the original training panel still determines every coefficient.
    sample.loc[sample.decision.lt("2021"), ["ret1", "ret4"]] += 1
    frozen, fit_frozen = fit_forecasts(sample, training_panel=registered_training)
    assert fit_frozen == fit_before
    pd.testing.assert_frame_equal(before.drop(columns="actual"), frozen.drop(columns="actual"))
