import numpy as np
import pandas as pd
import pytest

from qlab.risk_liquidity import summarize_quotes
from qlab.risk_models import build_panel, circular_interval, drawdown, empirical_tail, forecast


def test_fractional_tail_and_equal_boundary_mass():
    q, es = empirical_tail([1, 2, 3, 4, 5], .75)
    assert q == 4 and es == pytest.approx(4.8)
    q, es = empirical_tail([1, 2, 2, 4], .5)
    assert q == 2 and es == pytest.approx(3)
    assert empirical_tail([2, 2, 2], .975) == pytest.approx((2, 2))
    with pytest.raises(ValueError):
        empirical_tail([1, np.nan], .9)


def fixture():
    dates = pd.bdate_range("2010-01-01", periods=210)
    rng = np.random.default_rng(102)
    return pd.concat([pd.DataFrame({"asset": asset, "date": dates,
                         "available_at": dates + pd.Timedelta(days=7),
                         "close": 1.3 * np.exp(np.cumsum(rng.normal(0, .01, len(dates))))})
                      for asset in ["first", "second"]], ignore_index=True)


def settings():
    return dict(assets=["first", "second"], ewma_lambda=.94, burn_in=10,
                static_end="2010-05-01", validation_start="2010-05-02",
                test_end="2010-12-01", tail_windows=[32, 19], confidence=.9)


def test_forecast_matches_independent_reference_and_future_mutation():
    data = fixture()
    config = settings()
    returns, output = forecast(data, config)
    assert (output.latest_available_at < output.origin).all()
    row = output[(output.asset == "first") & (output.model == "filtered_32")].iloc[-1]
    known = returns.loc[returns.index + pd.Timedelta(days=7) < row.origin, "first"]
    moment = known.iloc[:10].pow(2).mean()
    for ret in known.iloc[10:]:
        moment = .94 * moment + .06 * ret**2
    assert row.variance == pytest.approx(moment)
    assert returns.iloc[-1].equal_weight == pytest.approx(returns.iloc[-1, :2].mean())
    data.loc[data.date >= row.origin, "close"] *= .72
    _, altered = forecast(data, config)
    cols = ["variance", "var", "es"]
    pd.testing.assert_frame_equal(output.loc[output.origin <= row.origin, cols],
                                  altered.loc[altered.origin <= row.origin, cols])


def test_correlation_and_joint_observation_availability():
    data = fixture()
    second = data.asset.eq("second")
    data.loc[second, "close"] = 2 * data.loc[~second, "close"].to_numpy()
    data.loc[second, "available_at"] += pd.Timedelta(days=2)
    r, _, ready = build_panel(data, ["first", "second"])
    assert r.corr().loc["first", "second"] == pytest.approx(1)
    assert ready[0] == r.index[0] + pd.Timedelta(days=9)
    with pytest.raises(ValueError):
        build_panel(pd.concat([data, data.iloc[:1]]), ["first", "second"])


def test_dependent_uncertainty_and_drawdown_reference():
    assert circular_interval(np.ones(51), 7, 200, 42) == [1, 1]
    assert drawdown([-.1, .5, -.2]) == pytest.approx(-.2)


def test_liquidity_costs_partial_capacity_and_invalid_book():
    quotes = pd.DataFrame({"asset": "X", "date": "2001-01-01", "bid": [99., 99., 99.],
                           "ask": 101., "bid_size": [1., 2., 3.]})
    rows = summarize_quotes(quotes).set_index("condition")
    assert rows.loc["all", "mean_bid_crossing_bps"] == pytest.approx(100)
    assert rows.loc["shallow", "mean_unpriced_fraction"] == pytest.approx(.5)
    quotes.loc[0, "ask"] = 98
    with pytest.raises(ValueError):
        summarize_quotes(quotes)

def test_independent_scenario_and_export_rejection():
    from copy import deepcopy
    from qlab.risk_exports import make_export, primary_comparison, summarize_forecasts, validate_export

    config = {**settings(), "test_start": "2010-07-01", "study_id": "risk-test",
              "block_length": 5, "bootstrap_repetitions": 30, "seed": 3,
              "stress_windows": {"test_window": ["2010-03-01", "2010-03-31"]}}
    data = fixture()
    returns, output = forecast(data, config)
    scores = summarize_forecasts(output, config)
    primary = primary_comparison(output, config)
    assert primary["test"]["n_dates"] == sum(returns.index >= config["test_start"])
    bundle = make_export(data, output, scores, {"profiles": [{"dates": 1, "quotes": 3,
        "mean_bid_crossing_bps": 1., "mean_unpriced_fraction": .2}]}, config, {"fixture": "controls"})
    stress = bundle["stress_scenarios"][0]
    assert stress["compounded_change"]["equal_weight"] == pytest.approx(
        np.prod(1 + returns.loc["2010-03", "equal_weight"].to_numpy()) - 1)
    bad = deepcopy(bundle)
    bad["dependence"]["correlation"][0][1] += 2
    with pytest.raises(ValueError):
        validate_export(bad)


def test_quote_cache_rejects_same_size_corruption(tmp_path):
    from hashlib import sha256
    from qlab.risk_data import verify
    source = tmp_path / "test.gz"
    source.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="SHA-256"):
        verify(source, {"bytes": 5, "sha256": sha256(b"right").hexdigest()})


def test_quote_volatility_strata_use_preceding_complete_minutes():
    prices = 100.0 + np.cumsum([.1] * 12 + [3., -2.] * 8)
    dates = pd.date_range("2021-01-01", periods=len(prices), freq="min", tz="UTC")
    quotes = pd.DataFrame({"asset": "X", "date": "2021-01-01", "bid": prices - .01,
                           "ask": prices + .01, "bid_size": 2, "receipt_time": dates})
    rows = summarize_quotes(quotes).set_index("condition")
    assert rows.loc["active","quotes"] + rows.loc["quiet","quotes"] == len(prices) - 6

def test_individual_impossible_release_is_rejected_even_with_later_joint_publication():
    data = fixture()
    first = data.index[0]
    data.loc[first, "available_at"] = data.loc[first, "date"] - pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="before observation"):
        build_panel(data, ["first", "second"])


def test_comparable_rolling_correlation_excludes_stress():
    from qlab.risk_exports import stress_scenarios

    ret, _, _ = build_panel(fixture(), ["first", "second"])
    span = ret.index[70:80]
    cfg = {"assets": ["first", "second"],
           "stress_windows": {"episode": [str(span[0].date()), str(span[-1].date())]}}
    entry = stress_scenarios(ret, cfg)[0]["ordinary_correlation"]
    correlations = []
    for stop in range(10, len(ret) + 1):
        window = ret.iloc[stop - 10:stop]
        if window.index.intersection(span).empty:
            correlations.append(np.corrcoef(window["first"], window["second"])[0, 1])
    assert entry["n_windows"] == len(correlations)
    assert entry["median"] == pytest.approx(np.median(correlations))

def test_offline_profile_inputs_are_pinned_and_aggregated(tmp_path):
    from qlab.risk_data import PROFILE_SNAPSHOT, load_profiles
    profiles, _ = load_profiles()
    assert (profiles.groupby("date").condition.nunique() == 4).all()
    assert len(profiles) == 8 * 4
    assert {"bid", "ask", "receipt_time"}.isdisjoint(profiles.columns)
    changed = tmp_path / "profiles.json"
    changed.write_bytes(PROFILE_SNAPSHOT.read_bytes().replace(b"bitstamp:", b"missing:"))
    with pytest.raises(ValueError, match="SHA-256"):
        load_profiles(changed)
