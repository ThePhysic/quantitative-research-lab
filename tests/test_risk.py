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
    assert empirical_tail([1., 2., 3.], 1e-16) == pytest.approx((1., 2.))
    assert empirical_tail([1., 2., 3.], np.nextafter(1., 0.)) == pytest.approx((3., 3.))
    assert empirical_tail([1., 2., 3., 4.], np.nextafter(.5, 1.))[0] == 3.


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
    static = output[output.model == "static"]
    last_fitted = data.loc[data.available_at <= config["static_end"], "available_at"].max()
    assert static.latest_available_at.eq(last_fitted).all()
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
    from qlab.risk import summarize_liquidity
    quotes = pd.DataFrame({"asset": ["X"] * 3, "date": "2010-07-02", "bid": 99., "ask": 101., "bid_size": 2.})
    liquidity = summarize_liquidity(summarize_quotes(quotes), "test quotes")
    bundle = make_export(data, output, scores, liquidity, config,
        dict.fromkeys(["daily_panel_sha256", "liquidity_session_profiles_sha256", "config_sha256"], "a" * 64))
    stress = bundle["stress_scenarios"][0]
    assert stress["compounded_change"]["equal_weight"] == pytest.approx(
        np.prod(1 + returns.loc["2010-03", "equal_weight"].to_numpy()) - 1)
    bad = deepcopy(bundle)
    bad["dependence"]["correlation"][0][1] += 2
    with pytest.raises(ValueError):
        validate_export(bad)
    # Later marks outside the configured evaluation cannot change published background stress comparisons.
    bounded = {**config, "test_end": "2010-08-31"}
    _, scored = forecast(data, bounded)
    summaries = summarize_forecasts(scored, bounded)
    bundle_args = (scored, summaries, liquidity, bounded, bundle["provenance"])
    altered = data.copy()
    altered.loc[(altered.date > bounded["test_end"]) & (altered.asset == "first"), "close"] *= .7
    assert make_export(data, *bundle_args)["stress_scenarios"] == make_export(altered, *bundle_args)["stress_scenarios"]


def test_p6_rejects_impossible_dates_counts_correlations_and_inconsistent_sessions():
    from copy import deepcopy
    import json
    from qlab.daily import ROOT
    from qlab.risk_exports import validate_export

    original = json.loads((ROOT / "reports/risk/p6-v1.json").read_text(encoding="utf-8"))
    validate_export(original)
    paths = [
        (("last_publication_used_utc",), "NaT"),
        (("forecast_mark_date",), "1900-01-01"),
        (("dependence", "first"), original["forecast_mark_date"]),
        (("provenance", "daily_panel_sha256"), "test"),
        (("profiles", "equal_weight", "calibration", "exceptions"), -1),
        (("stress_scenarios", 0, "worst_basket_interval", "end"), "2099-01-01"),
        (("stress_scenarios", 0, "worst_basket_interval", "shocks", "equal_weight"), .99),
        (("liquidity", "sessions", 0, "shock_size"), -1),
        (("liquidity", "profiles", 0, "mean_unpriced_fraction"), .99),
    ]
    for path, replacement in paths:
        bad = deepcopy(original)
        target = bad
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = replacement
        with pytest.raises(ValueError):
            validate_export(bad)
    for area in ["dependence", "stress"]:
        bad = deepcopy(original)
        if area == "dependence":
            # A positive-definite correlation that contradicts the exported covariance.
            bad["dependence"]["correlation"] = np.eye(len(bad["asset_order"])).tolist()
        else:
            corr = bad["stress_scenarios"][0]["daily_correlation"]
            corr[0][1] = corr[1][0] = 1.5
        with pytest.raises(ValueError):
            validate_export(bad)


def test_quote_cache_rejects_same_size_corruption(tmp_path):
    from hashlib import sha256
    from qlab.risk_data import verify
    source = tmp_path / "test.gz"
    source.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="SHA-256"):
        verify(source, {"bytes": 5, "sha256": sha256(b"right").hexdigest()})


def test_p6_requires_identified_spot_and_liquidity_measurement_conventions():
    from copy import deepcopy
    import json
    from qlab.daily import ROOT
    from qlab.risk_exports import validate_export

    original = json.loads((ROOT / "reports/risk/p6-v1.json").read_text(encoding="utf-8"))
    for section, key, wrong in [
        (None, "study_id", "unrelated-run"),
        (None, "horizon", "one calendar year"),
        (None, "currency", "BTC"),
        (None, "loss_convention", "positive log return on short asset"),
        (None, "assumptions", ["Returns include interest, fees and funding"]),
        ("liquidity", "source_description", " "),
        ("liquidity", "size_convention", "USD notional"),
        ("liquidity", "cost_convention", "USD per contract"),
    ]:
        for omit in (True, False):
            bad = deepcopy(original)
            target = bad if section is None else bad[section]
            if omit:
                del target[key]
            else:
                target[key] = wrong
            with pytest.raises(ValueError):
                validate_export(bad)
    bad = deepcopy(original)
    bad["assumptions"].append("Short exposure")
    with pytest.raises(ValueError, match="assumptions"):
        validate_export(bad)
    bad = deepcopy(original)
    bad["liquidity"]["sessions"][0]["shock_size"] *= 10_000
    with pytest.raises(ValueError, match="native units"):
        validate_export(bad)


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


def test_daily_panel_orders_normalized_dates_and_validates_partially_observed_days():
    data = fixture()
    assets = ["first", "second"]
    expected, _, _ = build_panel(data, assets)
    mixed = data.assign(date=data.date.dt.strftime("%m/%d/%Y"))
    mixed.loc[mixed.index[::3], "date"] = data.date.iloc[::3].dt.strftime("%Y-%m-%d")
    actual, _, _ = build_panel(mixed.sample(frac=1, random_state=4), assets)
    pd.testing.assert_frame_equal(expected, actual)
    with pytest.raises(ValueError, match="Duplicate"):
        build_panel(pd.concat([mixed, data.iloc[:1]]), assets)
    partial = data.drop(data.index[(data.asset == "second") & (data.date == data.date.min())])
    partial.loc[partial.date == data.date.min(), "close"] = -1
    with pytest.raises(ValueError, match="positive finite"):
        build_panel(partial, assets)


def test_quote_rows_have_unambiguous_sessions_and_no_silent_missing_keys():
    quotes = pd.DataFrame({"asset": ["BTC", None], "date": "2020-01-01",
                           "bid": 100., "ask": 101., "bid_size": 1.})
    with pytest.raises(ValueError, match="asset and session"):
        summarize_quotes(quotes)
    quotes["asset"] = "BTC"
    quotes["receipt_time"] = pd.to_datetime(["2020-01-01", "2020-01-02"], utc=True)
    with pytest.raises(ValueError, match="outside"):
        summarize_quotes(quotes)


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


def test_alternate_config_renders_an_exploratory_report_for_actual_assets_and_model(tmp_path):
    import json
    from qlab.risk import panel_digest, run
    from qlab.risk_exports import REGISTERED_STUDY

    cfg = {**settings(), "tail_windows": [32], "test_start": "2010-07-01",
           "study_id": REGISTERED_STUDY, "block_length": 5, "bootstrap_repetitions": 30, "seed": 3,
           "stress_windows": {"test_window": ["2010-03-01", "2010-03-31"]}}
    quotes = pd.DataFrame({"asset": ["X"], "date": "2010-07-02", "bid": 99., "ask": 101., "bid_size": 2.})
    data = fixture()
    adjusted = data.copy()
    adjusted.loc[0, "close"] *= 1.0001
    bundle = run(data, summarize_quotes(quotes), "Test sample", cfg, tmp_path, audited_daily=adjusted)
    assert bundle["study_id"].startswith(REGISTERED_STUDY + "-exploratory-")
    assert all("H.10" not in text for text in bundle["assumptions"])
    sensitivity = json.loads((tmp_path / "scores.json").read_text())["vintage_sensitivity"]
    assert "archive_checks" not in sensitivity
    assert sensitivity["alternative_daily_panel_sha256"] == panel_digest(adjusted, cfg["assets"])
    paper = (tmp_path / "paper.md").read_text(encoding="utf-8")
    assert "exploratory comparison" in paper
    assert "first and second" in paper and "32 intervals" in paper
    assert "Alternative panel sensitivity" in paper and "original release sensitivity" not in paper.lower()
    assert "preregistered comparison" not in paper and "six currencies" not in paper
    with pytest.raises(ValueError, match="different held-out forecast intervals"):
        run(data, summarize_quotes(quotes), "Test sample", cfg, tmp_path,
            audited_daily=adjusted.loc[adjusted.date != adjusted.date.max()])
