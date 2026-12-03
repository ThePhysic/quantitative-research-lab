from datetime import date
from decimal import Decimal

import pytest

from qlab.daily_vintages import COUNTRIES, parse_release, target_sample


def artificial_issue():
    dates = ["Dec. 30", "Dec. 31", "Jan. 1", "Jan. 2", "Jan. 3"]
    header = ["COUNTRY", "CURRENCY", *dates]
    rows = [header]
    for name, (_, unit, starred) in COUNTRIES.items():
        rows.append([("*" if starred else "") + name, unit, "2.5000", "2.4500", "ND", "2.5500", "2.6000"])
    return "Release Date: January 7, 2025<table>" + "".join(
        "<tr>" + "".join(f"<td>{value}</td>" for value in row) + "</tr>" for row in rows) + "</table>"


def test_archived_issue_verifies_posted_date_units_and_source_precision():
    page = artificial_issue()
    release = date(2025, 1, 7)
    observed = parse_release(page, release)
    assert observed["2024-12-30", "DEXSZUS"] == Decimal("2.5000")
    assert observed["2025-01-01", "DEXUSEU"] is None
    with pytest.raises(ValueError, match="masthead"):
        parse_release(page, date(2025, 1, 6))
    with pytest.raises(ValueError, match="quote units"):
        parse_release(page.replace("*AUSTRALIA", "AUSTRALIA"), release)


def test_registered_vintage_audit_sampling():
    sample = target_sample()
    assert sample.loc[sample.split == "development", "release"].nunique() == 10
    assert sample.loc[sample.split == "held_out", "release"].nunique() == 314
    assert sample.date.max() == "2025-12-31"
    assert sample.date.is_unique


def test_audited_panel_adjusts_declared_batches_and_single_revised_mark():
    import pandas as pd
    from qlab.daily import load_daily
    from qlab.daily_vintages import load_audited_daily

    baseline = load_daily().set_index(["date", "asset"])
    alternative = load_audited_daily().set_index(["date", "asset"])
    pd.testing.assert_index_equal(baseline.index, alternative.index)
    changed = alternative.loc[baseline.close != alternative.close]
    assert changed.index.tolist() == [(pd.Timestamp("2022-08-05"), "DEXJPUS")]
    assert changed.close.iloc[0] == pytest.approx(1 / 135.3200)
    assert alternative.loc[(pd.Timestamp("2020-01-17"), "DEXUSEU"), "available_at"] == pd.Timestamp(
        "2020-01-31T12:00:00Z")
    assert (alternative.available_at >= baseline.available_at).all()
