from datetime import date
import gzip

import pandas as pd
import pytest

from qlab.daily import SNAPSHOT, as_of, load_daily, publication_day


def test_pinned_panel_and_currency_direction():
    panel = load_daily()
    assert len(panel) == 37_596
    assert set(panel.groupby("asset").size()) == {6266}
    assert not panel.duplicated(["date", "asset"]).any()
    start = panel.loc[panel.date == pd.Timestamp("2001-01-02")].set_index("asset")
    assert start.loc["DEXJPUS", "close"] == pytest.approx(1 / 114.73)
    assert start.loc["DEXUSEU", "close"] == pytest.approx(.9465)
    assert start.available_at.unique().tolist() == [pd.Timestamp("2001-01-09T12:00:00Z")]
    assert not (panel.date == pd.Timestamp("2001-01-01")).any()


def test_frozen_snapshot_mutation_is_rejected(tmp_path):
    with gzip.open(SNAPSHOT, "rb") as stream:
        payload = stream.read()
    changed = tmp_path / "changed.csv.gz"
    changed.write_bytes(gzip.compress(payload.replace(b"0.9465", b"0.0001", 1)))
    with pytest.raises(ValueError, match="SHA-256"):
        load_daily(changed)


def test_observation_is_released_only_at_eligible_batch_time():
    panel = load_daily()
    deadline = pd.Timestamp("2025-01-08T12:00:00Z")
    past = as_of(panel, deadline - pd.Timedelta(nanoseconds=1))
    eligible = as_of(panel, deadline)
    assert (past.date < pd.Timestamp("2024-12-30")).all()
    assert (eligible.date == pd.Timestamp("2025-01-03")).all()
    revised = panel.copy()
    revised.loc[revised.available_at > deadline, "close"] *= 10
    pd.testing.assert_frame_equal(eligible, as_of(revised, deadline))
    with pytest.raises(ValueError, match="timezone"):
        as_of(panel, "2025-01-08")


def test_daily_and_weekly_publication_transitions():
    assert publication_day(date(2007, 5, 9), []) == date(2007, 5, 18)
    assert publication_day(date(2008, 12, 30), [date(2009, 1, 5)]) == date(2009, 1, 6)
    with pytest.raises(ValueError, match="No subsequent"):
        publication_day(date(2015, 1, 2), [])


def test_revisions_selected_by_availability_within_latest_mark():
    panel = pd.DataFrame({"asset": ["X"] * 3, "date": pd.to_datetime(["2020-02-03"] * 2 + ["2020-01-31"]),
                          "available_at": pd.to_datetime(["2020-02-06", "2020-02-05", "2020-02-07"], utc=True),
                          "close": [5., 4., 8.]})
    assert as_of(panel, "2020-02-05T00:00Z").close.item() == 4.
    assert as_of(panel, "2020-02-08T00:00Z").close.item() == 5.
    with pytest.raises(ValueError, match="Ambiguous"):
        as_of(pd.concat([panel, panel.iloc[:1]]), "2020-02-08T00:00Z")
