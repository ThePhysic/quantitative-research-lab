import sqlite3

import pandas as pd
import pytest

from qlab.store import history, ingest


def marks(values):
    rows = [(a, pd.Timestamp(date), pd.Timestamp(known), price) for a,date,known,price in values]
    return pd.DataFrame(rows, columns=["asset","date","available_at","close"])


def test_revisions_snapshot_replay_and_failed_batch(tmp_path):
    db = tmp_path/"rates.sqlite"
    original = marks([("A","2020-01-02","2020-01-07T12:00Z",1.0),
                      ("B","2020-01-02","2020-01-08T12:00Z",3.0)])
    assert ingest(db, original, "first", "original release") == 1
    assert ingest(db, original.iloc[::-1], "first", "original release") == 1
    correction = marks([("A","2020-01-02","2020-01-14T12:00Z",1.02)])
    assert ingest(db, correction, "revision", "correction bulletin") == 2
    def query(cut, snapshot=None):
        return history(db, "A", "2020-01-01", "2020-01-31", cut, snapshot)
    assert query("2020-01-07T11:59Z").empty
    assert query("2020-01-07T07:00-05:00").close.tolist() == [1.0]
    assert query("2020-01-14T12:00Z").close.tolist() == [1.02]
    assert query("2020-01-14T12:00Z", "first").close.tolist() == [1.0]
    with pytest.raises(ValueError, match="different content"):
        ingest(db, correction, "first", "original release")
    with pytest.raises(ValueError, match="conflicting"):
        ingest(db, pd.concat([original.assign(close=2), marks([("Z","2020-01-01","2020-01-06T00:00Z",7)])]),
               "bad", "malformed release")
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT count(*) FROM batches").fetchone()[0] == 2
        assert conn.execute("SELECT count(*) FROM marks").fetchone()[0] == 3
    with pytest.raises(ValueError, match="timezone"):
        query("2020-01-14")
    with pytest.raises(ValueError, match="duplicate"):
        ingest(db, pd.concat([original, original]), "duplicated", "bad")
