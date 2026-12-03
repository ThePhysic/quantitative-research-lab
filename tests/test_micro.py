import numpy as np
import pandas as pd
import pytest

from qlab.micro import comparison, sign_flip, splits
from qlab.micro_data import protocol, specifications
from qlab.micro_features import features, FULL, SECOND
from qlab.micro_models import metrics, replay


def fixture():
    t = np.arange(65) * SECOND
    m = np.array([100,100.1,100.2,100,100,99.8,99.7]*10)[:len(t)]
    book = pd.DataFrame(dict(t=t,bid=m-.05,ask=m+.05,bq=2.,aq=1.,b5=10.,a5=5.))
    trades = pd.DataFrame(dict(local_timestamp=[10*SECOND,18*SECOND],price=[10,20],
                               amount=[3,1],side=["buy","sell"]))
    return book,trades


@pytest.mark.parametrize("mode",["clock","event"])
def test_features_respect_future_edits_and_segment_boundaries(mode):
    book,tr = fixture()
    before = features(book,tr,mode,protocol())
    book.loc[book.t > 30*SECOND,["bid","ask","bq","b5"]] *= 2
    tr.loc[len(tr)] = [31*SECOND,100,1,"buy"]
    after = features(book,tr,mode,protocol())
    known = before.t <= 30 * SECOND
    pd.testing.assert_frame_equal(before.loc[known,FULL],after.loc[known,FULL])
    assert before.t.min() >= 10*SECOND
    assert before.iloc[-1].isna()[["y5","y20"]].all()


def test_flow_excludes_concurrent_trade_and_has_oriented_imbalance():
    book,tr = fixture()
    out = features(book,tr,"clock",protocol()).set_index("t")
    assert out.at[10*SECOND,"flow"] == 0
    assert out.at[15*SECOND,"flow"] == 1
    assert out.at[20*SECOND,"flow"] == pytest.approx((30-20)/50)
    assert out.at[20*SECOND,"imbalance"] == pytest.approx(1/3)
    assert out.at[20*SECOND,"micro_deviation"] == pytest.approx(out.at[20*SECOND,"spread"]/6)


def test_clock_and_event_labels_follow_irregular_observation_times():
    book, _ = fixture()
    book = book.iloc[[0, 7, 10, 11, 15, 16, 19, 27, 30]].copy()
    mid = np.array([100, 101, 103, 105, 102, 106, 107, 101, 108])
    book["bid"], book["ask"] = mid - .05, mid + .05
    trades = pd.DataFrame(dict(local_timestamp=np.array([0, 5, 9, 10]) * SECOND,
                               price=1., amount=[2, 3, 5, 100], side=["buy","unknown","sell","buy"]))
    cfg = dict(protocol(), event_step=1, horizons=[5])
    clock = features(book, trades, "clock", cfg).set_index("t")
    event = features(book, trades, "event", cfg).set_index("t")
    # At 10s: clock target is the 15s state, event target is the 27s state.
    assert clock.at[10*SECOND, "y5"] == event.at[10*SECOND, "y5"] == 0
    # At 15s: clock uses the last update at or before 20s, event runs past the segment.
    assert clock.at[15*SECOND, "y5"] == 2 and np.isnan(event.at[15*SECOND, "y5"])
    # A clock decision between receipts can remain flat when no new book arrives by its horizon.
    assert clock.at[20*SECOND, "y5"] == 1
    assert clock.at[10*SECOND, "flow"] == pytest.approx((2 - 5) / 10)


def test_execution_uses_later_quotes_and_partial_depth_and_reconciles_cash():
    t = np.arange(10) * SECOND
    book = np.column_stack([t,[98,99,100,102,102,102,103,104,106,108],
                            [99,100,101,103,103,103,104,105,107,109],
                            np.full(10,1.),np.full(10,2.)])
    result = replay(book,np.array([0,2*SECOND]),np.array([True,True]),1,0,1000,0)
    assert result["entries"] == 1 and result["depth_limited_entries"] == 1
    assert result["bought_usd"] == 200
    assert result["sold_usd"] == 104+106
    assert result["pnl_usd"] == pytest.approx(10 - 410/10000)
    assert result["terminal_positions"] == 0


def test_unfilled_exit_retains_mark_without_invented_fill():
    book = np.array([[0,90.,101.,5.,5.],[SECOND,99.,102.,2.,1.]])
    result = replay(book,np.array([0]),np.array([True]),0,0,1000,0)
    assert result["sold_usd"] == 0 and result["terminal_mark_usd"] == 99
    assert result["pnl_usd"] == -3


def test_frozen_temporal_splits_and_asset_holdout():
    cfg = protocol()
    for _,train,eval_dates in splits(cfg):
        assert max(train) < min(eval_dates)
    objects = specifications(cfg)
    assert len(objects) == 68
    assert all(f["date"] in cfg["test"] for f in objects.values() if f["asset"] == "ETHUSD")


def test_multiclass_brier_includes_flat_examples():
    out = metrics([1,2], np.array([[0,1,0],[.2,.3,.5]]))
    assert out["brier"] == pytest.approx((.04+.09+.25)/2)
    assert out["up_probability"] == .25


@pytest.mark.parametrize(("y", "probs"), [
    ([-1], [[0, 0, 1]]), ([1.5], [[0, 1, 0]]), ([0, 2], [[0, 0, 1]]),
    ([1], [[.2, .2, .2]]), ([1], [[-.1, 1, .1]]), ([1], [[np.nan, 1, 0]]),
])
def test_invalid_labels_and_probabilities_cannot_produce_research_scores(y, probs):
    with pytest.raises(ValueError):
        metrics(y, probs)


def test_partial_model_pair_cannot_produce_an_exact_p_value():
    cfg = protocol()
    rows = pd.DataFrame([dict(date=date, model=model, asset="BTCUSD", phase="test",
                              mode="clock", horizon=5, brier=0.5, n=10)
                         for date in cfg["test"] for model in ("linear_full", "linear_history_spread")])
    assert comparison(rows, "BTCUSD", cfg)["sign_flip_p"] == 1
    for field, invalid in (("brier", np.nan), ("brier", np.inf), ("brier", 2.1), ("n", 9)):
        edited = rows.copy()
        edited.loc[0, field] = invalid
        with pytest.raises(ValueError):
            comparison(edited, "BTCUSD", cfg)
    with pytest.raises(ValueError):
        comparison(rows.iloc[1:], "BTCUSD", cfg)
    with pytest.raises(ValueError):
        comparison(rows.loc[rows.model == "linear_full"], "BTCUSD", cfg)
    assert sign_flip(np.full(12, 1e-17)) == 2 / 4096


def test_execution_checks_both_clocks_per_fill_including_partial_exits():
    # Two received snapshots have stale source times, including an out-of-order source
    # timestamp after the first partial exit. A source time equal to cutoff is ineligible.
    t = (np.arange(8) + 1) * SECOND
    book = np.column_stack([t, [90, 91, 92, 93, 94, 95, 96, 97],
                            [101, 102, 103, 104, 105, 106, 107, 108],
                            np.ones(8), np.full(8, 2.), np.array([0, 1, 2, 2, 4, 2, 6, 7]) * SECOND])
    rcpt = replay(book, np.array([0]), np.array([True]), 0, 0, 1000, 0, hold_seconds=0)
    both = replay(book, np.array([0]), np.array([True]), 0, 0, 1000, 0, hold_seconds=0,
                  require_source_time=True)
    assert (rcpt["bought_usd"], rcpt["sold_usd"]) == (202, 91 + 92)
    assert (both["bought_usd"], both["sold_usd"]) == (204, 94 + 96)
    assert both["pnl_usd"] == 94 + 96 - 204

def test_snapshot_invariants_and_gap_segmentation(tmp_path):
    from qlab.micro_features import load_session
    start = pd.Timestamp("2024-01-01",tz="UTC").value // 1000
    seconds = list(range(35)) + list(range(70,101))
    rows = []
    for sec in seconds:
        row = dict(symbol="BTCUSD",exchange="bitstamp",local_timestamp=start+sec*SECOND,
                   timestamp=start+sec*SECOND-2000)
        for k in range(5):
            row[f"bids[{k}].price"] = 100.0-k
            row[f"asks[{k}].price"] = 101.0+k
            row[f"bids[{k}].amount"] = row[f"asks[{k}].amount"] = 1.0
        if sec == 17:
            row["asks[0].price"] = 99.0  # Crossed touch invalidates state and begins a boundary.
        rows.append(row)
    rows.insert(0, dict(rows[0], **{"asks[0].price": 99.0}))
    qfile, tfile = tmp_path/"books.csv",tmp_path/"trades.csv"
    pd.DataFrame(rows).to_csv(qfile,index=False)
    pd.DataFrame([dict(symbol="BTCUSD",exchange="bitstamp",local_timestamp=start+SECOND,
                       id=10,side="buy",price=100.5,amount=2)]*2).to_csv(tfile,index=False)
    cfg = dict(protocol(),hours=[0])
    obs, books, quality = load_session(dict(book_snapshot_5=qfile,trades=tfile),"2024-01-01","BTCUSD",cfg)
    assert quality["invalid_states"] == quality["duplicate_trades"] == quality["tied_receipts"] == 1
    assert len(books) == 3
    assert next(iter(books.values()))[0, 2] == 101.0
    for key,part in obs.groupby("segment"):
        assert (part.t >= books[key][0,0]+10*SECOND).all()
        end = books[key][-1,0]
        clock = part.loc[part["mode"]=="clock"]
        assert clock.loc[clock.t+20*SECOND>end,"y20"].isna().all()
    trades = pd.read_csv(tfile)
    trades.loc[1, "price"] += 1
    trades.to_csv(tfile, index=False)
    with pytest.raises(ValueError, match="Conflicting payloads"):
        load_session(dict(book_snapshot_5=qfile, trades=tfile), "2024-01-01", "BTCUSD", cfg)
