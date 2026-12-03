import numpy as np
import pandas as pd
import pytest

from qlab.micro import splits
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

def test_snapshot_invariants_and_gap_segmentation(tmp_path):
    from qlab.micro_features import load_session
    start = pd.Timestamp("2024-01-01",tz="UTC").value // 1000
    seconds = list(range(35)) + list(range(70,101))
    rows = []
    for sec in seconds:
        row = dict(symbol="BTCUSD",exchange="bitstamp",local_timestamp=start+sec*SECOND)
        for k in range(5):
            row[f"bids[{k}].price"] = 100.0-k
            row[f"asks[{k}].price"] = 101.0+k
            row[f"bids[{k}].amount"] = row[f"asks[{k}].amount"] = 1.0
        if sec == 17:
            row["asks[0].price"] = 99.0  # Crossed touch invalidates state and begins a boundary.
        rows.append(row)
    rows.insert(1, rows[0].copy())
    qfile, tfile = tmp_path/"books.csv",tmp_path/"trades.csv"
    pd.DataFrame(rows).to_csv(qfile,index=False)
    pd.DataFrame([dict(symbol="BTCUSD",exchange="bitstamp",local_timestamp=start+SECOND,
                       id=10,side="buy",price=100.5,amount=2)]*2).to_csv(tfile,index=False)
    cfg = dict(protocol(),hours=[0])
    obs, books, quality = load_session(dict(book_snapshot_5=qfile,trades=tfile),"2024-01-01","BTCUSD",cfg)
    assert quality["invalid_states"] == quality["duplicate_trades"] == quality["tied_receipts"] == 1
    assert len(books) == 3
    for key,part in obs.groupby("segment"):
        assert (part.t >= books[key][0,0]+10*SECOND).all()
        end = books[key][-1,0]
        clock = part.loc[part["mode"]=="clock"]
        assert clock.loc[clock.t+20*SECOND>end,"y20"].isna().all()
