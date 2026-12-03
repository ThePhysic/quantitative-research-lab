import numpy as np
import pandas as pd
import pytest

from qlab.backtest import MarketOrder, replay, vectorized


def test_paths_reconcile_on_fills_that_cross_flat_and_short():
    times = pd.date_range("2023-02-01", periods=6, tz="UTC")
    prices = pd.DataFrame({"A":[10,11,12,9,8,13], "B":[8,9,7,8,6,5]},index=times)
    targets = pd.DataFrame({"A":[2,4,-1,-3,0,0], "B":[-2,-1,0,2,0,0]},index=times)
    vector = vectorized(prices, targets, initial_cash=100, fee_bps=10)
    quotes, orders = [], []
    for asset, series in prices.items():
        for t, price in series.items():
            quotes.append(dict(time=t, asset=asset, bid=price, ask=price, bid_size=99, ask_size=99))
        delta = targets[asset].diff().fillna(targets[asset])
        for index, (t, size) in enumerate(delta.items()):
            if size:
                orders.append(MarketOrder(f"{asset}-{index}", asset, size, t,t,t))
    event = replay(pd.DataFrame(quotes).sort_values("time"), orders, initial_cash=100, fee_bps=10)
    pd.testing.assert_frame_equal(vector.ledger, event.ledger, check_names=False, check_freq=False)
    pd.testing.assert_frame_equal(vector.positions, event.positions[prices.columns],check_names=False,check_freq=False)
    np.testing.assert_allclose(event.ledger.equity-100,
                               event.ledger.realized+event.ledger.unrealized-event.ledger.fees)
    assert event.ledger.unrealized.iloc[-1] == 0
    assert event.ledger.cash.iloc[-1] == pytest.approx(event.ledger.equity.iloc[-1])


def test_depth_partial_fill_arrival_priority_marking_and_cash_hand_example():
    t = pd.Timestamp("2020-01-01T12:00Z")
    tick = pd.Timedelta(seconds=1)
    q = pd.DataFrame([dict(time=t+i*tick, asset="X", bid=b, ask=a, bid_size=20, ask_size=5)
                      for i,b,a in ((0,9,11),(1,10,12),(2,12,14))])
    orders = [MarketOrder("first","X",3,t,t,t), MarketOrder("second","X",4,t,t,t),
              MarketOrder("sell","X",-7,t,t,t,latency=2*tick),
              MarketOrder("past-end","X",1,t,t+2*tick,t+2*tick)]
    result = replay(q, orders, initial_cash=100., fee_bps=100.)
    fills = result.executions.set_index("id")
    assert fills.filled.to_dict() == {"first":3, "second":2, "sell":-7, "past-end":0}
    assert fills.loc["first","execution"] == t+tick
    assert pd.isna(fills.loc["past-end","execution"])
    # Sold 7 at 12, having bought 5 at 12; gross realized is zero.
    # Short 2 remaining units marked at 13 lose 2; paid fees .60 + .84.
    last = result.ledger.iloc[-1]
    assert last.realized == 0 and last.unrealized == -2
    assert last.fees == pytest.approx(1.44)
    assert last.cash == pytest.approx(122.56)
    assert last.equity == pytest.approx(96.56)
    assert result.positions.iloc[-1]["X"] == -2


def test_vector_missing_target_holds_prior_position_and_future_quote_independence():
    t = pd.date_range("2020-01-01", periods=4,tz="UTC")
    p = pd.DataFrame({"X":[10.,12.,11.,15.]},index=t)
    targets = pd.DataFrame({"X":[2.,np.nan,0.,0.]},index=t)
    a = vectorized(p, targets, initial_cash=50)
    assert a.positions.X.tolist() == [0,2,2,0]
    p.iloc[-1,0] = 70.
    b = vectorized(p, targets, initial_cash=50)
    pd.testing.assert_frame_equal(a.ledger.iloc[:-1],b.ledger.iloc[:-1])


def test_naive_clocks_and_future_evidence_rejected():
    t = pd.Timestamp("2020-06-01T00:00Z")
    q = pd.DataFrame([dict(time=t,asset="A",bid=1.,ask=2.,bid_size=1.,ask_size=1.)])
    invalid = [MarketOrder("a","A",1,t+pd.Timedelta(hours=1),t,t),
               MarketOrder("b","A",1,t,t,t.tz_localize(None))]
    for order in invalid:
        with pytest.raises(ValueError):
            replay(q,[order])
    with pytest.raises(ValueError):
        replay(pd.concat([q,q]),[])

def test_fifo_cost_basis_after_scaling_in_then_partially_exiting():
    times = pd.date_range("2024-01-01", periods=4, tz="UTC")
    prices = pd.DataFrame({"X":[9.,10.,14.,12.]}, index=times)
    target = pd.DataFrame({"X":[2.,3.,.5,0.]}, index=times)
    result = vectorized(prices, target, initial_cash=100.)
    # Close two earliest units at +2 each, then half a unit at -2/unit.
    assert result.ledger.realized.iloc[-1] == pytest.approx(3.)
    assert result.ledger.unrealized.iloc[-1] == pytest.approx(-1.)
    assert result.ledger.equity.iloc[-1] == pytest.approx(102.)

