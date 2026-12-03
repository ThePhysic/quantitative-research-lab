"""Historical simulation in units of one cash currency, with FIFO gain attribution."""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    """Ledger P&L is gross of the separately reported cumulative fees."""
    ledger: pd.DataFrame
    positions: pd.DataFrame
    executions: pd.DataFrame


def _terms(initial_cash, fee_bps):
    if not np.isfinite(initial_cash) or initial_cash <= 0 or not np.isfinite(fee_bps) or fee_bps < 0:
        raise ValueError("initial cash must be positive and fees nonnegative")
    return fee_bps / 10_000


def _utc(value):
    ts = pd.Timestamp(value)
    if pd.isna(ts) or ts.tzinfo is None:
        raise ValueError("a timezone-aware timestamp is required")
    return ts.tz_convert("UTC")


def _fifo_value(quantity, price, closed):
    """Cumulative notional of the first 'closed' units on one side."""
    mask = quantity > 0
    units = np.r_[0., np.cumsum(quantity[mask])]
    notional = np.r_[0., np.cumsum(quantity[mask] * price[mask])]
    return np.interp(closed, units, notional)


def vectorized(prices: pd.DataFrame, targets: pd.DataFrame, *, initial_cash=1_000_000., fee_bps=0.) -> BacktestResult:
    """A target chosen at one observation executes at the next price (full fill).

    Each column is one asset. Specify desired units on the decision grid. Missing
    targets maintain the prior target; the initial position is zero. Prices are
    both executable and marks under this particular friction assumption.
    """
    rate = _terms(initial_cash, fee_bps)
    if (not isinstance(prices.index, pd.DatetimeIndex) or prices.index.tz is None
        or prices.empty or prices.index.hasnans or not prices.index.is_monotonic_increasing
        or not prices.index.is_unique or not prices.columns.is_unique
        or not prices.index.equals(targets.index) or not prices.columns.equals(targets.columns)):
        raise ValueError("price and target grids must be identical and chronological with timezone-aware timestamps")
    p = prices.to_numpy(dtype=float)
    t = targets.to_numpy(dtype=float)
    if not np.isfinite(p).all() or (p <= 0).any() or np.isinf(t).any():
        raise ValueError("prices must be positive and finite; targets must be finite or missing")
    position = targets.ffill().shift(1).fillna(0.).astype(float)
    delta = np.diff(position.to_numpy(), axis=0, prepend=np.zeros((1,p.shape[1])))
    cashflow = p * delta
    fees = np.cumsum(np.abs(cashflow).sum(axis=1) * rate)
    cash = initial_cash - cashflow.sum(axis=1).cumsum() - fees
    value = (position.to_numpy()*p).sum(axis=1)
    realized = np.zeros(len(p))
    unrealized = np.zeros(len(p))
    for i in range(p.shape[1]):
        buys = np.maximum(delta[:,i], 0.)
        sales = np.maximum(-delta[:,i], 0.)
        closed = np.minimum(buys.cumsum(), sales.cumsum())
        cost = _fifo_value(buys, p[:,i], closed)
        proceeds = _fifo_value(sales, p[:,i], closed)
        realized += proceeds - cost
        unrealized += (position.iloc[:,i].to_numpy()*p[:,i] - (buys*p[:,i]).cumsum() + cost
                       + (sales*p[:,i]).cumsum() - proceeds)
    ledger = pd.DataFrame({"cash":cash, "market_value":value, "equity":cash+value, "fees":fees,
                           "realized":realized, "unrealized":unrealized}, index=prices.index)
    times, assets = np.nonzero(delta)
    executions = pd.DataFrame({"decision": prices.index[times-1], "execution": prices.index[times],
                               "asset":prices.columns[assets], "filled":delta[times,assets],
                               "price":p[times,assets], "fee":np.abs(cashflow[times,assets])*rate})
    return BacktestResult(ledger, position, executions)


@dataclass(frozen=True)
class MarketOrder:
    """A signed marketable IOC size, available information and decision clocks."""
    order_id: str
    asset: str
    quantity: float
    available_at: pd.Timestamp
    decision: pd.Timestamp
    submission: pd.Timestamp
    latency: pd.Timedelta = pd.Timedelta(0)


def _orders_by_asset(orders):
    queues = defaultdict(list)
    seen = set()
    for index, order in enumerate(orders):
        available, decision, submit = map(_utc, (order.available_at, order.decision, order.submission))
        delay = pd.Timedelta(order.latency)
        if (not order.order_id or not order.asset or order.order_id in seen
            or not np.isfinite(order.quantity) or order.quantity == 0
            or not available <= decision <= submit or pd.isna(delay) or delay < pd.Timedelta(0)):
            raise ValueError("invalid or duplicate order, clock ordering, latency or quantity")
        seen.add(order.order_id)
        queues[order.asset].append((submit+delay, submit, index, order))
    return {k:deque(sorted(v, key=lambda x: x[:3])) for k,v in queues.items()}


def _match_fifo(lots, quantity, price):
    realized = 0.
    while quantity and lots and np.sign(lots[0][0]) != np.sign(quantity):
        old_quantity, old_price = lots[0]
        matched = min(abs(old_quantity), abs(quantity)) * np.sign(old_quantity)
        realized += matched * (price-old_price)
        quantity += matched
        if matched == old_quantity:
            lots.popleft()
        else:
            lots[0] = (old_quantity-matched, old_price)
    if quantity:
        lots.append((quantity, price))
    return realized


def replay(quotes: pd.DataFrame, orders, *, initial_cash=1_000_000., fee_bps=0.) -> BacktestResult:
    """Consume timestamped complete BBO snapshots in supplied chronological order.

    Each IOC receives at most the remaining displayed depth on its side at the
    first eligible snapshot strictly after submission. Ties use arrival time,
    submission time, then input order. Unfilled remainders expire at that snapshot.
    Midpoint marks carry between observations. No quote persists as a new fill event.
    Order borrowing and funding are outside this unit-based accounting experiment.
    """
    rate = _terms(initial_cash, fee_bps)
    q = quotes.copy()
    if q.empty:
        raise ValueError("at least one quote is required")
    q["time"] = q.time.map(_utc)
    if not q.time.is_monotonic_increasing or q.duplicated(["asset","time"]).any():
        raise ValueError("quotes must be chronological with unique asset/time snapshots")
    if q.asset.isna().any() or (q.asset == "").any():
        raise ValueError("quote requires an asset")
    nums = q[["bid","ask","bid_size","ask_size"]].to_numpy(dtype=float)
    if not np.isfinite(nums).all() or (q.bid <= 0).any() or (q.ask < q.bid).any() or (nums[:,2:] < 0).any():
        raise ValueError("invalid price or depth")
    queues = _orders_by_asset(orders)
    lots = defaultdict(deque)
    marks, position = {}, defaultdict(float)
    executions, rows, holding = [], [], []
    cash, fees, realized = float(initial_cash), 0., 0.
    def record(order, time, filled, price, fee):
        return {"id":order.order_id, "asset":order.asset, "decision":_utc(order.decision),
                "submission":_utc(order.submission), "execution":time, "requested":order.quantity,
                "filled":filled, "price":price, "fee":fee}
    for ts, frame in q.groupby("time", sort=False):
        for quote in frame.itertuples(index=False):
            asset = quote.asset
            marks[asset] = (quote.bid+quote.ask)/2
            queue = queues.get(asset)
            ask_left, bid_left = quote.ask_size, quote.bid_size
            while queue and queue[0][0] <= ts and queue[0][1] < ts:
                _, _, _, order = queue.popleft()
                if order.quantity > 0:
                    amount, price = min(order.quantity, ask_left), quote.ask
                    ask_left -= amount
                else:
                    amount, price = -min(-order.quantity, bid_left), quote.bid
                    bid_left += amount
                fee = abs(amount*price)*rate
                fees += fee
                cash -= amount*price + fee
                position[asset] += amount
                realized += _match_fifo(lots[asset], amount, price)
                executions.append(record(order, ts, amount, price if amount else np.nan, fee))
        value = sum(position[a]*marks[a] for a in marks)
        unrealized = sum(size*(marks[a]-cost) for a, market_lots in lots.items() for size,cost in market_lots)
        rows.append({"time":ts, "cash":cash, "market_value":value, "equity":cash+value, "fees":fees,
                     "realized":realized, "unrealized":unrealized})
        holding.append(dict(position))
    for queue in queues.values():
        for _, _, _, order in queue:
            executions.append(record(order, pd.NaT, 0., np.nan, 0.))
    ledger = pd.DataFrame(rows).set_index("time")
    positions = pd.DataFrame(holding,index=ledger.index).reindex(columns=pd.unique(q.asset)).fillna(0.)
    columns = ["id", "asset", "decision", "submission", "execution", "requested", "filled", "price", "fee"]
    return BacktestResult(ledger, positions, pd.DataFrame(executions, columns=columns))
