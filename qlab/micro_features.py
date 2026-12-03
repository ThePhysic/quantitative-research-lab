"""Receipt-time quote states, trailing trade flow and same-segment future labels."""
from __future__ import annotations

import numpy as np
import pandas as pd

SECOND = 1_000_000
BASE = ["return10", "spread"]
BOOK = ["imbalance", "imbalance5", "micro_deviation", "log_depth"]
FLOW = ["flow", "log_notional"]
FULL = BASE + BOOK + FLOW


def load_session(paths, date, asset, cfg):
    books = pd.read_csv(paths["book_snapshot_5"])
    trades = pd.read_csv(paths["trades"])
    start = pd.Timestamp(date, tz="UTC").value // 1000
    for frame in (books, trades):
        if not pd.api.types.is_integer_dtype(frame.local_timestamp.dtype):
            raise ValueError("Receipt timestamps must be integer microseconds")
        t = frame.local_timestamp.to_numpy(np.int64)
        if (not len(t) or (np.diff(t) < 0).any() or (t < start).any() or
                (t >= start + 86400 * SECOND).any() or not frame.symbol.eq(asset).all() or
                not frame.exchange.eq(cfg["exchange"]).all()):
            raise ValueError(f"Wrong identity, ordering or UTC receipt day {date} {asset}")

    # Only one final state can be observed by an external clock at a given receipt timestamp.
    quote_rows = len(books)
    books = books.drop_duplicates("local_timestamp", keep="last")
    unique_rows = len(books)
    bid, ask, bq, aq = [books[[f"{side}[{i}].{field}" for i in range(5)]].to_numpy(float)
                         for side, field in (("bids", "price"), ("asks", "price"),
                                             ("bids", "amount"), ("asks", "amount"))]
    valid = (np.isfinite(np.column_stack([bid, ask, bq, aq])).all(axis=1) &
             (bid > 0).all(1) & (ask > 0).all(1) & (bq > 0).all(1) & (aq > 0).all(1) &
             (bid[:, 0] < ask[:, 0]) & (np.diff(bid, axis=1) < 0).all(1) &
             (np.diff(ask, axis=1) > 0).all(1))
    t = books.local_timestamp.to_numpy(np.int64)
    breaks = (~valid) | (np.diff(t, prepend=t[0]) > cfg["max_gap_seconds"] * SECOND)
    if not pd.api.types.is_integer_dtype(books.timestamp.dtype):
        raise ValueError("Snapshot source timestamps must be integer microseconds")
    states = pd.DataFrame(dict(t=t, source_time=books.timestamp.to_numpy(), bid=bid[:, 0], ask=ask[:, 0], bq=bq[:, 0], aq=aq[:, 0],
                               b5=bq.sum(1), a5=aq.sum(1), segment=np.cumsum(breaks)))[valid]
    if trades.id.isna().any():
        raise ValueError("Bitstamp trade identifiers required to deduplicate executions")
    duplicate_trades = trades.duplicated("id")
    if duplicate_trades.any():
        repeated = trades.loc[trades.duplicated("id", keep=False)]
        if repeated.groupby("id")[["side", "amount", "price"]].nunique(dropna=False).gt(1).any().any():
            raise ValueError("Conflicting payloads for a repeated Bitstamp trade identifier")
    trades = trades.loc[~duplicate_trades].copy()
    if not trades.side.isin(["buy", "sell", "unknown"]).all():
        raise ValueError("Unknown trade-side encoding")
    if not np.isfinite(trades[["price","amount"]]).all().all() or (trades[["price","amount"]] <= 0).any().any():
        raise ValueError("Nonpositive or nonfinite trade")
    candidates = []
    contexts = {}
    summary = dict(date=date, asset=asset, full_book_rows=quote_rows, tied_receipts=quote_rows-unique_rows,
                   full_trades=len(trades), duplicate_trades=int(duplicate_trades.sum()),
                   unknown_sides=int(trades.side.eq("unknown").sum()), invalid_states=int((~valid).sum()),
                   sampled_states=0, sampled_trades=0, segments=0)
    for hour in cfg["hours"]:
        begin = start + hour * 3600 * SECOND
        end = begin + cfg["window_minutes"] * 60 * SECOND
        sub = states[states.t.between(begin, end, inclusive="left")]
        tr = trades[trades.local_timestamp.between(begin, end, inclusive="left")]
        if sub.empty:
            raise ValueError(f"Missing registered quote window {date} {asset} {hour}")
        summary["sampled_states"] += len(sub)
        summary["sampled_trades"] += len(tr)
        for n, (_, book) in enumerate(sub.groupby("segment", sort=False)):
            key = f"{date}/{asset}/{hour}/{n}"
            bt = book.t.to_numpy()
            trail = tr[tr.local_timestamp.between(bt[0], bt[-1])]
            summary["segments"] += 1
            contexts[key] = book[["t","bid","ask","bq","aq","source_time"]].to_numpy()
            for mode in ("clock", "event"):
                result = features(book, trail, mode, cfg)
                if len(result):
                    candidates.append(result.assign(segment=key, mode=mode, date=date, asset=asset))
    if not candidates:
        raise ValueError(f"No valid decision times in {date} {asset}")
    return pd.concat(candidates, ignore_index=True), contexts, summary


def features(book, trades, mode, cfg):
    t = book.t.to_numpy(np.int64)
    lookback = cfg["feature_seconds"] * SECOND
    if mode == "clock":
        step = cfg["clock_step_seconds"] * SECOND
        decisions = np.arange((t[0] + step - 1) // step * step, t[-1]+1, step)
        idx = t.searchsorted(decisions, side="right") - 1
    elif mode == "event":
        idx = np.arange(0, len(t), cfg["event_step"])
        decisions = t[idx]
    else:
        raise ValueError("Unknown decision clock")
    past = t.searchsorted(decisions - lookback, side="right") - 1
    valid = past >= 0
    idx, past, decisions = idx[valid], past[valid], decisions[valid]
    bid = book.bid.to_numpy()
    ask = book.ask.to_numpy()
    mid = (ask + bid) / 2
    spread = (ask[idx] - bid[idx]) / mid[idx] * 10000
    bq, aq, b5, a5 = [book[key].to_numpy()[idx] for key in ("bq","aq","b5","a5")]
    imbalance = (bq-aq) / (bq+aq)
    tt = trades.local_timestamp.to_numpy()
    # Strictly earlier trades resolve ambiguous ordering across equal feed receipt times.
    left, right = tt.searchsorted(decisions - lookback), tt.searchsorted(decisions)
    value = (trades.price * trades.amount).to_numpy()
    signs = trades.side.map({"buy":1, "sell":-1, "unknown":0}).to_numpy(dtype=float)
    total = np.r_[0, np.cumsum(value)]
    signed = np.r_[0, np.cumsum(signs * value)]
    volume = total[right] - total[left]
    flow = np.divide(signed[right] - signed[left], volume, out=np.zeros(len(idx)), where=volume > 0)
    out = pd.DataFrame(dict(t=decisions, return10=10000*np.log(mid[idx]/mid[past]),
                            spread=spread, imbalance=imbalance, imbalance5=(b5-a5)/(b5+a5),
                            micro_deviation=0.5*spread*imbalance, log_depth=np.log1p((b5+a5)*mid[idx]),
                            flow=flow, log_notional=np.log1p(volume)))
    for h in cfg["horizons"]:
        if mode == "clock":
            end = decisions + h * SECOND
            j = t.searchsorted(end, side="right") - 1
            available = end <= t[-1]
        else:
            j = np.minimum(idx+h, len(t)-1)
            available = idx+h < len(t)
        # Class ordering down / flat / up. Do not label beyond a segment.
        delta = np.round(mid[j] - mid[idx], 10)
        out[f"y{h}"] = np.where(available, np.sign(delta) + 1, np.nan)
    return out
