"""Chronological train/evaluation masks for overlapping forward-label intervals."""
from __future__ import annotations

import pandas as pd


def fold_masks(frame: pd.DataFrame, *, start, stop, decision: str, label_end: str,
               label_available: str, lookback=None, embargo="0D") -> tuple[pd.Series,pd.Series]:
    """Select one expanding or fixed-duration rolling-origin fold.

    Input timestamps (naive dates interpreted as UTC) describe a decision, the
    end of the outcome interval, and the time its realized label was available.
    Training labels must already be available strictly before start minus the
    embargo. A lookback bounds training *decisions* back from that boundary.
    Evaluation decisions and realized label ends must fall in [start, stop).
    Evaluation labels can be published later since scoring is retrospective.
    """
    start, stop = (pd.to_datetime(x, utc=True) for x in (start,stop))
    gap = pd.Timedelta(embargo)
    span = pd.Timedelta(lookback) if lookback is not None else None
    if (pd.isna(start) or pd.isna(stop) or start >= stop or pd.isna(gap) or gap < pd.Timedelta(0)
        or (span is not None and (pd.isna(span) or span <= pd.Timedelta(0)))):
        raise ValueError("invalid fold bounds, training lookback or embargo")
    d, e, k = (pd.to_datetime(frame[col], utc=True) for col in (decision,label_end,label_available))
    if d.isna().any() or e.isna().any() or k.isna().any() or (e < d).any() or (k < e).any():
        raise ValueError("each completed label needs decision <= label end <= label availability")
    train_stop = start - gap
    train = (d < train_stop) & (e < train_stop) & (k < train_stop)
    if span is not None:
        train &= d >= train_stop-span
    test = (d >= start) & (d < stop) & (e < stop)
    return train, test
