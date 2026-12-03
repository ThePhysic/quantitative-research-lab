"""Causal log-price deviations used in the executable research benchmark."""
import numpy as np


def prior_log_deviation(prices, window):
    """(log price - prior mean) / prior sample SD; skip warm-up or flat history."""
    values = np.asarray(prices, dtype=float)
    if (values.ndim != 1 or not np.all(np.isfinite(values) & (values > 0)) or
            type(window) is not int or window < 2):
        raise ValueError("expected positive finite prices and a lookback of at least two")
    log_rate = np.log(values)
    result = np.full(len(values), np.nan)
    if len(values) <= window:
        return result
    # Two-pass local variance avoids cancellation after a volatile regime drops
    # out of a nearly constant window. Bound the temporary centered arrays.
    histories = np.lib.stride_tricks.sliding_window_view(log_rate[:-1], window)
    batch_size = max(1, 262_144 // window)
    for start in range(0, len(histories), batch_size):
        block = histories[start:start + batch_size]
        stop = start + len(block)
        mean = block.mean(axis=1)
        scale = block.std(axis=1, ddof=1, mean=mean[:, None])
        target = slice(start + window, stop + window)
        np.divide(log_rate[target] - mean, scale, out=result[target], where=scale > 1.e-12)
    return result
