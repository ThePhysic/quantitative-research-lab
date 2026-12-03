"""Causal log-price deviations used in the executable research benchmark."""
import numpy as np
import pandas as pd


def prior_log_deviation(prices, window):
    """(log price - prior mean) / prior sample SD; skip warm-up or flat history."""
    values = np.asarray(prices, dtype=float)
    if (values.ndim != 1 or not np.all(np.isfinite(values) & (values > 0)) or
            type(window) is not int or window < 2):
        raise ValueError("expected positive finite prices and a lookback of at least two")
    log_rate = pd.Series(np.log(values))
    history = log_rate.shift().rolling(window)
    scale = history.std(ddof=1)
    return ((log_rate - history.mean()) / scale.where(scale > 1.e-12)).to_numpy()
