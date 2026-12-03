import pandas as pd
import pytest

from qlab.validation import fold_masks


def test_rolling_purges_overlap_delayed_labels_and_embargo():
    data = pd.DataFrame({
        "decision": pd.to_datetime(["2020-01-01","2020-01-11","2020-01-12","2020-01-15",
                                    "2020-01-16","2020-01-20","2020-01-25"]),
        "end": pd.to_datetime(["2020-01-03","2020-01-13","2020-01-14","2020-01-17",
                               "2020-01-21","2020-01-23","2020-02-01"]),
        "available": pd.to_datetime(["2020-01-04","2020-01-15","2020-01-19","2020-01-18",
                                     "2020-01-22","2020-02-02","2020-02-02"]),
    })
    params = dict(start="2020-01-20", stop="2020-02-01", decision="decision",
                  label_end="end", label_available="available")
    train,test = fold_masks(data,lookback="7D",embargo="2D",**params)
    assert list(data.index[train]) == [1]
    assert list(data.index[test]) == [5]
    expanding,_ = fold_masks(data,**params)
    assert list(data.index[expanding]) == [0,1,2,3]
    with pytest.raises(ValueError):
        fold_masks(data,embargo="-1D",**params)
    with pytest.raises(ValueError):
        fold_masks(data.assign(available=data.decision),**params)
