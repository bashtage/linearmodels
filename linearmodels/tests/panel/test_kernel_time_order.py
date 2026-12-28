"""
The kernel covariances (cov_type="kernel" and "ac") use the order of time

A MultiIndex can store its time labels in any order. pd.concat with a dictionary keeps
the order of its keys, for example. The covariances used the stored order as the order
of time, so that the lags were wrong.
"""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pandas as pd
import pytest

from linearmodels.panel import (
    FirstDifferenceOLS,
    PanelOLS,
    PooledOLS,
    RandomEffects,
)
from linearmodels.panel.data import PanelData

NENTITY = 20
STORED_ORDER = [3, 0, 5, 1, 7, 4, 2, 6]
LABELS = {
    "int": pd.Index(np.arange(2000, 2008)),
    "float": pd.Index(np.arange(8) / 4),
    "date": pd.date_range("2000-01-01", periods=8, freq="D"),
}


def sorted_and_unsorted(labels):
    """The same data with the time labels in order and in STORED_ORDER"""
    rng = np.random.default_rng(0)
    periods = {}
    error = np.zeros(NENTITY)
    for label in labels:
        error = 0.8 * error + rng.standard_normal(NENTITY) + rng.standard_normal()
        x = rng.standard_normal(NENTITY) + rng.standard_normal()
        # Some entities are missing in each period
        frame = pd.DataFrame({"y": x + error, "x": x})
        periods[label] = frame[rng.uniform(size=NENTITY) < 0.9]
    stored = {labels[i]: periods[labels[i]] for i in STORED_ORDER}
    unsorted = pd.concat(stored, names=["time", "entity"]).swaplevel()
    assert not unsorted.index.levels[1].is_monotonic_increasing
    return unsorted.sort_index(), unsorted


@pytest.mark.parametrize("labels", LABELS.values(), ids=LABELS)
@pytest.mark.parametrize("cov_type", ["kernel", "ac"])
@pytest.mark.parametrize(
    "model", [PooledOLS, PanelOLS, FirstDifferenceOLS, RandomEffects]
)
def test_covariance_uses_the_order_of_time(model, cov_type, labels):
    data, unsorted = sorted_and_unsorted(labels)
    expected = model(data["y"], data[["x"]]).fit(cov_type=cov_type, bandwidth=2)
    res = model(unsorted["y"], unsorted[["x"]]).fit(cov_type=cov_type, bandwidth=2)
    assert_allclose(res.params, expected.params)
    assert_allclose(res.cov, expected.cov)


@pytest.mark.parametrize("labels", LABELS.values(), ids=LABELS)
def test_time_ids_are_in_the_order_of_time(labels):
    _, unsorted = sorted_and_unsorted(labels)
    expected = labels.get_indexer(unsorted.index.get_level_values("time"))
    assert_array_equal(PanelData(unsorted).time_ids, expected[:, None])
