"""Positionally paired inputs use the entity and time groups of dependent."""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from linearmodels import (
    BetweenOLS,
    FamaMacBeth,
    FirstDifferenceOLS,
    PanelOLS,
    PooledOLS,
    RandomEffects,
)

MODELS = [
    PooledOLS,
    PanelOLS,
    BetweenOLS,
    FirstDifferenceOLS,
    RandomEffects,
    FamaMacBeth,
]


@pytest.mark.parametrize("model", MODELS)
def test_grid_inputs_on_time_sorted_rows(model):
    rng = np.random.default_rng(871)
    index = pd.MultiIndex.from_product([range(8), range(5)])
    grid = rng.standard_normal((2, 5, 8))
    y_grid = 2 * grid[0] - grid[1] + rng.standard_normal((5, 8))
    x = pd.DataFrame(grid.T.reshape(40, 2), index=index).sort_index(level=1)
    y = pd.Series(y_grid.T.ravel(), index=index).sort_index(level=1)
    weights = 0.5 + rng.random((5, 8))
    row_weights = pd.Series(weights.T.ravel(), index=index).sort_index(level=1)
    expected = model(y, x, weights=row_weights).fit().params
    assert_allclose(model(y, grid, weights=weights).fit().params, expected)
    assert_allclose(model(y_grid, x, weights=weights).fit().params, expected)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("weighted", [False, True])
def test_positional_column_on_unbalanced_panel(model, weighted):
    rng = np.random.default_rng(322)
    index = pd.MultiIndex.from_product([list("abcdefgh"), range(5)])
    frame = pd.DataFrame(rng.standard_normal((40, 2)), index=index, columns=["y", "x"])
    frame = frame.drop(index[[0, 7, 19, 26]]).sample(frac=1, random_state=19)
    weights = 0.5 + rng.random(len(frame)) if weighted else None
    kwargs = {"time_effects": True} if model is PanelOLS else {}
    expected = model(frame.y, frame[["x"]], weights=weights, **kwargs).fit()
    actual = model(frame.y, frame[["x"]].to_numpy(), weights=weights, **kwargs).fit()
    assert_allclose(actual.params, expected.params, rtol=1e-10, atol=1e-12)
    assert_allclose(actual.cov, expected.cov, rtol=1e-10, atol=1e-12)
    assert_allclose(actual.resids, expected.resids, rtol=1e-10, atol=1e-12)


def test_positional_first_difference_matches_direct_regression():
    index = pd.MultiIndex.from_product([list("abc"), [4, 3, 2, 1]])
    values = np.array([3.0, 1.0, 4.0, 2.0, 5.0, 2.0, 1.0, 6.0, 2.0, 7.0, 4.0, 3.0])
    noise = np.array([0.0, 0.2, -0.1, 0.3, 0.1, -0.2, 0.2, 0.0, -0.1, 0.1, 0.2, -0.2])
    y = pd.Series(2 * values + noise, index=index)
    x = values.reshape(3, 4).T
    # Both arrays run from the latest to the earliest period. Reverse them
    # before differencing so that the oracle subtracts the preceding period.
    dx = np.diff(x[::-1], axis=0).T.reshape(-1, 1)
    dy = np.diff(y.to_numpy().reshape(3, 4)[:, ::-1], axis=1).ravel()
    expected = np.linalg.lstsq(dx, dy, rcond=None)[0]
    result = FirstDifferenceOLS(y, x).fit()
    assert_allclose(result.params, expected)
