"""Validation of the extra_df argument in panel models and covariances."""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from linearmodels.panel import (
    BetweenOLS,
    FirstDifferenceOLS,
    PanelOLS,
    PooledOLS,
    RandomEffects,
)
from linearmodels.panel.covariance import (
    ACCovariance,
    ClusteredCovariance,
    DriscollKraay,
    HeteroskedasticCovariance,
    HomoskedasticCovariance,
)

PANEL_MODELS = [PooledOLS, BetweenOLS, FirstDifferenceOLS, RandomEffects]


@pytest.fixture(scope="module")
def panel_data():
    rng = np.random.default_rng(0)
    nentity, nperiod = 20, 5
    index = pd.MultiIndex.from_product(
        [np.arange(nentity), np.arange(nperiod)], names=["entity", "time"]
    )
    nobs = nentity * nperiod
    x = pd.DataFrame(rng.standard_normal((nobs, 2)), index=index, columns=["x1", "x2"])
    y = pd.Series(
        0.5 * x["x1"] - 0.3 * x["x2"] + rng.standard_normal(nobs),
        index=index,
        name="y",
    )
    return y, x


@pytest.mark.parametrize("cls", PANEL_MODELS)
@pytest.mark.parametrize(
    "extra_df",
    [
        pytest.param(0, id="int-0"),
        pytest.param(np.int32(0), id="np-int32-0"),
        pytest.param(np.int64(2), id="np-int64-2"),
        pytest.param(np.int32(2), id="np-int32-2"),
        pytest.param(np.uint8(2), id="np-uint8-2"),
    ],
)
def test_extra_df_accepts_non_negative_integers_and_numpy_scalars(
    panel_data, cls, extra_df
):
    y, x = panel_data
    mod = cls(y, x)
    expected = mod.fit(extra_df=int(extra_df))
    actual = mod.fit(extra_df=extra_df)
    assert_allclose(actual.cov, expected.cov)
    assert_allclose(actual.std_errors, expected.std_errors)


@pytest.mark.parametrize("cls", PANEL_MODELS)
@pytest.mark.parametrize(
    "invalid_extra_df",
    [
        pytest.param(True, id="bool-true"),
        pytest.param(False, id="bool-false"),
        pytest.param(np.bool_(True), id="np-bool-true"),
        pytest.param(np.bool_(False), id="np-bool-false"),
        pytest.param("2", id="str-digit"),
        pytest.param("invalid", id="str-text"),
        pytest.param(1.5, id="float-1.5"),
        pytest.param(2.0, id="float-2.0"),
        pytest.param(np.float64(2.0), id="np-float64-2.0"),
        pytest.param(None, id="none"),
        pytest.param([2], id="list"),
        pytest.param(np.array([2]), id="ndarray"),
    ],
)
def test_extra_df_rejects_bool_and_non_integer_types(panel_data, cls, invalid_extra_df):
    y, x = panel_data
    mod = cls(y, x)
    with pytest.raises(TypeError, match="extra_df must be a non-negative integer"):
        mod.fit(extra_df=invalid_extra_df)


@pytest.mark.parametrize("cls", PANEL_MODELS)
@pytest.mark.parametrize(
    "negative_extra_df",
    [
        pytest.param(-1, id="int-neg1"),
        pytest.param(-100, id="int-neg100"),
        pytest.param(np.int64(-1), id="np-int64-neg1"),
        pytest.param(np.int32(-5), id="np-int32-neg5"),
    ],
)
def test_extra_df_rejects_negative_integers(panel_data, cls, negative_extra_df):
    y, x = panel_data
    mod = cls(y, x)
    with pytest.raises(ValueError, match="extra_df must be a non-negative integer"):
        mod.fit(extra_df=negative_extra_df)


def test_panel_ols_still_rejects_extra_df_kwarg(panel_data):
    y, x = panel_data
    mod = PanelOLS(y, x, entity_effects=True)
    with pytest.raises(ValueError, match="extra_df"):
        mod.fit(extra_df=2)


@pytest.mark.parametrize(
    "cov_cls",
    [
        HomoskedasticCovariance,
        HeteroskedasticCovariance,
        ClusteredCovariance,
        DriscollKraay,
        ACCovariance,
    ],
)
def test_panel_covariance_validates_extra_df(panel_data, cov_cls):
    y, x = panel_data
    y_arr = y.to_numpy()[:, None]
    x_arr = x.to_numpy()
    params = np.linalg.lstsq(x_arr, y_arr, rcond=None)[0]
    entity_ids = y.index.codes[0].astype(np.int64)[:, None]
    time_ids = y.index.codes[1].astype(np.int64)[:, None]

    base = cov_cls(
        y_arr, x_arr, params, entity_ids, time_ids, debiased=True, extra_df=2
    )
    np_int = cov_cls(
        y_arr,
        x_arr,
        params,
        entity_ids,
        time_ids,
        debiased=True,
        extra_df=np.int64(2),
    )
    assert_allclose(np_int.cov, base.cov)

    for bad_type in (True, False, np.bool_(True), "2", 1.5, None):
        with pytest.raises(TypeError, match="extra_df must be a non-negative integer"):
            cov_cls(
                y_arr,
                x_arr,
                params,
                entity_ids,
                time_ids,
                debiased=True,
                extra_df=bad_type,
            )

    for neg in (-1, -100, np.int64(-2)):
        with pytest.raises(ValueError, match="extra_df must be a non-negative integer"):
            cov_cls(
                y_arr,
                x_arr,
                params,
                entity_ids,
                time_ids,
                debiased=True,
                extra_df=neg,
            )
