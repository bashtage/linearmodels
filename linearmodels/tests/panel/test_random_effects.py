from itertools import product

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from linearmodels.panel.data import PanelData
from linearmodels.panel.model import RandomEffects
from linearmodels.tests._utility import warns_if_missing
from linearmodels.tests.panel._utility import (
    access_attributes,
    assert_frame_similar,
    datatypes,
    generate_data,
)

missing = [0.0, 0.20]
has_const = [True, False]
perms = list(product(missing, datatypes, has_const))
ids = ["-".join(str(param) for param in perm) for perm in perms]


@pytest.fixture(params=perms, ids=ids)
def data(request):
    missing, datatype, const = request.param
    return generate_data(missing, datatype, ntk=(1000, 3, 5), const=const)


def test_random_effects_small_sample(data):
    y = PanelData(data.y)
    with warns_if_missing(data.y, data.x):
        mod = RandomEffects(data.y, data.x)
    no_ss = mod.fit()
    ss = mod.fit(small_sample=True)
    if y.dataframe.shape[0] == mod.dependent.dataframe.shape[0]:
        assert_allclose(
            ss.variance_decomposition.Effects,
            no_ss.variance_decomposition.Effects,
            rtol=1e-10,
        )
    else:
        assert ss.variance_decomposition.Effects != no_ss.variance_decomposition.Effects

    with warns_if_missing(data.y, data.x):
        mod = RandomEffects(data.y, data.x, weights=data.w)
    # The sums of the weights differ between entities, also in a balanced panel
    no_ss = mod.fit()
    ss = mod.fit(small_sample=True)
    assert ss.variance_decomposition.Effects != no_ss.variance_decomposition.Effects


def test_results_access(data):
    with warns_if_missing(data.y, data.x):
        mod = RandomEffects(data.y, data.x)
    res = mod.fit(debiased=False)
    access_attributes(res)


def test_fitted_effects_residuals(data):
    with warns_if_missing(data.y, data.x):
        mod = RandomEffects(data.y, data.x)
    res = mod.fit()

    expected = mod.exog.values2d @ res.params.values
    expected = pd.DataFrame(expected, index=mod.exog.index, columns=["fitted_values"])
    assert_allclose(res.fitted_values, expected)
    assert_frame_similar(res.fitted_values, expected)

    expected.iloc[:, 0] = res.resids
    expected.columns = ["idiosyncratic"]
    assert_allclose(res.idiosyncratic, expected)
    assert_frame_similar(res.idiosyncratic, expected)

    fitted_error = res.fitted_values + res.idiosyncratic.values
    estimated_effects = mod.dependent.values2d - fitted_error
    expected.iloc[:, 0] = estimated_effects.iloc[:, 0]
    expected.columns = ["estimated_effects"]
    assert_allclose(res.estimated_effects, expected)
    assert_frame_similar(res.estimated_effects, expected)


def test_extra_df(data):
    with warns_if_missing(data.y, data.x):
        mod = RandomEffects(data.y, data.x)
    res = mod.fit()
    res_extra = mod.fit(extra_df=10)
    assert np.all(np.diag(res_extra.cov) > np.diag(res.cov))


def test_weighted_quasi_demeaning():
    # With weights that are constant within each entity, the weighted
    # estimator is WLS on the quasi-demeaned data using the same theta.
    rng = np.random.default_rng(0)
    nentity, nobs = 40, 5
    index = pd.MultiIndex.from_product([np.arange(nentity), np.arange(nobs)])
    effects = np.repeat(rng.standard_normal(nentity), nobs)
    x = pd.DataFrame(
        {
            "const": 1.0,
            "x1": rng.standard_normal(nentity * nobs),
            "x2": rng.standard_normal(nentity * nobs),
        },
        index=index,
    )
    y = x @ np.array([1.0, 0.5, -0.3]) + effects + rng.standard_normal(nentity * nobs)
    y = y.to_frame("y")
    w = pd.Series(np.repeat(rng.uniform(0.3, 3.0, nentity), nobs), index=index)

    res = RandomEffects(y, x, weights=w).fit()

    theta = np.asarray(res.theta.reindex(index.get_level_values(0)))
    y_demeaned = y.to_numpy() - theta * y.groupby(level=0).transform("mean")
    x_demeaned = x.to_numpy() - theta * x.groupby(level=0).transform("mean")
    root_w = np.sqrt(w.to_numpy())[:, None]
    expected = np.linalg.lstsq(
        root_w * x_demeaned.to_numpy(), root_w * y_demeaned.to_numpy(), rcond=None
    )[0]
    assert_allclose(res.params, np.squeeze(expected))


@pytest.mark.parametrize("small_sample", [True, False])
def test_weighted_against_gls(small_sample):
    rng = np.random.default_rng(0)
    nentity = 30
    entity = np.repeat(np.arange(nentity), rng.integers(2, 8, nentity))
    nobs = entity.shape[0]
    time = pd.Series(entity).groupby(entity).cumcount()
    index = pd.MultiIndex.from_arrays([entity, time])
    d = (entity[:, None] == np.arange(nentity)).astype(float)
    w = rng.uniform(0.2, 5.0, nentity)[entity] * rng.uniform(0.5, 2.0, nobs)
    w /= w.mean()
    x = np.c_[np.ones(nobs), rng.standard_normal((nobs, 2))]
    eps = rng.standard_normal(nobs) / np.sqrt(w)
    y = x.sum(1) + d @ rng.standard_normal(nentity) + eps
    res = RandomEffects(
        pd.Series(y, index=index),
        pd.DataFrame(x, index=index),
        weights=pd.Series(w, index=index),
    ).fit(small_sample=small_sample)

    variances = res.variance_decomposition
    v = variances["Effects"] * d @ d.T + np.diag(variances["Residual"] / w)
    vinv_x = np.linalg.solve(v, x)
    assert_allclose(res.params, np.linalg.solve(vinv_x.T @ x, vinv_x.T @ y))
