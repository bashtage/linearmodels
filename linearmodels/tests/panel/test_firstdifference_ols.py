from contextlib import nullcontext
from itertools import product

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from linearmodels.iv import IV2SLS
from linearmodels.panel.model import FirstDifferenceOLS
from linearmodels.tests._utility import warns_if_missing
from linearmodels.tests.panel._utility import (
    access_attributes,
    assert_frame_similar,
    assert_results_equal,
    datatypes,
    generate_data,
)

missing = [0.0, 0.20]
perms = list(product(missing, datatypes))
ids = ["-".join(str(param) for param in perm) for perm in perms]


@pytest.fixture(params=perms, ids=ids)
def data(request):
    missing, datatype = request.param
    return generate_data(missing, datatype, other_effects=1)


def test_firstdifference_ols(data):
    with warns_if_missing(data.y, data.x):
        mod = FirstDifferenceOLS(data.y, data.x)
    res = mod.fit(debiased=False)

    y = mod.dependent.values3d
    x = mod.exog.values3d
    dy = np.array(y[0, 1:] - y[0, :-1])
    dy = pd.DataFrame(
        dy,
        index=mod.dependent.panel.major_axis[1:],
        columns=mod.dependent.panel.minor_axis,
    )
    dy = dy.T.stack()
    dy = dy.reindex(mod.dependent.index)

    dx = x[:, 1:] - x[:, :-1]
    _dx = {}
    for i, dxi in enumerate(dx):
        temp = pd.DataFrame(
            dxi,
            index=mod.dependent.panel.major_axis[1:],
            columns=mod.dependent.panel.minor_axis,
        )
        temp = temp.T.stack()
        temp = temp.reindex(mod.dependent.index)
        _dx[mod.exog.vars[i]] = temp
    dx = pd.DataFrame(index=_dx[mod.exog.vars[i]].index)
    for key, _dx_value in _dx.items():
        dx[key] = _dx_value
    dx = dx[mod.exog.vars]
    drop = dy.isnull() | np.any(dx.isnull(), 1)
    dy = dy.loc[~drop]
    dx = dx.loc[~drop]

    ols_mod = IV2SLS(dy, dx, None, None)
    ols_res = ols_mod.fit(cov_type="unadjusted")
    assert_results_equal(res, ols_res)

    res = mod.fit(cov_type="robust", debiased=False)
    ols_res = ols_mod.fit(cov_type="robust")
    assert_results_equal(res, ols_res)

    clusters = data.vc1
    ols_clusters = mod.reformat_clusters(data.vc1)
    fd = mod.dependent.first_difference()
    ols_clusters = ols_clusters.dataframe.loc[fd.index]
    res = mod.fit(cov_type="clustered", clusters=clusters, debiased=False)
    ols_res = ols_mod.fit(cov_type="clustered", clusters=ols_clusters)
    assert_results_equal(res, ols_res)

    res = mod.fit(cov_type="clustered", cluster_entity=True, debiased=False)
    entity_clusters = mod.dependent.first_difference().entity_ids
    ols_res = ols_mod.fit(cov_type="clustered", clusters=entity_clusters)
    assert_results_equal(res, ols_res)

    ols_clusters["entity.clusters"] = entity_clusters
    ols_clusters = ols_clusters.astype(np.int32)
    res = mod.fit(
        cov_type="clustered", cluster_entity=True, clusters=data.vc1, debiased=False
    )
    ols_res = ols_mod.fit(cov_type="clustered", clusters=ols_clusters)
    assert_results_equal(res, ols_res)


def test_firstdifference_ols_weighted(data):
    with warns_if_missing(data.y, data.x):
        mod = FirstDifferenceOLS(data.y, data.x, weights=data.w)
    res = mod.fit(debiased=False)

    y = mod.dependent.values3d
    x = mod.exog.values3d
    dy = np.array(y[0, 1:] - y[0, :-1])
    dy = pd.DataFrame(
        dy,
        index=mod.dependent.panel.major_axis[1:],
        columns=mod.dependent.panel.minor_axis,
    )
    dy = dy.T.stack()
    dy = dy.reindex(mod.dependent.index)

    dx = x[:, 1:] - x[:, :-1]
    _dx = {}
    for i, dxi in enumerate(dx):
        temp = pd.DataFrame(
            dxi,
            index=mod.dependent.panel.major_axis[1:],
            columns=mod.dependent.panel.minor_axis,
        )
        temp = temp.T.stack()
        temp = temp.reindex(mod.dependent.index)
        _dx[mod.exog.vars[i]] = temp
    dx = pd.DataFrame(index=_dx[mod.exog.vars[i]].index)
    for key, _dx_value in _dx.items():
        dx[key] = _dx_value
    dx = dx[mod.exog.vars]

    w = mod.weights.values3d
    w = 1.0 / w
    sw = w[0, 1:] + w[0, :-1]
    sw = pd.DataFrame(
        sw,
        index=mod.dependent.panel.major_axis[1:],
        columns=mod.dependent.panel.minor_axis,
    )
    sw = sw.T.stack()
    sw = sw.reindex(mod.dependent.index)
    sw = 1.0 / sw
    sw = sw / sw.mean()

    drop = dy.isnull() | np.any(dx.isnull(), 1) | sw.isnull()
    dy = dy.loc[~drop]
    dx = dx.loc[~drop]
    sw = sw.loc[~drop]

    ols_mod = IV2SLS(dy, dx, None, None, weights=sw)
    ols_res = ols_mod.fit(cov_type="unadjusted")
    assert_results_equal(res, ols_res)

    res = mod.fit(cov_type="robust", debiased=False)
    ols_res = ols_mod.fit(cov_type="robust")
    assert_results_equal(res, ols_res)

    clusters = data.vc1
    ols_clusters = mod.reformat_clusters(data.vc1)
    fd = mod.dependent.first_difference()
    ols_clusters = ols_clusters.dataframe.loc[fd.index]

    res = mod.fit(cov_type="clustered", clusters=clusters, debiased=False)
    ols_res = ols_mod.fit(cov_type="clustered", clusters=ols_clusters)
    assert_results_equal(res, ols_res)


def test_first_difference_errors(data):
    if isinstance(data.x, pd.DataFrame):
        time = data.y.index.levels[1][0]
        y = data.y.xs(time, level=1, drop_level=False)
        x = data.x.xs(time, level=1, drop_level=False)
    else:
        x = data.x[:, [0], :]
        y = data.y[[0], :]

    match = r"Panel must have at least 2"
    missing_warning = warns_if_missing(y, x)
    if data.y.ndim == 3:
        match = r"dependent and exog must have the"
        # The shapes are checked before the missing values are dropped
        missing_warning = nullcontext()

    with pytest.raises(ValueError, match=match):
        with missing_warning:
            FirstDifferenceOLS(y, x)

    if not isinstance(data.x, pd.DataFrame):
        return
    x = data.x.copy()
    x["Intercept"] = 1.0
    with pytest.raises(ValueError, match=r"Constants are not allowed"):
        with warns_if_missing(data.y, x):
            FirstDifferenceOLS(data.y, x)


def test_results_access(data):
    with warns_if_missing(data.y, data.x):
        mod = FirstDifferenceOLS(data.y, data.x)
    res = mod.fit(debiased=False)
    access_attributes(res)


def test_firstdifference_error(data):
    with warns_if_missing(data.y, data.x):
        mod = FirstDifferenceOLS(data.y, data.x)

    clusters = mod.dependent.dataframe.copy()
    for entity in mod.dependent.entities:
        clusters.loc[entity] = np.random.randint(9)
    clusters.iloc[::3, :] = clusters.iloc[::3, :] + 1
    if np.prod(data.y.shape) == clusters.shape[0]:
        match = r"clusters must be identical"
    else:
        match = r"clusters must have the same number"
    with pytest.raises(ValueError, match=match):
        mod.fit(cov_type="clustered", clusters=clusters)


def test_fitted_effects_residuals(data):
    with warns_if_missing(data.y, data.x):
        mod = FirstDifferenceOLS(data.y, data.x)
    res = mod.fit()

    expected = mod.exog.values2d @ res.params.values
    expected = pd.DataFrame(expected, index=mod.exog.index, columns=["fitted_values"])
    assert_allclose(res.fitted_values, expected)
    assert_frame_similar(res.fitted_values, expected)

    idiosyncratic = pd.DataFrame(
        mod.dependent.values2d - expected.values, index=expected.index
    )
    expected.iloc[:, 0] = idiosyncratic.iloc[:, 0]
    expected.columns = ["idiosyncratic"]
    assert_allclose(res.idiosyncratic, expected)
    assert_frame_similar(res.idiosyncratic, expected)

    expected.iloc[:, 0] = np.nan
    expected.columns = ["estimated_effects"]
    assert_allclose(res.estimated_effects, expected)
    assert_frame_similar(res.estimated_effects, expected)


def test_extra_df(data):
    with warns_if_missing(data.y, data.x):
        mod = FirstDifferenceOLS(data.y, data.x)
    res = mod.fit()
    res_extra = mod.fit(extra_df=10)
    assert np.all(np.diag(res_extra.cov) > np.diag(res.cov))


def _make_fd_panel(nentity, nperiod, seed=0):
    rg = np.random.default_rng(seed)
    index = pd.MultiIndex.from_product(
        [np.arange(nentity), np.arange(nperiod)], names=["entity", "time"]
    )
    nobs = nentity * nperiod
    y = pd.Series(rg.standard_normal(nobs), index=index, name="y")
    x_var = rg.standard_normal(nobs)
    entity_val = np.repeat(np.arange(1, nentity + 1, dtype=float), nperiod)
    return y, x_var, entity_val, index


def test_first_difference_time_invariant_regressor():
    y, x_var, entity_val, index = _make_fd_panel(5, 4)
    x = pd.DataFrame({"x_var": x_var, "x_inv": entity_val}, index=index)
    with pytest.raises(ValueError, match="collinear in the first differences"):
        FirstDifferenceOLS(y, x).fit()

    res = FirstDifferenceOLS(y, x, check_rank=False).fit()
    ref = FirstDifferenceOLS(y, x[["x_var"]]).fit()
    assert res.params.shape == (2,)
    assert_allclose(res.params["x_var"], ref.params["x_var"])
    assert_allclose(res.params["x_inv"], 0.0, atol=1e-12)
    assert_allclose(res.rsquared, ref.rsquared)


def test_first_difference_time_invariant_regressor_weighted():
    y, x_var, entity_val, index = _make_fd_panel(5, 4, seed=1)
    rg = np.random.default_rng(2)
    x = pd.DataFrame({"x_var": x_var, "x_inv": entity_val}, index=index)
    w = pd.Series(rg.uniform(0.5, 2.0, len(index)), index=index, name="w")
    with pytest.raises(ValueError, match="collinear in the first differences"):
        FirstDifferenceOLS(y, x, weights=w).fit()

    res = FirstDifferenceOLS(y, x, weights=w, check_rank=False).fit()
    ref = FirstDifferenceOLS(y, x[["x_var"]], weights=w).fit()
    assert res.params.shape == (2,)
    assert_allclose(res.params["x_var"], ref.params["x_var"])
    assert_allclose(res.params["x_inv"], 0.0, atol=1e-12)


def test_first_difference_collinear_after_differencing():
    y, x_var, entity_val, index = _make_fd_panel(5, 4, seed=3)
    x = pd.DataFrame({"x1": x_var, "x2": x_var + entity_val}, index=index)
    with pytest.raises(ValueError, match="collinear in the first differences"):
        FirstDifferenceOLS(y, x).fit()

    res = FirstDifferenceOLS(y, x, check_rank=False).fit()
    assert res.params.shape == (2,)
    assert np.all(np.isfinite(res.params))


def test_first_difference_fewer_differences_than_regressors():
    rg = np.random.default_rng(4)
    index = pd.MultiIndex.from_product(
        [np.arange(2), np.arange(2)], names=["entity", "time"]
    )
    y = pd.Series(rg.standard_normal(4), index=index, name="y")
    x = pd.DataFrame(
        rg.standard_normal((4, 3)), index=index, columns=["x0", "x1", "x2"]
    )
    with pytest.raises(ValueError, match="collinear in the first differences"):
        FirstDifferenceOLS(y, x).fit()

    res = FirstDifferenceOLS(y, x, check_rank=False).fit(debiased=False)
    assert res.params.shape == (3,)


def test_first_difference_from_formula_rank_check():
    y, x_var, entity_val, index = _make_fd_panel(5, 4, seed=5)
    df = pd.DataFrame({"y": y, "x_var": x_var, "x_inv": entity_val}, index=index)
    with pytest.raises(ValueError, match="collinear in the first differences"):
        FirstDifferenceOLS.from_formula("y ~ x_var + x_inv", df).fit()

    res = FirstDifferenceOLS.from_formula(
        "y ~ x_var + x_inv", df, check_rank=False
    ).fit()
    assert res.params.shape == (2,)
    assert_allclose(res.params["x_inv"], 0.0, atol=1e-12)
