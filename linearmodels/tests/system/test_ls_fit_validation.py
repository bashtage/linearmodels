import numpy as np
from numpy.testing import assert_allclose
import pytest

from linearmodels.system.model import IV3SLS, SUR
from linearmodels.tests.system._utility import generate_3sls_data_v2, generate_data


@pytest.fixture(scope="module")
def sur_model():
    return SUR(generate_data(n=80, k=3, p=3))


@pytest.fixture(scope="module")
def iv3sls_model():
    return IV3SLS(generate_3sls_data_v2(n=80))


@pytest.fixture(params=["sur", "iv3sls"])
def ls_system_model(request, sur_model, iv3sls_model):
    return sur_model if request.param == "sur" else iv3sls_model


@pytest.mark.parametrize(
    "tol",
    [
        np.nan,
        np.inf,
        -np.inf,
        0.0,
        0,
        -1e-6,
        -1.0,
        True,
        False,
        pytest.param(np.bool_(True), id="np_bool_true"),
        "1e-6",
        None,
        pytest.param(np.float64(np.nan), id="np_float64_nan"),
    ],
)
@pytest.mark.parametrize(
    ("method", "iterate"),
    [("gls", True), ("gls", False), ("ols", False)],
)
def test_ls_system_fit_invalid_tol(ls_system_model, tol, method, iterate):
    with pytest.raises(ValueError, match="tol must be a finite positive number"):
        ls_system_model.fit(method=method, iterate=iterate, tol=tol)


@pytest.mark.parametrize(
    "iter_limit",
    [
        0,
        -1,
        -10,
        pytest.param(np.int64(0), id="np_int64_0"),
        pytest.param(np.int64(-2), id="np_int64_neg2"),
        1.5,
        1.0,
        np.nan,
        np.inf,
        -np.inf,
        True,
        False,
        pytest.param(np.bool_(True), id="np_bool_true"),
        "10",
        None,
    ],
)
@pytest.mark.parametrize(
    ("method", "iterate"),
    [("gls", True), ("gls", False), ("ols", False)],
)
def test_ls_system_fit_invalid_iter_limit(ls_system_model, iter_limit, method, iterate):
    with pytest.raises(ValueError, match="iter_limit must be an integer >= 1"):
        ls_system_model.fit(method=method, iterate=iterate, iter_limit=iter_limit)


def test_ls_system_fit_valid_tol_and_iter_limit(ls_system_model):
    res_one_step = ls_system_model.fit(method="gls", iterate=False)
    res_iter_one = ls_system_model.fit(method="gls", iterate=True, iter_limit=1)
    assert res_iter_one.iterations == 1
    assert_allclose(res_iter_one.params, res_one_step.params)

    res_np_types = ls_system_model.fit(
        method="gls",
        iterate=True,
        iter_limit=np.int64(3),
        tol=np.float64(1e-6),
    )
    assert 1 <= res_np_types.iterations <= 3
    assert np.all(np.isfinite(res_np_types.params))

    res_int_tol = ls_system_model.fit(method="gls", iterate=True, iter_limit=5, tol=1)
    assert 1 <= res_int_tol.iterations <= 5
    assert np.all(np.isfinite(res_int_tol.params))
