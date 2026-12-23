import numpy as np
import pytest

from linearmodels.iv import IVGMM
from linearmodels.system import IVSystemGMM


@pytest.fixture(scope="module")
def model():
    rng = np.random.default_rng(12345)
    nobs = 200
    z = rng.standard_normal((nobs, 2))
    x = z @ np.array([1.0, 0.5]) + rng.standard_normal(nobs)
    y = 2.0 * x + rng.standard_normal(nobs)
    exog = np.ones((nobs, 1))
    return IVGMM(y, exog, x, z)


@pytest.mark.parametrize("iter_limit", [0, -1])
def test_gmm_iter_limit_must_be_positive(model, iter_limit):
    # Non-positive limits used to be silently treated as a one-step fit.
    with pytest.raises(ValueError, match="iter_limit must be a positive integer"):
        model.fit(iter_limit=iter_limit)


@pytest.mark.parametrize("tol", [-1e-4, -1.0, np.nan, np.inf])
def test_gmm_tol_must_be_non_negative_and_finite(model, tol):
    with pytest.raises(ValueError, match="tol must be non-negative and finite"):
        model.fit(tol=tol)


@pytest.fixture(scope="module")
def system_model():
    rng = np.random.default_rng(12345)
    nobs = 200
    z = rng.standard_normal((nobs, 2))
    x = z @ np.array([1.0, 0.5]) + rng.standard_normal(nobs)
    y = 2.0 * x + rng.standard_normal(nobs)
    exog = np.ones((nobs, 1))
    equations = {"eq1": {"dependent": y, "exog": exog, "endog": x, "instruments": z}}
    return IVSystemGMM(equations)


@pytest.mark.parametrize("tol", [-1e-4, -1.0, np.nan, np.inf])
def test_system_gmm_tol_must_be_non_negative_and_finite(system_model, tol):
    with pytest.raises(ValueError, match="tol must be non-negative and finite"):
        system_model.fit(tol=tol)


@pytest.mark.parametrize("iter_limit", [0, -1])
def test_system_gmm_iter_limit_must_be_positive(system_model, iter_limit):
    with pytest.raises(ValueError, match="iter_limit must be a positive integer"):
        system_model.fit(iter_limit=iter_limit)
