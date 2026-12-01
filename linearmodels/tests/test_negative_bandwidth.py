import numpy as np
import pandas as pd
import pytest

from linearmodels.iv import IV2SLS, IVGMM
from linearmodels.panel import FamaMacBeth, PooledOLS


@pytest.fixture(scope="module")
def panel_data():
    rng = np.random.default_rng(12345)
    index = pd.MultiIndex.from_product(
        [np.arange(12), np.arange(8)], names=["entity", "time"]
    )
    x = pd.DataFrame(
        {
            "const": 1.0,
            "x1": rng.standard_normal(len(index)),
            "x2": rng.standard_normal(len(index)),
        },
        index=index,
    )
    y = pd.Series(
        x.to_numpy() @ np.array([1.0, 0.5, -0.25]) + rng.standard_normal(len(index)),
        index=index,
    )
    return y, x


@pytest.fixture(scope="module")
def iv_data():
    rng = np.random.default_rng(54321)
    nobs = 100
    exog = np.column_stack([np.ones(nobs), rng.standard_normal(nobs)])
    instruments = rng.standard_normal((nobs, 2))
    error = rng.standard_normal(nobs)
    endog = instruments @ np.array([0.8, -0.4]) + 0.5 * error
    dependent = exog @ np.array([1.0, 0.3]) + 0.7 * endog + error
    return dependent, exog, endog, instruments


def _driscoll_kraay(data, kernel, bandwidth):
    y, x = data
    return PooledOLS(y, x).fit(cov_type="kernel", kernel=kernel, bandwidth=bandwidth)


def _ac_covariance(data, kernel, bandwidth):
    y, x = data
    return PooledOLS(y, x).fit(cov_type="ac", kernel=kernel, bandwidth=bandwidth)


def _fama_macbeth(data, kernel, bandwidth):
    y, x = data
    return FamaMacBeth(y, x).fit(cov_type="kernel", kernel=kernel, bandwidth=bandwidth)


def _iv_kernel_covariance(data, kernel, bandwidth):
    return IV2SLS(*data).fit(
        cov_type="kernel", kernel=kernel, bandwidth=bandwidth, method="qr"
    )


def _ivgmm_kernel_weight(data, kernel, bandwidth):
    return IVGMM(*data, weight_type="kernel", kernel=kernel, bandwidth=bandwidth).fit()


def _ivgmm_kernel_covariance(data, kernel, bandwidth):
    return IVGMM(*data).fit(cov_type="kernel", kernel=kernel, bandwidth=bandwidth)


PANEL_ESTIMATORS = [
    _driscoll_kraay,
    _ac_covariance,
    _fama_macbeth,
]
IV_ESTIMATORS = [
    _iv_kernel_covariance,
    _ivgmm_kernel_weight,
    _ivgmm_kernel_covariance,
]


@pytest.mark.parametrize("kernel", ["bartlett", "qs"])
@pytest.mark.parametrize("estimator", PANEL_ESTIMATORS)
def test_panel_negative_bandwidth_raises(panel_data, estimator, kernel):
    with pytest.raises(ValueError, match=r"^bandwidth must be non-negative\.$"):
        estimator(panel_data, kernel, -3)


@pytest.mark.parametrize("kernel", ["bartlett", "qs"])
@pytest.mark.parametrize("estimator", IV_ESTIMATORS)
def test_iv_negative_bandwidth_raises(iv_data, estimator, kernel):
    with pytest.raises(ValueError, match=r"^bandwidth must be non-negative\.$"):
        estimator(iv_data, kernel, -3)


@pytest.mark.parametrize("kernel", ["bartlett", "qs"])
@pytest.mark.parametrize("estimator", PANEL_ESTIMATORS)
def test_panel_zero_bandwidth_works(panel_data, estimator, kernel):
    result = estimator(panel_data, kernel, 0)
    assert np.all(np.isfinite(result.std_errors))


@pytest.mark.parametrize("kernel", ["bartlett", "qs"])
@pytest.mark.parametrize("estimator", IV_ESTIMATORS)
def test_iv_zero_bandwidth_works(iv_data, estimator, kernel):
    result = estimator(iv_data, kernel, 0)
    assert np.all(np.isfinite(result.std_errors))
