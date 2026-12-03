"""
The two-way clustered covariance of the IV models is not always positive semi-definite.

IV2SLS, IVLIML and AbsorbingLS use the two-way clustered covariance of
linearmodels.iv.covariance, which can have a negative variance in small samples.
The results then issue a NegativeVarianceWarning that names the parameters, and
fix_psd=True sets the negative eigenvalues of the covariance to zero, as in
Cameron, Gelbach and Miller (2011).
"""

import warnings

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from linearmodels.iv import IV2SLS, IVLIML, AbsorbingLS
from linearmodels.shared.exceptions import NegativeVarianceWarning


def clip(cov):
    """Set the negative eigenvalues of a symmetric matrix to zero."""
    values, vectors = np.linalg.eigh(np.asarray(cov))
    return (vectors * np.maximum(values, 0.0)) @ vectors.T


def two_way_by_hand(y, x, clusters):
    """(X'X)^-1 (S_a + S_b - S_ab) (X'X)^-1 of OLS, without a small-sample scale."""
    xa = np.asarray(x)
    xpxi = np.linalg.inv(xa.T @ xa)
    eps = np.asarray(y) - xa @ (xpxi @ xa.T @ np.asarray(y))
    scores = pd.DataFrame(xa * eps[:, None])

    def meat(keys):
        sums = np.asarray(scores.groupby([clusters[key] for key in keys]).sum())
        return sums.T @ sums

    return xpxi @ (meat(["a"]) + meat(["b"]) - meat(["a", "b"])) @ xpxi


@pytest.fixture(scope="module")
def ols_data():
    # The example of #831: the variance of x is negative
    rng = np.random.default_rng(0)
    nobs = 60
    exog = pd.DataFrame({"const": 1.0, "x": rng.standard_normal(nobs)})
    dependent = pd.Series(rng.standard_normal(nobs), name="y")
    clusters = pd.DataFrame(
        {"a": rng.integers(0, 4, nobs), "b": rng.integers(0, 4, nobs)}
    )
    return dependent, exog, clusters


@pytest.fixture(scope="module")
def iv_data():
    # The variance of w is negative in IV2SLS, IVLIML and AbsorbingLS
    rng = np.random.default_rng(4)
    nobs = 60
    z = rng.standard_normal((nobs, 2))
    v = rng.standard_normal(nobs)
    return pd.DataFrame(
        {
            "y": rng.standard_normal(nobs) + 0.5 * v,
            "const": 1.0,
            "w": rng.standard_normal(nobs),
            "x": z @ [1.0, 0.5] + v,
            "z1": z[:, 0],
            "z2": z[:, 1],
            "a": rng.integers(0, 4, nobs),
            "b": rng.integers(0, 4, nobs),
            "g": pd.Categorical(rng.integers(0, 5, nobs)),
        }
    )


def test_negative_variance_warns(ols_data):
    dependent, exog, clusters = ols_data
    res = IV2SLS(dependent, exog, None, None).fit(
        cov_type="clustered", clusters=clusters, method="qr"
    )
    expected = two_way_by_hand(dependent, exog, clusters)
    assert expected[1, 1] < 0
    # The covariance is not changed by default
    assert_allclose(res.cov, expected, rtol=1e-10)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        std_errors = res.std_errors
    # Only the warning that names the parameter, not NumPy's from np.sqrt
    assert len(record) == 1
    assert record[0].category is NegativeVarianceWarning
    message = str(record[0].message)
    assert "variance of x is negative" in message
    assert "fix_psd=True" in message
    assert np.isnan(std_errors["x"])
    assert np.isfinite(std_errors["const"])


@pytest.mark.parametrize("method", ["pinv", "qr"])
@pytest.mark.parametrize("model", [IV2SLS, IVLIML])
def test_fix_psd(iv_data, model, method):
    mod = model(iv_data.y, iv_data[["const", "w"]], iv_data.x, iv_data[["z1", "z2"]])
    config = {"cov_type": "clustered", "clusters": iv_data[["a", "b"]]}
    expected = mod.fit(method=method, **config)
    with pytest.warns(NegativeVarianceWarning, match="variance of w is negative"):
        assert np.isnan(expected.std_errors["w"])
    res = mod.fit(method=method, fix_psd=True, **config)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        std_errors = res.std_errors
        pvalues = res.pvalues
    assert_allclose(res.cov, clip(expected.cov), rtol=1e-10)
    eigenvalues = np.linalg.eigvalsh(res.cov)
    assert eigenvalues[0] >= -1e-12 * eigenvalues[-1]
    assert np.all(np.isfinite(std_errors))
    assert np.all(np.isfinite(pvalues))
    assert_allclose(res.params, expected.params, rtol=1e-12)
    assert res.cov_config["fix_psd"] is True
    assert expected.cov_config["fix_psd"] is False


def test_fix_psd_absorbing(iv_data):
    mod = AbsorbingLS(iv_data.y, iv_data[["const", "w", "x"]], absorb=iv_data[["g"]])
    config = {"cov_type": "clustered", "clusters": iv_data[["a", "b"]]}
    expected = mod.fit(**config)
    with pytest.warns(NegativeVarianceWarning, match="variance of w is negative"):
        assert np.isnan(expected.std_errors["w"])
    res = mod.fit(fix_psd=True, **config)
    assert_allclose(res.cov, clip(expected.cov), rtol=1e-10)
    assert np.all(np.isfinite(res.std_errors))


def test_fix_psd_cov_config_refit(iv_data):
    # The cov_config of the results can be passed to fit again
    mod = IV2SLS(iv_data.y, iv_data[["const", "w"]], iv_data.x, iv_data[["z1", "z2"]])
    res = mod.fit(
        cov_type="clustered", clusters=iv_data[["a", "b"]], fix_psd=True, method="qr"
    )
    again = mod.fit(cov_type="clustered", method="qr", **res.cov_config)
    assert_allclose(again.cov, res.cov, rtol=1e-12)


def test_fix_psd_one_way_unchanged(ols_data):
    dependent, exog, clusters = ols_data
    mod = IV2SLS(dependent, exog, None, None)
    expected = mod.fit(cov_type="clustered", clusters=clusters.a, method="qr")
    res = mod.fit(cov_type="clustered", clusters=clusters.a, fix_psd=True, method="qr")
    assert_allclose(res.cov, expected.cov, rtol=1e-12)


def test_fix_psd_definite_unchanged():
    rng = np.random.default_rng(1)
    nobs = 500
    exog = pd.DataFrame({"const": 1.0, "x": rng.standard_normal(nobs)})
    dependent = pd.Series(rng.standard_normal(nobs), name="y")
    clusters = pd.DataFrame(
        {"a": rng.integers(0, 20, nobs), "b": rng.integers(0, 20, nobs)}
    )
    mod = IV2SLS(dependent, exog, None, None)
    expected = mod.fit(cov_type="clustered", clusters=clusters, method="qr")
    assert np.linalg.eigvalsh(expected.cov)[0] > 0
    res = mod.fit(cov_type="clustered", clusters=clusters, fix_psd=True, method="qr")
    assert_allclose(res.cov, expected.cov, rtol=1e-12)


def test_fix_psd_not_bool(ols_data):
    dependent, exog, clusters = ols_data
    with pytest.raises(TypeError, match="fix_psd"):
        IV2SLS(dependent, exog, None, None).fit(
            cov_type="clustered", clusters=clusters, fix_psd=1, method="qr"
        )


def test_fix_psd_not_accepted(ols_data):
    dependent, exog, _ = ols_data
    with pytest.raises(ValueError, match="'fix_psd' is not accepted"):
        IV2SLS(dependent, exog, None, None).fit(
            cov_type="robust", fix_psd=True, method="qr"
        )
