"""
The two-way clustered covariance of the IV models is not always positive semi-definite.

IV2SLS, IVLIML and AbsorbingLS use the two-way clustered covariance of
linearmodels.iv.covariance, which can have a negative eigenvalue, and a negative
variance, in small samples. Fitting then issues one NegativeVarianceWarning that
names fix_psd and the parameters whose variances are negative. fix_psd=True sets
the negative eigenvalues of the covariance to zero, as in Cameron, Gelbach and
Miller (2011), and the warning then says so.
"""

import warnings

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from linearmodels.iv import IV2SLS, IVLIML, AbsorbingLS
from linearmodels.shared.exceptions import NegativeVarianceWarning

NOT_PSD = "not positive semi-definite"
# The warning of fix_psd=True
CLIPPED = "was not positive semi-definite"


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
    with pytest.warns(NegativeVarianceWarning, match=NOT_PSD) as record:
        res = IV2SLS(dependent, exog, None, None).fit(
            cov_type="clustered", clusters=clusters, method="qr"
        )
    # One warning names the parameter and fix_psd
    assert len(record) == 1
    message = str(record[0].message)
    assert "variance of x is negative" in message
    assert "fix_psd=True" in message
    # Reported to the caller of fit
    assert record[0].filename == __file__
    expected = two_way_by_hand(dependent, exog, clusters)
    assert expected[1, 1] < 0
    # The covariance is not changed by default
    assert_allclose(res.cov, expected, rtol=1e-10)
    # No other warning, and not NumPy's from np.sqrt
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        std_errors = res.std_errors
    assert np.isnan(std_errors["x"])
    assert np.isfinite(std_errors["const"])


def test_not_psd_warns():
    # Not positive semi-definite, but every variance is positive
    rng = np.random.default_rng(7)
    nobs = 60
    exog = pd.DataFrame({"const": 1.0, "x": rng.standard_normal(nobs)})
    dependent = pd.Series(rng.standard_normal(nobs), name="y")
    clusters = pd.DataFrame(
        {"a": rng.integers(0, 4, nobs), "b": rng.integers(0, 4, nobs)}
    )
    with pytest.warns(NegativeVarianceWarning, match=NOT_PSD) as record:
        res = IV2SLS(dependent, exog, None, None).fit(
            cov_type="clustered", clusters=clusters, method="qr"
        )
    assert len(record) == 1
    assert record[0].filename == __file__
    assert "linear combination" in str(record[0].message)
    expected = two_way_by_hand(dependent, exog, clusters)
    assert_allclose(res.cov, expected, rtol=1e-10)
    assert np.all(np.diag(expected) > 0)
    assert np.linalg.eigvalsh(expected)[0] < 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.all(np.isfinite(res.std_errors))


def first_stage_data():
    """Data whose two-way clustered first-stage covariance is not PSD."""
    rng = np.random.default_rng(168)
    nobs = 80
    z = rng.standard_normal((nobs, 2))
    v = rng.standard_normal(nobs)
    endog = pd.Series(z @ [0.3, 0.15] + v, name="e")
    exog = pd.DataFrame({"const": 1.0, "w": rng.standard_normal(nobs)})
    dep = exog.w * 0.5 + 0.5 * endog + 0.5 * v + rng.standard_normal(nobs)
    clusters = pd.DataFrame(
        {"a": rng.integers(0, 5, nobs), "b": rng.integers(0, 5, nobs)}
    )
    return dep, exog, endog, z, clusters


def test_first_stage_fix_psd():
    # The covariance of the instruments in the first stage is singular after its
    # negative eigenvalues are set to zero
    dep, exog, endog, z, clusters = first_stage_data()
    instr = pd.DataFrame(z, columns=["z1", "z2"])
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        res = IV2SLS(dep, exog, endog, instr).fit(
            cov_type="clustered", clusters=clusters, method="qr", fix_psd=True
        )
        first_stage = res.first_stage
        cov = np.asarray(first_stage.individual["e"].cov)[-2:, -2:]
        diagnostics = first_stage.diagnostics
        summary = str(first_stage)
    # The first-stage regressions of fix_psd=True say that they set eigenvalues to
    # zero
    assert record
    assert all(w.category is NegativeVarianceWarning for w in record)
    assert all(CLIPPED in str(w.message) for w in record)
    singular_values = np.linalg.svd(cov, compute_uv=False)
    assert singular_values[1] < 1e-10 * singular_values[0]
    assert np.isnan(diagnostics.loc["e", "f.stat"])
    assert np.isnan(diagnostics.loc["e", "f.pval"])
    assert "First Stage Estimation Results" in summary


@pytest.mark.parametrize("two_way", [False, True])
def test_first_stage_f_stat_does_not_depend_on_units(two_way):
    # The covariance of the instrument coefficients is not singular. It is positive
    # definite with robust standard errors, and negative definite with two-way
    # clustered ones whose negative eigenvalues are kept. Measuring z2 in units 1e5
    # times smaller makes some of its eigenvalues about 1e10 times smaller
    dep, exog, endog, z, clusters = first_stage_data()
    config = {"cov_type": "robust"}
    if two_way:
        config = {"cov_type": "clustered", "clusters": clusters}
    stats = []
    for scale in (1.0, 1e5):
        instr = pd.DataFrame(z * [1.0, scale], columns=["z1", "z2"])
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            res = IV2SLS(dep, exog, endog, instr).fit(method="qr", **config)
            stats.append(res.first_stage.diagnostics.loc["e", "f.stat"])
        assert bool(record) == two_way
        assert all(w.category is NegativeVarianceWarning for w in record)
    assert np.isfinite(stats[0])
    assert_allclose(stats[1], stats[0], rtol=1e-6)


@pytest.mark.parametrize("method", ["pinv", "qr"])
@pytest.mark.parametrize("model", [IV2SLS, IVLIML])
def test_fix_psd(iv_data, model, method):
    mod = model(iv_data.y, iv_data[["const", "w"]], iv_data.x, iv_data[["z1", "z2"]])
    config = {"cov_type": "clustered", "clusters": iv_data[["a", "b"]]}
    with pytest.warns(NegativeVarianceWarning, match="variance of w is negative"):
        expected = mod.fit(method=method, **config)
    assert np.isnan(expected.std_errors["w"])
    with pytest.warns(NegativeVarianceWarning, match=CLIPPED) as record:
        res = mod.fit(method=method, fix_psd=True, **config)
    assert len(record) == 1
    assert "variance of w was negative" in str(record[0].message)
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
    with pytest.warns(
        NegativeVarianceWarning, match="variance of w is negative"
    ) as record:
        expected = mod.fit(**config)
    # Reported to the caller of fit
    assert record[0].filename == __file__
    assert np.isnan(expected.std_errors["w"])
    with pytest.warns(NegativeVarianceWarning, match=CLIPPED) as record:
        res = mod.fit(fix_psd=True, **config)
    assert record[0].filename == __file__
    assert_allclose(res.cov, clip(expected.cov), rtol=1e-10)
    assert np.all(np.isfinite(res.std_errors))


def test_fix_psd_cov_config_refit(iv_data):
    # The cov_config of the results can be passed to fit again
    mod = IV2SLS(iv_data.y, iv_data[["const", "w"]], iv_data.x, iv_data[["z1", "z2"]])
    with pytest.warns(NegativeVarianceWarning, match=CLIPPED):
        res = mod.fit(
            cov_type="clustered",
            clusters=iv_data[["a", "b"]],
            fix_psd=True,
            method="qr",
        )
    with pytest.warns(NegativeVarianceWarning, match=CLIPPED):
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
