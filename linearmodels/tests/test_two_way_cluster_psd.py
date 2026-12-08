"""
The two-way clustered covariance with negative eigenvalues

The two-way clustered covariance sums the covariances clustered by each variable and
subtracts the one clustered by their intersection, which is not guaranteed to be
positive semi-definite. In small samples a variance could be negative, and its standard
error NaN with only a RuntimeWarning from NumPy. The negative eigenvalues are now
replaced with zero, as Cameron, Gelbach and Miller (2011) suggest, with a
TwoWayClusterWarning. two_way_psd=False keeps the raw covariance, with a warning. The
examples are those of GH 831.
"""

import warnings

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from linearmodels.iv import IV2SLS, IVLIML, AbsorbingLS
from linearmodels.panel import PanelOLS, PooledOLS
from linearmodels.shared.covariance import clip_negative_eigenvalues
from linearmodels.shared.exceptions import TwoWayClusterWarning
from linearmodels.system import SUR


def panel_data():
    rng = np.random.default_rng(4)
    idx = pd.MultiIndex.from_product([range(6), range(5)], names=["entity", "time"])
    data = pd.DataFrame(
        {"x": rng.standard_normal(30), "y": rng.standard_normal(30)}, index=idx
    )
    data["const"] = 1.0
    return data


def iv_data():
    rng = np.random.default_rng(0)
    n = 60
    x = pd.DataFrame({"const": 1.0, "x": rng.standard_normal(n)})
    y = pd.Series(rng.standard_normal(n), name="y")
    clusters = pd.DataFrame({"a": rng.integers(0, 4, n), "b": rng.integers(0, 4, n)})
    return y, x, clusters


def is_psd(cov):
    vals = np.linalg.eigvalsh(np.asarray(cov))
    return vals.min() >= -1e-12 * np.abs(vals).max()


def fit_pooled(**cov_config):
    """Fit and compute the covariance, which the panel results compute when used"""
    data = panel_data()
    res = PooledOLS(data.y, data[["const", "x"]]).fit(
        cov_type="clustered", cluster_entity=True, cluster_time=True, **cov_config
    )
    assert res.cov.shape == (2, 2)
    return res


def test_an_indefinite_matrix_has_its_negative_eigenvalues_replaced_with_zero():
    vecs = np.linalg.qr(np.random.default_rng(0).standard_normal((3, 3)))[0]
    cov = vecs @ np.diag([2.0, 1.0, -0.5]) @ vecs.T
    with pytest.warns(TwoWayClusterWarning, match="1 negative eigenvalue"):
        clipped = clip_negative_eigenvalues(cov)
    assert_allclose(clipped, vecs @ np.diag([2.0, 1.0, 0.0]) @ vecs.T, atol=1e-14)
    assert_allclose(clipped, clipped.T)


def test_an_indefinite_matrix_is_kept_with_a_warning_when_not_clipped():
    cov = np.array([[1.0, 2.0], [2.0, 1.0]])
    with pytest.warns(TwoWayClusterWarning, match="not positive semi-definite"):
        out = clip_negative_eigenvalues(cov, clip=False)
    assert out is cov


def test_a_positive_semi_definite_matrix_is_returned_unchanged_without_a_warning():
    rounding = np.array([[1.0, 1.0], [1.0, 1.0 + 1e-17]])  # singular to rounding
    for cov in (np.eye(2), np.array([[4.0, 2.0], [2.0, 1.0]]), rounding):
        with warnings.catch_warnings():
            warnings.simplefilter("error", TwoWayClusterWarning)
            assert clip_negative_eigenvalues(cov) is cov


def test_panel_standard_errors_are_finite_by_default():
    with pytest.warns(TwoWayClusterWarning, match="replaced with zero"):
        res = fit_pooled()
    assert is_psd(res.cov)
    assert np.all(np.isfinite(res.std_errors))
    assert res.std_errors.iloc[0] > 0


def test_panel_covariance_is_kept_with_a_warning_when_two_way_psd_is_false():
    with pytest.warns(TwoWayClusterWarning, match="not positive semi-definite"):
        res = fit_pooled(two_way_psd=False)
    with pytest.warns(RuntimeWarning):
        se = res.std_errors
    assert_allclose(np.diag(res.cov), [-0.005252893, 0.019528981], rtol=1e-6)
    assert np.isnan(se.iloc[0])


def test_the_clipped_panel_covariance_keeps_the_positive_part():
    with pytest.warns(TwoWayClusterWarning):
        raw = np.asarray(fit_pooled(two_way_psd=False).cov)
    with pytest.warns(TwoWayClusterWarning):
        clipped = np.asarray(fit_pooled().cov)
    vals, vecs = np.linalg.eigh(raw)
    assert_allclose(clipped, (vecs * np.maximum(vals, 0)) @ vecs.T, atol=1e-14)


def test_panel_ols_two_way_clusters_by_variables_are_clipped():
    data = panel_data()
    clusters = pd.DataFrame(
        {"a": data.index.codes[0], "b": data.index.codes[1]}, index=data.index
    )
    res = PanelOLS(data.y, data[["const", "x"]]).fit(
        cov_type="clustered", clusters=clusters
    )
    with pytest.warns(TwoWayClusterWarning):
        cov = res.cov
    assert is_psd(cov)


@pytest.mark.parametrize("model", [IV2SLS, IVLIML])
def test_iv_covariance_is_clipped_and_does_not_depend_on_the_method(model):
    y, x, clusters = iv_data()
    covs = []
    for method in ("pinv", "qr"):
        with pytest.warns(TwoWayClusterWarning):
            res = model(y, x, None, None).fit(
                cov_type="clustered", clusters=clusters, method=method
            )
        assert is_psd(res.cov)
        assert np.all(np.isfinite(res.std_errors))
        covs.append(np.asarray(res.cov))
    assert_allclose(covs[0], covs[1], rtol=1e-8, atol=1e-14)


def test_iv_covariance_is_kept_with_a_warning_when_two_way_psd_is_false():
    y, x, clusters = iv_data()
    with pytest.warns(TwoWayClusterWarning, match="not positive semi-definite"):
        res = IV2SLS(y, x, None, None).fit(
            cov_type="clustered", clusters=clusters, method="qr", two_way_psd=False
        )
    cov = np.asarray(res.cov)
    assert_allclose(np.diag(cov), [0.010762, -0.009696], atol=2e-6)
    assert res.cov_config["two_way_psd"] is False


def test_absorbing_ls_covariance_is_clipped():
    y, x, clusters = iv_data()
    absorb = pd.DataFrame({"g": pd.Categorical(np.arange(y.shape[0]) % 3)})
    with pytest.warns(TwoWayClusterWarning):
        res = AbsorbingLS(y, x[["x"]], absorb=absorb).fit(
            cov_type="clustered", clusters=clusters
        )
    assert is_psd(res.cov)
    assert np.all(np.isfinite(res.std_errors))


def test_system_covariance_is_clipped_unless_two_way_psd_is_false():
    y, x, clusters = iv_data()
    y2 = pd.Series(np.random.default_rng(1).standard_normal(y.shape[0]))
    equations = {
        "e1": {"dependent": y, "exog": x},
        "e2": {"dependent": y2, "exog": x},
    }
    with pytest.warns(TwoWayClusterWarning, match="replaced with zero"):
        res = SUR(equations).fit(cov_type="clustered", clusters=clusters)
    assert is_psd(res.cov)
    assert res.cov_config["two_way_psd"] is True
    with pytest.warns(TwoWayClusterWarning, match="not positive semi-definite"):
        raw = SUR(equations).fit(
            cov_type="clustered", clusters=clusters, two_way_psd=False
        )
    assert np.linalg.eigvalsh(np.asarray(raw.cov)).min() < 0


def test_one_way_clustering_is_unaffected():
    data = panel_data()
    y, x, clusters = iv_data()
    with warnings.catch_warnings():
        warnings.simplefilter("error", TwoWayClusterWarning)
        for psd in (False, True):
            res = PooledOLS(data.y, data[["const", "x"]]).fit(
                cov_type="clustered", cluster_entity=True, two_way_psd=psd
            )
            iv = IV2SLS(y, x, None, None).fit(
                cov_type="clustered", clusters=clusters.a, method="qr", two_way_psd=psd
            )
            if not psd:
                first, first_iv = res.cov, iv.cov
    assert_allclose(res.cov, first)
    assert_allclose(iv.cov, first_iv)
