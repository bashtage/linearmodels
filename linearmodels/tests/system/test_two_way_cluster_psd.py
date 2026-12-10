"""
The two-way clustered covariance of SUR and IV3SLS is not always positive semi-definite.

Fitting warns once if it is not, naming the parameters whose variances are
negative. fix_psd=True sets its negative eigenvalues to zero, as in Cameron,
Gelbach and Miller (2011), and the warning then says so.
"""

import warnings

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from linearmodels.shared.covariance import clip_negative_eigenvalues
from linearmodels.shared.exceptions import NegativeVarianceWarning
from linearmodels.system import IV3SLS, SUR

NOT_PSD = "not positive semi-definite"
# The warning of fix_psd=True
CLIPPED = "was not positive semi-definite"


def system_data(seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    nobs = 40
    data = pd.DataFrame(
        rng.standard_normal((nobs, 6)), columns=["y1", "y2", "x1", "x2", "z1", "z2"]
    )
    data["const"] = 1.0
    clusters = pd.DataFrame(
        {"c1": rng.integers(0, 4, nobs), "c2": rng.integers(0, 4, nobs)}
    )
    return data, clusters


def sur_equations(data: pd.DataFrame) -> dict:
    return {
        "a": {"dependent": data.y1, "exog": data[["const", "x1"]]},
        "b": {"dependent": data.y2, "exog": data[["const", "x2"]]},
    }


def iv3sls_equations(data: pd.DataFrame) -> dict:
    return {
        "a": {
            "dependent": data.y1,
            "exog": data[["const"]],
            "endog": data[["x1"]],
            "instruments": data[["z1", "z2"]],
        },
        "b": {"dependent": data.y2, "exog": data[["const", "x2"]]},
    }


def two_way_by_hand(data: pd.DataFrame, clusters: pd.DataFrame) -> np.ndarray:
    """(X'X)^-1 (S_1 + S_2 - S_12) (X'X)^-1 of SUR estimated by OLS."""
    blocks = [data[["const", "x1"]].to_numpy(), data[["const", "x2"]].to_numpy()]
    scores = []
    for x, y in zip(blocks, [data.y1.to_numpy(), data.y2.to_numpy()], strict=True):
        eps = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
        scores.append(x * eps[:, None])
    scores = pd.DataFrame(np.hstack(scores))
    xpx = np.zeros((4, 4))
    xpx[:2, :2] = blocks[0].T @ blocks[0]
    xpx[2:, 2:] = blocks[1].T @ blocks[1]
    xpxi = np.linalg.inv(xpx)

    def meat(keys: list[str]) -> np.ndarray:
        sums = np.asarray(scores.groupby([clusters[key] for key in keys]).sum())
        return sums.T @ sums

    return xpxi @ (meat(["c1"]) + meat(["c2"]) - meat(["c1", "c2"])) @ xpxi


def test_not_psd_warns():
    # Not positive semi-definite, but every variance is positive
    data, clusters = system_data(2)
    mod = SUR(sur_equations(data))
    with pytest.warns(NegativeVarianceWarning, match=NOT_PSD) as record:
        res = mod.fit(cov_type="clustered", clusters=clusters, method="ols")
    assert len(record) == 1
    assert "fix_psd=True" in str(record[0].message)
    assert "linear combination" in str(record[0].message)
    # Reported to the caller of fit
    assert record[0].filename == __file__
    expected = two_way_by_hand(data, clusters)
    # The covariance is not changed by default
    assert_allclose(res.cov, expected, rtol=1e-10)
    assert np.all(np.diag(expected) > 0)
    assert np.linalg.eigvalsh(expected)[0] < 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.all(np.isfinite(res.std_errors))


def test_negative_variance_warns():
    data, clusters = system_data(1)
    mod = SUR(sur_equations(data))
    with pytest.warns(NegativeVarianceWarning, match=NOT_PSD) as record:
        res = mod.fit(cov_type="clustered", clusters=clusters, method="gls")
    negative = res.cov.index[np.diag(res.cov) < 0]
    assert len(negative) > 0
    # One warning names the parameters, reported to the caller of fit
    assert len(record) == 1
    assert record[0].filename == __file__
    assert "is negative" in str(record[0].message) or "are negative" in str(
        record[0].message
    )
    assert all(str(name) in str(record[0].message) for name in negative)
    # No other warning, and not NumPy's from np.sqrt
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        std_errors = res.std_errors
        eq = res.equations[str(negative[0]).split("_")[0]]
        assert eq.std_errors.isna().any()
    assert std_errors[negative].isna().all()
    assert np.all(np.isfinite(std_errors.drop(negative)))


@pytest.mark.parametrize(
    ("model", "equations", "seed", "method"),
    [
        (SUR, sur_equations, 2, "ols"),
        (SUR, sur_equations, 1, "gls"),
        (IV3SLS, iv3sls_equations, 1, None),
    ],
)
def test_fix_psd(model, equations, seed, method):
    data, clusters = system_data(seed)
    mod = model(equations(data))
    config = {"cov_type": "clustered", "clusters": clusters, "method": method}
    with pytest.warns(NegativeVarianceWarning, match=NOT_PSD):
        expected = mod.fit(**config)
    with pytest.warns(NegativeVarianceWarning, match=CLIPPED) as record:
        res = mod.fit(fix_psd=True, **config)
    assert len(record) == 1
    assert record[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        std_errors = res.std_errors
        pvalues = res.pvalues
    assert_allclose(res.cov, clip_negative_eigenvalues(np.asarray(expected.cov)))
    eigenvalues = np.linalg.eigvalsh(res.cov)
    assert eigenvalues[0] >= -1e-12 * eigenvalues[-1]
    assert np.all(np.isfinite(std_errors))
    assert np.all(np.isfinite(pvalues))
    assert_allclose(res.params, expected.params, rtol=1e-12)
    assert res.cov_config["fix_psd"] is True
    assert expected.cov_config["fix_psd"] is False
    # The cov_config of the results can be passed to fit again
    with pytest.warns(NegativeVarianceWarning, match=CLIPPED):
        again = mod.fit(cov_type="clustered", method=method, **res.cov_config)
    assert_allclose(again.cov, res.cov, rtol=1e-12)


def test_psd_unchanged():
    data, clusters = system_data(15)
    mod = SUR(sur_equations(data))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        expected = mod.fit(cov_type="clustered", clusters=clusters, method="ols")
    assert np.linalg.eigvalsh(expected.cov)[0] > 0
    res = mod.fit(cov_type="clustered", clusters=clusters, method="ols", fix_psd=True)
    assert_allclose(res.cov, expected.cov, rtol=1e-12)


def test_one_way_unchanged():
    data, clusters = system_data(2)
    mod = SUR(sur_equations(data))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        expected = mod.fit(cov_type="clustered", clusters=clusters.c1, method="ols")
        res = mod.fit(
            cov_type="clustered", clusters=clusters.c1, method="ols", fix_psd=True
        )
    assert_allclose(res.cov, expected.cov, rtol=1e-12)


def test_fix_psd_not_bool():
    data, clusters = system_data(2)
    with pytest.raises(TypeError, match="fix_psd must be a bool"):
        SUR(sur_equations(data)).fit(cov_type="clustered", clusters=clusters, fix_psd=1)


def test_fix_psd_not_accepted():
    data, _ = system_data(2)
    with pytest.raises(ValueError, match="'fix_psd' is not accepted"):
        SUR(sur_equations(data)).fit(cov_type="robust", fix_psd=True)
