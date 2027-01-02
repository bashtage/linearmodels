"""
Equal-weighted cosine (EWC) HAR covariance for FamaMacBeth (cov_type="ewc").

Verifies the covariance matrix, default and explicit bandwidth selection,
degrees of freedom (t_B and F(k, B - k + 1) inference), exact equivalence
with the standard debiased covariance at B = T - 1, validation errors,
and empirical size in short panels (issue #817).
"""

from contextlib import nullcontext

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from scipy import stats

from linearmodels.panel import FamaMacBeth
from linearmodels.panel.covariance import FamaMacBethEWCCovariance
from linearmodels.shared.exceptions import (
    InferenceUnavailableWarning,
    MissingValueWarning,
    UnknownOptionError,
)
from linearmodels.shared.hypotheses import InvalidTestStatistic


def make_panel(nentity=30, nperiod=12, nreg=2, seed=42):
    rg = np.random.default_rng(seed)
    index = pd.MultiIndex.from_product(
        [np.arange(nentity), np.arange(nperiod)], names=["id", "year"]
    )
    nobs = index.shape[0]
    cols = {"const": np.ones(nobs)}
    for idx in range(1, nreg + 1):
        cols[f"x{idx}"] = rg.standard_normal(nobs)
    x = pd.DataFrame(cols, index=index)
    # Persistent cross-sectional slopes so serial correlation is non-trivial
    slopes = np.cumsum(0.25 * rg.standard_normal((nperiod, nreg)), axis=0)
    period = index.codes[1]
    signal = np.zeros(nobs)
    for idx in range(nreg):
        signal += slopes[period, idx] * x[f"x{idx + 1}"].to_numpy()
    y = pd.Series(signal + rg.standard_normal(nobs), index=index, name="y")
    return y, x


def ewc_by_hand(estimates, bandwidth):
    """Exact EWC covariance of the mean of T cross-sectional estimates."""
    vals = np.asarray(estimates, dtype=float)
    vals = vals[np.all(np.isfinite(vals), axis=1)]
    nobs = vals.shape[0]
    dev = vals - vals.mean(axis=0, keepdims=True)
    t = np.arange(1, nobs + 1, dtype=float) - 0.5
    j = np.arange(1, bandwidth + 1, dtype=float)[:, None]
    basis = np.sqrt(2.0 / nobs) * np.cos(np.pi * j * t[None, :] / nobs)
    lam = basis @ dev
    return (lam.T @ lam) / (bandwidth * nobs)


@pytest.mark.parametrize("bandwidth", [1, 2, 4, 11])
@pytest.mark.parametrize("debiased", [True, False])
def test_ewc_matches_manual_formula(bandwidth, debiased):
    y, x = make_panel(nentity=30, nperiod=12, nreg=2, seed=7)
    res = FamaMacBeth(y, x).fit(cov_type="ewc", bandwidth=bandwidth, debiased=debiased)
    expected_cov = ewc_by_hand(res.all_params, bandwidth)
    assert_allclose(res.cov, expected_cov, rtol=1e-12, atol=1e-14)
    assert res.df_resid == bandwidth
    assert "Fama-MacBeth EWC Cov" in str(res.summary)
    tstats = res.params / res.std_errors
    if debiased:
        expected_pvals = 2 * stats.t.sf(np.abs(tstats), bandwidth)
        crit = stats.t.ppf(0.975, bandwidth)
    else:
        expected_pvals = 2 * stats.norm.sf(np.abs(tstats))
        crit = stats.norm.ppf(0.975)
    assert_allclose(res.pvalues, expected_pvals, rtol=1e-12)
    assert_allclose(res.conf_int()["upper"], res.params + crit * res.std_errors)


def test_ewc_at_max_bandwidth_equals_unadjusted_debiased():
    # With B = T - 1, the orthonormal DCT-II basis spans all zero-mean vectors,
    # so EWC equals the standard debiased Fama-MacBeth covariance and inference.
    y, x = make_panel(nentity=30, nperiod=10, nreg=3, seed=11)
    mod = FamaMacBeth(y, x)
    res_ewc = mod.fit(cov_type="ewc", bandwidth=9, debiased=True)
    res_std = mod.fit(cov_type="unadjusted", debiased=True)
    assert res_ewc.df_resid == res_std.df_resid == 9
    assert_allclose(res_ewc.cov, res_std.cov, rtol=1e-12, atol=1e-14)
    assert_allclose(res_ewc.std_errors, res_std.std_errors, rtol=1e-12)
    assert_allclose(res_ewc.tstats, res_std.tstats, rtol=1e-12)
    assert_allclose(res_ewc.pvalues, res_std.pvalues, rtol=1e-12)
    assert_allclose(res_ewc.conf_int(), res_std.conf_int(), rtol=1e-12)
    assert_allclose(
        res_ewc.f_statistic_robust.stat, res_std.f_statistic_robust.stat, rtol=1e-12
    )
    assert_allclose(
        res_ewc.f_statistic_robust.pval, res_std.f_statistic_robust.pval, rtol=1e-12
    )
    assert res_ewc.f_statistic_robust.dist_name == res_std.f_statistic_robust.dist_name


@pytest.mark.parametrize(
    ("nperiod", "nreg", "expected_b"),
    [
        (10, 1, 2),  # ceil(0.4 * 10^(2/3)) = 2 >= k=1
        (10, 3, 3),  # ceil(0.4 * 10^(2/3)) = 2, floored at k=3
        (40, 1, 5),  # ceil(0.4 * 40^(2/3)) = 5
        (40, 3, 5),  # ceil(0.4 * 40^(2/3)) = 5 >= k=3
        (4, 4, 3),  # capped at T - 1 = 3
    ],
)
def test_ewc_default_bandwidth_rule(nperiod, nreg, expected_b):
    y, x = make_panel(nentity=25, nperiod=nperiod, nreg=nreg, seed=13)
    warns = (
        pytest.warns(InferenceUnavailableWarning, match="cross-sectional regressions")
        if nperiod < nreg + 1
        else nullcontext()
    )
    with warns:
        res = FamaMacBeth(y, x).fit(cov_type="ewc")
    assert res.df_resid == expected_b
    assert_allclose(res.cov, ewc_by_hand(res.all_params, expected_b), rtol=1e-12)


@pytest.mark.parametrize("debiased", [True, False])
def test_ewc_f_statistic_robust(debiased):
    y, x = make_panel(nentity=30, nperiod=15, nreg=3, seed=19)
    bw = 5
    res = FamaMacBeth(y, x).fit(cov_type="ewc", bandwidth=bw, debiased=debiased)
    robust = res.f_statistic_robust
    beta = res.params.drop("const").to_numpy()
    sub_cov = res.cov.loc[["x1", "x2", "x3"], ["x1", "x2", "x3"]].to_numpy()
    wald = float(beta @ np.linalg.solve(sub_cov, beta))
    if debiased:
        expected_stat = ((bw - 3 + 1) / (3 * bw)) * wald
        expected_pval = stats.f.sf(expected_stat, 3, bw - 3 + 1)
        assert robust.dist_name == f"F(3,{bw - 2})"
    else:
        expected_stat = wald
        expected_pval = stats.chi2.sf(wald, 3)
        assert robust.dist_name == "chi2(3)"
    assert_allclose(robust.stat, expected_stat, rtol=1e-12)
    assert_allclose(robust.pval, expected_pval, rtol=1e-12)


def test_ewc_f_statistic_robust_single_param_matches_t_test():
    y, x = make_panel(nentity=30, nperiod=12, nreg=1, seed=23)
    res = FamaMacBeth(y, x).fit(cov_type="ewc", bandwidth=4, debiased=True)
    robust = res.f_statistic_robust
    assert robust.dist_name == "F(1,4)"
    assert_allclose(robust.stat, res.tstats["x1"] ** 2, rtol=1e-12)
    assert_allclose(robust.pval, res.pvalues["x1"], rtol=1e-12)


@pytest.mark.parametrize("debiased", [True, False])
def test_ewc_f_statistic_robust_invalid_when_bandwidth_below_k(debiased):
    y, x = make_panel(nentity=30, nperiod=12, nreg=3, seed=29)
    res = FamaMacBeth(y, x).fit(cov_type="ewc", bandwidth=2, debiased=debiased)
    robust = res.f_statistic_robust
    assert isinstance(robust, InvalidTestStatistic)
    assert np.isnan(robust.stat)
    assert np.isnan(robust.pval)
    assert "EWC bandwidth of at least the number of tested parameters" in str(robust)
    assert "bandwidth 2" in str(robust)
    summary = str(res.summary)
    assert "Fama-MacBeth EWC Cov" in summary
    assert "None" not in summary


@pytest.mark.parametrize("debiased", [True, False])
def test_ewc_wald_test(debiased):
    y, x = make_panel(nentity=30, nperiod=15, nreg=3, seed=31)
    bw = 5
    res = FamaMacBeth(y, x).fit(cov_type="ewc", bandwidth=bw, debiased=debiased)
    wald_test = res.wald_test(formula="x1 = 0, x2 - x3 = 0.1")
    restriction = np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -1.0]])
    diff = restriction @ res.params.to_numpy() - np.array([0.0, 0.1])
    rcov = restriction @ res.cov.to_numpy() @ restriction.T
    wald = float(diff @ np.linalg.solve(rcov, diff))
    if debiased:
        expected_stat = ((bw - 2 + 1) / (2 * bw)) * wald
        expected_pval = stats.f.sf(expected_stat, 2, bw - 2 + 1)
        assert wald_test.dist_name == f"F(2,{bw - 1})"
    else:
        expected_stat = wald
        expected_pval = stats.chi2.sf(wald, 2)
        assert wald_test.dist_name == "chi2(2)"
    assert_allclose(wald_test.stat, expected_stat, rtol=1e-10)
    assert_allclose(wald_test.pval, expected_pval, rtol=1e-10)
    same = res.wald_test(restriction, np.array([0.0, 0.1]))
    assert_allclose(same.stat, wald_test.stat, rtol=1e-12)
    assert same.dist_name == wald_test.dist_name


def test_ewc_wald_test_matches_f_statistic_robust():
    y, x = make_panel(nentity=30, nperiod=15, nreg=3, seed=37)
    res = FamaMacBeth(y, x).fit(cov_type="ewc", bandwidth=5)
    wald_test = res.wald_test(formula="x1 = x2 = x3 = 0")
    robust = res.f_statistic_robust
    assert wald_test.dist_name == robust.dist_name == "F(3,3)"
    assert_allclose(wald_test.stat, robust.stat, rtol=1e-10)
    assert_allclose(wald_test.pval, robust.pval, rtol=1e-10)
    # A single restriction is the squared t-test of the parameter
    single = res.wald_test(formula="x2 = 0")
    assert single.dist_name == "F(1,5)"
    assert_allclose(single.stat, res.tstats["x2"] ** 2, rtol=1e-10)
    assert_allclose(single.pval, res.pvalues["x2"], rtol=1e-10)


def test_ewc_wald_test_invalid_with_more_restrictions_than_bandwidth(monkeypatch):
    y, x = make_panel(nentity=30, nperiod=12, nreg=3, seed=41)
    res = FamaMacBeth(y, x).fit(cov_type="ewc", bandwidth=2)

    def singular_inv(a):
        # The covariance of 3 restrictions has rank 2. np.linalg.inv raises on
        # some platforms (e.g. macOS arm64) and returns huge values on others,
        # so make it always raise to check that it is not called
        raise np.linalg.LinAlgError("Singular matrix")  # pragma: no cover

    with monkeypatch.context() as m:
        m.setattr(np.linalg, "inv", singular_inv)
        wald_test = res.wald_test(formula="x1 = x2 = x3 = 0")
        restriction = np.eye(4)[1:]
        by_matrix = res.wald_test(restriction, np.zeros(3))
    for test in (wald_test, by_matrix):
        assert isinstance(test, InvalidTestStatistic)
        assert np.isnan(test.pval)
        assert "3 restrictions" in str(test)
        assert "2 cosine frequencies" in str(test)
    # Without debiased the chi2 test is still computed, as for other cov_types
    res = FamaMacBeth(y, x).fit(cov_type="ewc", bandwidth=3, debiased=False)
    assert res.wald_test(formula="x1 = x2 = x3 = 0").dist_name == "chi2(3)"


def test_wald_test_other_cov_types_use_chi2():
    y, x = make_panel(nentity=30, nperiod=12, nreg=2, seed=43)
    for cov_type in ("unadjusted", "robust", "kernel"):
        res = FamaMacBeth(y, x).fit(cov_type=cov_type)
        assert res.wald_test(formula="x1 = x2 = 0").dist_name == "chi2(2)"


def test_ewc_dropped_periods_uses_valid_period_count():
    y, x = make_panel(nentity=30, nperiod=10, nreg=2, seed=31)
    period = x.index.get_level_values(1)
    # Make 3 periods rank-deficient so only 7 valid cross-sections remain
    x.loc[np.isin(period, [2, 5, 8]), "x1"] = 1.0
    with pytest.warns(MissingValueWarning, match="3 of the cross-sectional"):
        mod = FamaMacBeth(y, x)
    # T_valid = 7 -> bandwidth=7 must fail, bandwidth=6 must succeed
    with pytest.raises(ValueError, match="must be below the number of time periods"):
        mod.fit(cov_type="ewc", bandwidth=7)
    res = mod.fit(cov_type="ewc", bandwidth=6)
    assert res.df_resid == 6
    assert_allclose(res.cov, ewc_by_hand(res.all_params, 6), rtol=1e-12)


def test_ewc_weighted_and_case_insensitive():
    y, x = make_panel(nentity=30, nperiod=10, nreg=2, seed=37)
    rg = np.random.default_rng(41)
    weights = pd.Series(rg.uniform(0.5, 2.0, size=y.shape[0]), index=y.index)
    res = FamaMacBeth(y, x, weights=weights).fit(cov_type="EWC", bandwidth=4.0)
    assert res.df_resid == 4
    assert_allclose(res.cov, ewc_by_hand(res.all_params, 4), rtol=1e-12)


@pytest.mark.parametrize(
    ("bandwidth", "exc_type", "match"),
    [
        (0, ValueError, "positive integer"),
        (-2, ValueError, "non-negative"),
        (2.5, ValueError, "positive integer"),
        (np.nan, ValueError, "finite"),
        (np.inf, ValueError, "finite"),
        (10, ValueError, "must be below the number of time periods"),
        (15, ValueError, "must be below the number of time periods"),
        (True, TypeError, "not bool"),
    ],
)
def test_ewc_invalid_bandwidth_raises(bandwidth, exc_type, match):
    y, x = make_panel(nentity=25, nperiod=10, nreg=1, seed=43)
    mod = FamaMacBeth(y, x)
    with pytest.raises(exc_type, match=match):
        mod.fit(cov_type="ewc", bandwidth=bandwidth)


def test_ewc_single_period_raises():
    y, x = make_panel(nentity=20, nperiod=1, nreg=1, seed=47)
    with pytest.warns(InferenceUnavailableWarning, match="cross-sectional regressions"):
        mod = FamaMacBeth(y, x)
    with pytest.raises(ValueError, match="at least 2 cross-sectional time periods"):
        mod.fit(cov_type="ewc", debiased=False)


def test_ewc_unknown_kernel_still_raises():
    y, x = make_panel(nentity=20, nperiod=8, nreg=1, seed=53)
    with pytest.raises(UnknownOptionError, match="Unknown kernel"):
        FamaMacBeth(y, x).fit(cov_type="ewc", kernel="not-a-kernel")


def test_ewc_direct_estimator_validation():
    y, x = make_panel(nentity=20, nperiod=8, nreg=1, seed=59)
    res = FamaMacBeth(y, x).fit(cov_type="ewc")
    wy = y.to_numpy()[:, None]
    wx = x.to_numpy()
    params = res.params.to_numpy()[:, None]
    with pytest.raises(ValueError, match="min_bandwidth must be a positive integer"):
        FamaMacBethEWCCovariance(wy, wx, params, res.all_params, min_bandwidth=0)
    with pytest.raises(TypeError, match="min_bandwidth must be a positive integer"):
        FamaMacBethEWCCovariance(wy, wx, params, res.all_params, min_bandwidth=True)
    cov = FamaMacBethEWCCovariance(wy, wx, params, res.all_params, bandwidth=3)
    assert cov.bandwidth == 3
    assert cov.all_params.equals(res.all_params)


@pytest.mark.parametrize(("nperiod", "nreg"), [(10, 1), (10, 3), (40, 3)])
def test_ewc_size_in_short_panels(nperiod, nreg):
    # Regression test for issue #817: with independent normal cross-sectional
    # estimates under the null, EWC t-tests and robust F-tests have exact 5%
    # size even in short panels (whereas cov_type="kernel" over-rejects).
    rg = np.random.default_rng(817 + 100 * nperiod + nreg)
    reps = 1000
    t_rejections = 0
    f_rejections = 0
    for _ in range(reps):
        all_params = pd.DataFrame(
            rg.standard_normal((nperiod, nreg + 1)),
            columns=["const", *(f"x{i}" for i in range(1, nreg + 1))],
        )
        mean = all_params.mean(axis=0).to_numpy()
        bw = min(max(int(np.ceil(0.4 * nperiod ** (2.0 / 3.0))), nreg), nperiod - 1)
        cov = ewc_by_hand(all_params, bw)
        tstat = abs(mean[1]) / np.sqrt(cov[1, 1])
        t_rejections += 2 * stats.t.sf(tstat, bw) < 0.05
        sub_mean = mean[1:]
        sub_cov = cov[1:, 1:]
        wald = float(sub_mean @ np.linalg.solve(sub_cov, sub_mean))
        fstat = ((bw - nreg + 1) / (nreg * bw)) * wald
        f_rejections += stats.f.sf(fstat, nreg, bw - nreg + 1) < 0.05
    se = np.sqrt(0.05 * 0.95 / reps)
    assert abs(t_rejections / reps - 0.05) < 5 * se
    assert abs(f_rejections / reps - 0.05) < 5 * se


def test_ewc_issue_817_end_to_end_size():
    # End-to-end check on FamaMacBeth.fit(cov_type="ewc") matching the
    # reproduction in issue #817 (T = 10, n = 100).
    rg = np.random.default_rng(0)
    nentity, nperiod, reps = 50, 10, 400
    idx = pd.MultiIndex.from_product([range(nentity), range(nperiod)])
    rejections = 0
    for _ in range(reps):
        data = pd.DataFrame(
            {
                "y": rg.standard_normal(nentity * nperiod),
                "x": rg.standard_normal(nentity * nperiod),
                "const": 1.0,
            },
            index=idx,
        )
        res = FamaMacBeth(data.y, data[["const", "x"]]).fit(cov_type="ewc")
        rejections += res.pvalues["x"] < 0.05
    se = np.sqrt(0.05 * 0.95 / reps)
    assert abs(rejections / reps - 0.05) < 5 * se
