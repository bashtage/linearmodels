import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from scipy import stats

from linearmodels.iv import IV2SLS, IVGMM, IVJIVE, IVLIML
from linearmodels.iv.results import IVResults
from linearmodels.shared.exceptions import MissingValueWarning
from linearmodels.shared.hypotheses import InvalidTestStatistic, WaldTestStatistic


def generate_data(nobs=400, nendog=1, *, seed=372):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(nobs)
    z = rng.standard_normal((nobs, 2))
    errors = rng.standard_normal((nobs, 2))
    endog = 0.8 * z[:, [0]] + 0.5 * z[:, [1]] + errors[:, [0]]
    if nendog == 2:
        endog = np.c_[
            endog,
            -0.4 * z[:, [0]] + 0.9 * z[:, [1]] + errors[:, [1]],
        ]
    beta = np.arange(1.0, nendog + 1.0)
    y = 0.5 + 0.3 * x + endog @ beta + errors[:, 1]
    exog = pd.DataFrame({"const": np.ones(nobs), "x": x})
    endog = pd.DataFrame(endog, columns=[f"e{i + 1}" for i in range(nendog)])
    instr = pd.DataFrame(z, columns=["z1", "z2"])
    return y, exog, endog, instr, beta


def fit_model(*, debiased=False, method="pinv"):
    y, exog, endog, instr, _ = generate_data()
    return IV2SLS(y, exog, endog, instr).fit(
        cov_type="unadjusted", debiased=debiased, method=method
    )


def two_way_clustered_fixture(data_seed, cluster_seed):
    y, exog, endog, instr, _ = generate_data(nobs=30, seed=data_seed)
    rng = np.random.default_rng(cluster_seed)
    clusters = np.c_[rng.integers(0, 4, len(y)), rng.integers(0, 5, len(y))]
    result = IV2SLS(y, exog, endog, instr).fit(
        cov_type="clustered", clusters=clusters, method="pinv"
    )

    y0 = y - endog.to_numpy().squeeze()
    regressors = pd.concat([exog, instr], axis=1)
    auxiliary = IV2SLS(y0, regressors, None, None).fit(
        cov_type="clustered", clusters=clusters, method="pinv"
    )
    covariance = auxiliary.cov.to_numpy()[-2:, -2:]
    return result, covariance


def test_homoskedastic_matches_hand_computation():
    y, exog, endog, instr, _ = generate_data()
    value = 0.75
    result = fit_model()
    test = result.anderson_rubin_wald(value)

    y0 = y - value * endog.to_numpy().squeeze()
    regressors = np.c_[exog, instr]
    params = np.linalg.lstsq(regressors, y0, rcond=None)[0]
    resid = y0 - regressors @ params
    covariance = (resid @ resid / len(y0)) * np.linalg.inv(regressors.T @ regressors)
    expected = params[-2:] @ np.linalg.inv(covariance[-2:, -2:]) @ params[-2:]

    assert_allclose(test.stat, expected)
    assert test.df == 2
    assert test.dist_name == "chi2(2)"


def test_debiased_uses_f_distribution():
    y, exog, endog, instr, _ = generate_data()
    value = 0.75
    result = fit_model(debiased=True)
    test = result.anderson_rubin_wald(value)

    y0 = y - value * endog.to_numpy().squeeze()
    regressors = np.c_[exog, instr]
    params = np.linalg.lstsq(regressors, y0, rcond=None)[0]
    resid = y0 - regressors @ params
    df_denom = len(y0) - regressors.shape[1]
    covariance = (resid @ resid / df_denom) * np.linalg.inv(regressors.T @ regressors)
    wald = params[-2:] @ np.linalg.inv(covariance[-2:, -2:]) @ params[-2:]

    assert_allclose(test.stat, wald / 2)
    assert test.df == 2
    assert test.df_denom == df_denom
    assert test.dist_name == f"F(2,{df_denom})"
    assert_allclose(test.pval, stats.f.sf(test.stat, 2, df_denom))


@pytest.mark.parametrize(
    ("cov_type", "cov_config"),
    [
        ("robust", {}),
        ("clustered", {"clusters": np.arange(400) // 10}),
    ],
)
def test_robust_and_clustered_match_ols_wald(cov_type, cov_config):
    y, exog, endog, instr, _ = generate_data()
    value = 0.75
    result = IV2SLS(y, exog, endog, instr).fit(
        cov_type=cov_type, method="pinv", **cov_config
    )
    actual = result.anderson_rubin_wald(value)

    y0 = y - value * endog.to_numpy().squeeze()
    regressors = pd.concat([exog, instr], axis=1)
    expected_result = IV2SLS(y0, regressors, None, None).fit(
        cov_type=cov_type, method="pinv", **cov_config
    )
    expected = expected_result.wald_test(formula=["z1 = 0", "z2 = 0"])

    assert_allclose(actual.stat, expected.stat)
    assert_allclose(actual.pval, expected.pval)


def test_kernel_matches_ols_wald():
    y, exog, endog, instr, _ = generate_data()
    value = 0.75
    cov_config = {"bandwidth": 4, "kernel": "bartlett"}
    result = IV2SLS(y, exog, endog, instr).fit(
        cov_type="kernel", method="pinv", **cov_config
    )
    actual = result.anderson_rubin_wald(value)

    y0 = y - value * endog.to_numpy().squeeze()
    regressors = pd.concat([exog, instr], axis=1)
    expected_result = IV2SLS(y0, regressors, None, None).fit(
        cov_type="kernel", method="pinv", **cov_config
    )
    expected = expected_result.wald_test(formula=["z1 = 0", "z2 = 0"])

    assert_allclose(actual.stat, expected.stat)
    assert_allclose(actual.pval, expected.pval)


def test_value_input_forms_and_validation():
    y, exog, endog, instr, _ = generate_data(nendog=2)
    result = IV2SLS(y, exog, endog, instr).fit(method="pinv")
    expected = result.anderson_rubin_wald([1.0, 2.0])

    assert_allclose(
        result.anderson_rubin_wald(np.array([1.0, 2.0])).stat, expected.stat
    )
    shuffled = pd.Series({"e2": 2.0, "e1": 1.0})
    assert_allclose(result.anderson_rubin_wald(shuffled).stat, expected.stat)
    assert_allclose(
        result.anderson_rubin_wald().stat,
        result.anderson_rubin_wald(np.zeros(2)).stat,
    )

    with pytest.raises(ValueError, match="must contain 2 coefficient"):
        result.anderson_rubin_wald([1.0])
    with pytest.raises(KeyError, match="names must match"):
        result.anderson_rubin_wald(pd.Series({"e1": 1.0, "unknown": 2.0}))
    with pytest.raises(ValueError, match="only finite"):
        result.anderson_rubin_wald([1.0, np.inf])

    one_endog = fit_model()
    assert_allclose(
        one_endog.anderson_rubin_wald(1.0).stat,
        one_endog.anderson_rubin_wald([1.0]).stat,
    )


def test_duplicate_series_index_raises():
    result = fit_model()
    value = pd.Series([1.0, 1.0], index=["e1", "e1"])

    with pytest.raises(KeyError, match="unique endogenous-regressor names"):
        result.anderson_rubin_wald(value)


def test_series_value_with_unknown_name_raises():
    result = fit_model()
    value = pd.Series({"e1": 1.0, "unknown": 2.0})

    with pytest.raises(KeyError, match="names must match"):
        result.anderson_rubin_wald(value)


def test_two_dimensional_value_raises():
    result = fit_model()

    with pytest.raises(ValueError, match="must contain 1 coefficient"):
        result.anderson_rubin_wald(np.array([[1.0]]))


def test_nan_value_raises():
    result = fit_model()

    with pytest.raises(ValueError, match="only finite"):
        result.anderson_rubin_wald([np.nan])


def test_true_value_and_distant_value():
    y, exog, endog, instr, beta = generate_data(nobs=500, seed=1872)
    result = IV2SLS(y, exog, endog, instr).fit(cov_type="robust", method="pinv")

    assert result.anderson_rubin_wald(beta).pval > 0.01
    assert result.anderson_rubin_wald(beta + 2.0).pval < 1e-6


def test_dropped_missing_rows_match_pre_dropped_data():
    y, exog, endog, instr, _ = generate_data()
    y = pd.DataFrame({"y": y})
    missing = [3, 17, 101]
    y.loc[missing[0], "y"] = np.nan
    exog.loc[missing[1:], "x"] = np.nan

    with pytest.warns(MissingValueWarning, match="missing values"):
        result = IV2SLS(y, exog, endog, instr).fit(cov_type="robust", method="pinv")
    actual = result.anderson_rubin_wald(1.0)

    keep = ~pd.concat([y, exog, endog, instr], axis=1).isnull().any(axis=1)
    expected_result = IV2SLS(
        y.loc[keep], exog.loc[keep], endog.loc[keep], instr.loc[keep]
    ).fit(cov_type="robust", method="pinv")
    expected = expected_result.anderson_rubin_wald(1.0)

    assert_allclose(actual.stat, expected.stat)
    assert_allclose(actual.pval, expected.pval)


def test_invariant_to_instrument_rescaling():
    y, exog, endog, instr, _ = generate_data()
    result = IV2SLS(y, exog, endog, instr).fit(cov_type="robust", method="pinv")
    expected = result.anderson_rubin_wald(1.0)

    scaled_instr = instr.copy()
    scaled_instr["z1"] *= 1e6
    scaled_result = IV2SLS(y, exog, endog, scaled_instr).fit(
        cov_type="robust", method="pinv"
    )
    actual = scaled_result.anderson_rubin_wald(1.0)

    assert_allclose(actual.stat, expected.stat, rtol=1e-8)
    assert_allclose(actual.pval, expected.pval, rtol=1e-8)


def test_liml_and_weighted_model():
    y, exog, endog, instr, _ = generate_data()
    value = 0.75
    liml = IVLIML(y, exog, endog, instr).fit(method="pinv")
    tsls = IV2SLS(y, exog, endog, instr).fit(method="pinv")
    # The test does not depend on the estimator of the coefficients
    assert_allclose(
        liml.anderson_rubin_wald(value).stat, tsls.anderson_rubin_wald(value).stat
    )

    weights = np.linspace(0.5, 1.5, len(y))
    weighted = IV2SLS(y, exog, endog, instr, weights=weights).fit(
        cov_type="robust", method="pinv"
    )
    actual = weighted.anderson_rubin_wald(value)
    y0 = y - value * endog.to_numpy().squeeze()
    regressors = pd.concat([exog, instr], axis=1)
    expected_result = IV2SLS(y0, regressors, None, None, weights=weights).fit(
        cov_type="robust", method="pinv"
    )
    expected = expected_result.wald_test(formula=["z1 = 0", "z2 = 0"])
    assert_allclose(actual.stat, expected.stat)


def test_singular_instrument_covariance_is_invalid():
    _, exog, endog, instr, _ = generate_data()
    y = endog.to_numpy().squeeze()
    result = IV2SLS(y, exog, endog, instr).fit(cov_type="unadjusted", method="pinv")

    test = result.anderson_rubin_wald(1.0)

    assert isinstance(test, InvalidTestStatistic)
    assert "covariance of the instrument coefficients is not positive definite" in str(
        test
    )


def test_clustered_covariance_with_fewer_clusters_than_instruments_is_invalid():
    y, exog, endog, instr, _ = generate_data()
    clusters = np.arange(y.shape[0]) % 2
    result = IV2SLS(y, exog, endog, instr).fit(
        cov_type="clustered", clusters=clusters, method="pinv"
    )

    test = result.anderson_rubin_wald(1.0)

    assert isinstance(test, InvalidTestStatistic)
    assert "covariance of the instrument coefficients is not positive definite" in str(
        test
    )


@pytest.mark.parametrize(("nobs", "seed"), [(30, 3), (40, 23), (50, 95), (100, 23)])
def test_fewer_clusters_than_instruments_is_invalid_in_other_samples(nobs, seed):
    # The covariance of the instrument coefficients has rank 1 with 2 clusters
    y, exog, endog, instr, _ = generate_data(nobs=nobs, seed=seed)
    clusters = np.arange(nobs) % 2
    result = IV2SLS(y, exog, endog, instr).fit(
        cov_type="clustered", clusters=clusters, method="qr"
    )

    assert isinstance(result.anderson_rubin_wald(1.0), InvalidTestStatistic)


def test_fewer_clusters_than_instruments_is_invalid_seed_sweep():
    two_cluster_results = {}
    three_cluster_results = {}
    for nobs in (30, 50, 100):
        for seed in range(200):
            y, exog, endog, instr, _ = generate_data(nobs=nobs, seed=seed)
            clusters = np.arange(nobs) % 2
            result = IV2SLS(y, exog, endog, instr).fit(
                cov_type="clustered", clusters=clusters, method="qr"
            )
            two_cluster_results[nobs, seed] = isinstance(
                result.anderson_rubin_wald(1.0), InvalidTestStatistic
            )

            clusters = np.arange(nobs) % 3
            result = IV2SLS(y, exog, endog, instr).fit(
                cov_type="clustered", clusters=clusters, method="qr"
            )
            test = result.anderson_rubin_wald(1.0)
            three_cluster_results[nobs, seed] = isinstance(
                test, WaldTestStatistic
            ) and np.isfinite(test.stat)

    assert all(two_cluster_results.values()), [
        ("fewer clusters", *key)
        for key, valid in two_cluster_results.items()
        if not valid
    ]
    assert all(three_cluster_results.values()), [
        ("more clusters", *key)
        for key, valid in three_cluster_results.items()
        if not valid
    ]


@pytest.mark.filterwarnings("error")
def test_two_way_clustered_negative_variance_is_invalid_without_warning():
    result, covariance = two_way_clustered_fixture(1, 10001)
    assert (np.diag(covariance) < 0).any()

    test = result.anderson_rubin_wald(1.0)

    assert isinstance(test, InvalidTestStatistic)
    assert "covariance of the instrument coefficients is not positive definite" in str(
        test
    )


def test_two_way_clustered_indefinite_covariance_is_invalid():
    result, covariance = two_way_clustered_fixture(4, 20004)
    assert (np.diag(covariance) > 0).all()
    assert np.linalg.eigvalsh(covariance)[0] < 0

    test = result.anderson_rubin_wald(1.0)

    assert isinstance(test, InvalidTestStatistic)
    assert "covariance of the instrument coefficients is not positive definite" in str(
        test
    )


def test_jive_results_match_ols_wald():
    y, exog, endog, instr, _ = generate_data()
    result = IVJIVE(y, exog, endog, instr).fit(cov_type="robust")

    actual = result.anderson_rubin_wald(1.0)

    y0 = y - endog.to_numpy().squeeze()
    regressors = pd.concat([exog, instr], axis=1)
    expected_result = IV2SLS(y0, regressors, None, None).fit(
        cov_type="robust", method="pinv"
    )
    expected = expected_result.wald_test(formula=["z1 = 0", "z2 = 0"])
    assert_allclose(actual.stat, expected.stat)


def test_formula_model_and_gmm_exclusion():
    y, exog, endog, instr, _ = generate_data()
    data = pd.concat([pd.Series(y, name="y"), exog[["x"]], endog, instr], axis=1)
    result = IV2SLS.from_formula("y ~ 1 + x + [e1 ~ z1 + z2]", data).fit(method="pinv")

    test = result.anderson_rubin_wald(pd.Series({"e1": 1.0}))
    array_result = IV2SLS(y, exog, endog, instr).fit(method="pinv")
    array_test = array_result.anderson_rubin_wald(1.0)
    assert_allclose(test.stat, array_test.stat)
    assert_allclose(test.pval, array_test.pval)
    gmm = IVGMM(y, exog, endog, instr).fit()
    assert not hasattr(gmm, "anderson_rubin_wald")


@pytest.mark.parametrize("model_cls", [IV2SLS, IVLIML, IVJIVE])
@pytest.mark.parametrize("debiased", [False, True])
def test_no_endogenous_with_instruments_is_invalid(model_cls, debiased):
    y, exog, _, instr, _ = generate_data()
    fit_kwargs = {} if model_cls is IVJIVE else {"method": "qr"}
    result = model_cls(y, exog, None, instr).fit(debiased=debiased, **fit_kwargs)
    assert isinstance(result, IVResults)

    test = result.anderson_rubin_wald()

    assert isinstance(test, InvalidTestStatistic)
    assert np.isnan(test.stat)
    assert np.isnan(test.pval)
    assert "no endogenous regressors" in str(test)


@pytest.mark.parametrize("debiased", [False, True])
def test_no_endogenous_no_instruments_iv_results_is_invalid(debiased):
    y, exog, _, _, _ = generate_data()
    mod = IV2SLS(y, exog, None, None)
    ols_res = mod.fit(debiased=debiased, method="qr")
    # Directly construct IVResults to verify the nendog == 0 / ninstr == 0 guard
    # even when IVResults is instantiated on a model with no excluded instruments.
    results_dict = {
        "params": ols_res._params,
        "eps": ols_res.resids,
        "weps": ols_res.wresids,
        "cov": ols_res._cov,
        "s2": ols_res._s2,
        "vars": ols_res._vars,
        "debiased": ols_res._debiased,
        "residual_ss": ols_res._rss,
        "total_ss": ols_res._tss,
        "r2": ols_res._r2,
        "fstat": ols_res._f_statistic,
        "cov_type": ols_res._cov_type,
        "cov_config": ols_res._cov_config,
        "cov_estimator": ols_res._cov_estimator,
        "method": ols_res._method,
        "original_index": ols_res._original_index,
        "fitted": ols_res._fitted,
        "fit_method": ols_res._numerical_method,
    }
    iv_res = IVResults(results_dict, mod)

    test = iv_res.anderson_rubin_wald()

    assert isinstance(test, InvalidTestStatistic)
    assert np.isnan(test.stat)
    assert np.isnan(test.pval)
    assert "no endogenous regressors" in str(test)
