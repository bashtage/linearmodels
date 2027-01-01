import os
import warnings

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from statsmodels.tools.tools import add_constant

from linearmodels.iv import IV2SLS, IVGMM
from linearmodels.iv.common import cragg_donald
from linearmodels.shared.hypotheses import InvalidTestStatistic, WaldTestStatistic
from linearmodels.shared.utility import AttrDict

CWD = os.path.split(os.path.abspath(__file__))[0]

HOUSING_DATA = pd.read_csv(os.path.join(CWD, "results", "housing.csv"), index_col=0)
HOUSING_DATA.region = HOUSING_DATA.region.astype("category")
HOUSING_DATA.state = HOUSING_DATA.state.astype("category")
HOUSING_DATA.division = HOUSING_DATA.division.astype("category")

SIMULATED_DATA = pd.read_stata(os.path.join(CWD, "results", "simulated-data.dta"))


@pytest.fixture(scope="module")
def data():
    return AttrDict(
        dep=SIMULATED_DATA.y_robust,
        exog=add_constant(SIMULATED_DATA[["x3", "x4", "x5"]]),
        endog=SIMULATED_DATA[["x1", "x2"]],
        instr=SIMULATED_DATA[["z1", "z2"]],
    )


def test_sargan(data):
    # Stata code:
    # ivregress 2sls y_robust x3 x4 x5 (x1=z1 z2)
    # estat overid
    res = IV2SLS(data.dep, data.exog, data.endog[["x1"]], data.instr).fit(
        cov_type="unadjusted"
    )
    assert_allclose(res.sargan.stat, 0.176535, rtol=1e-4)
    assert_allclose(res.sargan.pval, 0.6744, rtol=1e-4)


def test_basmann(data):
    # Stata code:
    # ivregress 2sls y_robust x3 x4 x5 (x1=z1 z2)
    # estat overid
    res = IV2SLS(data.dep, data.exog, data.endog[["x1"]], data.instr).fit(
        cov_type="unadjusted"
    )
    assert_allclose(res.basmann.stat, 0.174822, rtol=1e-4)
    assert_allclose(res.basmann.pval, 0.6759, rtol=1e-3)


def test_durbin(data):
    res = IV2SLS(data.dep, data.exog, data.endog, data.instr).fit(cov_type="unadjusted")
    assert_allclose(res.durbin().stat, 35.1258, rtol=1e-4)
    assert_allclose(res.durbin().pval, 0.0000, atol=1e-6)

    assert_allclose(res.durbin("x1").stat, 0.156341, rtol=1e-4)
    assert_allclose(res.durbin("x1").pval, 0.6925, rtol=1e-3)


def test_wu_hausman(data):
    res = IV2SLS(data.dep, data.exog, data.endog, data.instr).fit(cov_type="unadjusted")
    assert_allclose(res.wu_hausman().stat, 18.4063, rtol=1e-4)
    assert_allclose(res.wu_hausman().pval, 0.0000, atol=1e-6)

    assert_allclose(res.wu_hausman("x1").stat, 0.154557, rtol=1e-4)
    assert_allclose(res.wu_hausman("x1").pval, 0.6944, rtol=1e-3)


@pytest.mark.parametrize("method", ["durbin", "wu_hausman"])
def test_durbin_wu_hausman_null_hypothesis(data, method):
    endog = data.endog.rename(columns={"x1": "educ", "x2": "exper"})
    res = IV2SLS(data.dep, data.exog, endog, data.instr).fit(cov_type="unadjusted")
    test = getattr(res, method)

    assert test().null == "All endogenous variables are exogenous"
    assert test("educ").null == "Variables educ are exogenous"
    assert test(["educ"]).null == "Variables educ are exogenous"
    assert test(["educ", "exper"]).null == "Variables educ, exper are exogenous"


@pytest.mark.parametrize("method", ["durbin", "wu_hausman"])
def test_durbin_wu_hausman_exception(data, method):
    res = IV2SLS(data.dep, data.exog, data.endog, data.instr).fit(cov_type="unadjusted")
    test = getattr(res, method)
    match = "variables must be a str or a list of str"
    with pytest.raises(TypeError, match=match):
        test(variables=1)
    with pytest.raises(TypeError, match=match):
        test(variables=("x1", "x2"))


def test_durbin_wu_hausman_invariant_to_instrument_shift(data):
    # A constant shift of the excluded instruments does not change the
    # column space once the exogenous block contains a constant, so the
    # 2SLS coefficient and both exogeneity statistics stay put.
    stats = []
    params = []
    for shift in (0.0, 1.0, 5.0):
        instr = data.instr.copy()
        instr["z1"] = instr["z1"] + shift
        instr["z2"] = instr["z2"] + 0.5 * shift
        res = IV2SLS(data.dep, data.exog, data.endog[["x1"]], instr).fit(
            cov_type="unadjusted"
        )
        stats.append((res.durbin().stat, res.wu_hausman().stat))
        params.append(np.asarray(res.params))
    assert_allclose(params[1], params[0], rtol=0, atol=1e-10)
    assert_allclose(params[2], params[0], rtol=0, atol=1e-10)
    assert_allclose(stats[1], stats[0], rtol=0, atol=1e-8)
    assert_allclose(stats[2], stats[0], rtol=0, atol=1e-8)


def test_wooldridge_score(data):
    res = IV2SLS(data.dep, data.exog, data.endog[["x1", "x2"]], data.instr).fit(
        cov_type="robust"
    )
    assert_allclose(res.wooldridge_score.stat, 22.684, rtol=1e-4)
    assert_allclose(res.wooldridge_score.pval, 0.0000, atol=1e-4)


def test_wooldridge_regression(data):
    mod = IV2SLS(data.dep, data.exog, data.endog[["x1", "x2"]], data.instr)
    res = mod.fit(cov_type="robust", debiased=True)
    # Scale to correct for F vs Wald treatment
    assert_allclose(res.wooldridge_regression.stat, 2 * 13.3461, rtol=1e-4)
    assert_allclose(res.wooldridge_regression.pval, 0.0000, atol=1e-4)


def test_wooldridge_overid(data):
    res = IV2SLS(data.dep, data.exog, data.endog[["x1"]], data.instr).fit(
        cov_type="robust"
    )
    assert_allclose(res.wooldridge_overid.stat, 0.221648, rtol=1e-4)
    assert_allclose(res.wooldridge_overid.pval, 0.6378, rtol=1e-3)


def test_wooldridge_overid_instrument_order_invariant():
    rng = np.random.default_rng(42)
    n = 300
    exog = np.ones((n, 1))
    z1 = rng.standard_normal((n, 1))
    z1 -= z1.mean()
    z2 = rng.standard_normal((n, 1))
    z2 -= z2.mean()
    z2 -= z1 * (z1.T @ z2) / (z1.T @ z1)
    endog = 2.0 * z1 + rng.standard_normal((n, 1))
    endog -= z2 * (z2.T @ endog) / (z2.T @ z2)
    y = 1.0 + 1.5 * endog + 0.8 * z2 + rng.standard_normal((n, 1))

    r12 = IV2SLS(y, exog, endog, np.c_[z1, z2]).fit(cov_type="robust")
    r21 = IV2SLS(y, exog, endog, np.c_[z2, z1]).fit(cov_type="robust")
    assert_allclose(r12.wooldridge_overid.stat, r21.wooldridge_overid.stat, rtol=1e-10)
    assert r12.wooldridge_overid.stat > 10.0


def test_anderson_rubin(data):
    res = IV2SLS(data.dep, data.exog, data.endog[["x1"]], data.instr).fit(
        cov_type="unadjusted"
    )
    assert_allclose(res.nobs * (res._liml_kappa - 1), 0.176587, rtol=1e-4)


def test_basmann_f(data):
    res = IV2SLS(data.dep, data.exog, data.endog[["x1"]], data.instr).fit(
        cov_type="unadjusted"
    )
    assert_allclose(res.basmann_f.stat, 0.174821, rtol=1e-4)
    assert_allclose(res.basmann_f.pval, 0.6760, rtol=1e-3)


@pytest.mark.smoke
def test_c_stat_smoke(data):
    res = IVGMM(data.dep, data.exog, data.endog, data.instr).fit(cov_type="robust")
    c_stat = res.c_stat()
    assert_allclose(c_stat.stat, 22.684, rtol=1e-4)
    assert_allclose(c_stat.pval, 0.00, atol=1e-3)
    c_stat = res.c_stat(["x1"])
    assert_allclose(c_stat.stat, 0.158525, rtol=1e-3)
    assert_allclose(c_stat.pval, 0.6905, rtol=1e-3)
    # Final test
    c_stat2 = res.c_stat("x1")
    assert_allclose(c_stat.stat, c_stat2.stat)


def test_c_stat_exception(data):
    res = IVGMM(data.dep, data.exog, data.endog, data.instr).fit(cov_type="robust")
    match = "variables must be a str or a list of str"
    with pytest.raises(TypeError, match=match):
        res.c_stat(variables=1)
    with pytest.raises(TypeError, match=match):
        res.c_stat(variables=("x1", "x2"))


def test_weighted_sargan_wu_hausman(data):
    # R code (AER):
    # m <- ivreg(y_robust ~ x3 + x4 + x5 + x1 | x3 + x4 + x5 + z1 + z2,
    #            data = d, weights = weights)
    # summary(m, diagnostics = TRUE)
    res = IV2SLS(
        data.dep,
        data.exog,
        data.endog[["x1"]],
        data.instr,
        weights=SIMULATED_DATA.weights,
    ).fit(cov_type="unadjusted")
    assert_allclose(res.sargan.stat, 1.3091639082, rtol=1e-6)
    assert_allclose(res.wu_hausman().stat, 0.0126420296, rtol=1e-6)


def test_weighted_diagnostics_match_rescaled_data(data):
    # Weighted estimation is OLS/IV on data scaled by the root of the weights,
    # so the specification tests must agree with the rescaled unweighted model
    w = SIMULATED_DATA.weights
    root_w = np.sqrt(w)
    dep = data.dep * root_w
    exog = data.exog.mul(root_w, axis=0)
    endog_s = data.endog.mul(root_w, axis=0)
    instr = data.instr.mul(root_w, axis=0)
    for endog in (["x1"], ["x1", "x2"]):
        res = IV2SLS(data.dep, data.exog, data.endog[endog], data.instr, weights=w).fit(
            cov_type="robust"
        )
        expected = IV2SLS(dep, exog, endog_s[endog], instr).fit(cov_type="robust")
        names = ["wooldridge_score", "wooldridge_regression"]
        if len(endog) == 1:
            # Overidentification tests need more instruments than endogenous
            names += ["sargan", "basmann", "wooldridge_overid"]
        for name in names:
            assert_allclose(
                getattr(res, name).stat, getattr(expected, name).stat, rtol=1e-8
            )
        for name in ("durbin", "wu_hausman"):
            assert_allclose(
                getattr(res, name)().stat, getattr(expected, name)().stat, rtol=1e-8
            )
            assert_allclose(
                getattr(res, name)("x1").stat,
                getattr(expected, name)("x1").stat,
                rtol=1e-8,
            )

    # One endogenous variable is overidentified, two is just identified
    for endog in (["x1"], ["x1", "x2"]):
        res = IVGMM(data.dep, data.exog, data.endog[endog], data.instr, weights=w).fit(
            cov_type="robust"
        )
        expected = IVGMM(dep, exog, endog_s[endog], instr).fit(cov_type="robust")
        for variables in (None, "x1"):
            assert_allclose(
                res.c_stat(variables).stat,
                expected.c_stat(variables).stat,
                rtol=1e-8,
            )


def test_linear_restriction(data):
    res = IV2SLS(data.dep, data.exog, data.endog, data.instr).fit(cov_type="robust")
    nvar = len(res.params)
    q = np.eye(nvar)
    ts = res.wald_test(q, np.zeros(nvar))
    p = res.params.values[:, None]
    c = np.asarray(res.cov)
    stat = float(np.squeeze(p.T @ np.linalg.inv(c) @ p))
    assert_allclose(stat, ts.stat)
    assert ts.df == nvar
    formula_dict: dict[str, float] = {f"{p}": 0 for p in res.params.index}
    ts2 = res.wald_test(formula=formula_dict)
    assert_allclose(ts.stat, ts2.stat)

    formula_list = [f"{k} = {v} " for k, v in formula_dict.items()]
    ts2 = res.wald_test(formula=formula_list)
    assert_allclose(ts.stat, ts2.stat)

    formula_str = ",".join([f"{k} = {v} " for k, v in formula_dict.items()])
    ts2 = res.wald_test(formula=formula_str)
    assert_allclose(ts.stat, ts2.stat)
    formula_str = " = ".join(formula_dict.keys()) + " = 0"
    ts2 = res.wald_test(formula=formula_str)
    assert_allclose(ts.stat, ts2.stat)


def test_cragg_donald(data):
    res = IV2SLS(data.dep, data.exog, data.endog, data.instr).fit(cov_type="unadjusted")
    cd = res.first_stage.cragg_donald
    assert cd.df == data.instr.shape[1] - data.endog.shape[1] + 1
    # The Cragg-Donald Wald F statistic reported by ivreg2 (computed using the
    # R port ivreg2r 0.1.0) is 0.507579977028276. The statistic is the F
    # statistic multiplied by the number of excluded instruments.
    assert_allclose(res.first_stage.cragg_donald_f, 0.507579977028276, rtol=1e-8)
    assert_allclose(cd.stat, 2 * 0.507579977028276, rtol=1e-8)


def test_cragg_donald_null_hypothesis(data):
    # The null is underidentification, not that the model is identified
    res = IV2SLS(data.dep, data.exog, data.endog, data.instr).fit(cov_type="unadjusted")
    cd = res.first_stage.cragg_donald
    assert "underidentified" in cd.null
    assert "full column rank" in cd.null
    assert "jointly identify" not in cd.null


def test_cragg_donald_degenerate():
    rng = np.random.default_rng(0)
    n = 200
    z = rng.normal(size=(n, 1))  # 1 instrument
    x = rng.normal(size=(n, 2))  # 2 endogenous -- k < m
    exog_empty = np.empty((n, 0))

    result = cragg_donald(x, z, exog_empty)
    assert np.isnan(result.pval)


def test_cragg_donald_known_value():
    # Reproduces the exact example from GH issue #622, validated against
    # mlondschien/ivmodels's independent rank_test implementation
    # (statistic=0.8939161043879634, p_value=0.6395707363012899)
    rng = np.random.default_rng(0)
    n = 1000
    z = rng.normal(size=(n, 3))
    h = rng.normal(size=(n, 3))
    x = z @ np.ones((3, 2)) + h @ np.array([[1, 0], [0, -1], [0, 0]])

    exog_empty = np.empty((n, 0))
    result = cragg_donald(x, z, exog_empty)
    assert_allclose(result.stat, 0.8939161043879634, rtol=1e-6)
    assert_allclose(result.pval, 0.6395707363012899, rtol=1e-6)


def test_cragg_donald_no_endog():
    n = 100
    empty_endog = np.empty((n, 0))
    z = np.random.default_rng(0).normal(size=(n, 3))
    exog_empty = np.empty((n, 0))
    result = cragg_donald(empty_endog, z, exog_empty)
    assert np.isnan(result.pval)


_ZERO_RESIDUAL_TESTS = {
    "sargan": "Sargan's test of overidentification",
    "basmann": "Basmann's test of overidentification",
    "wooldridge_overid": "Wooldridge's score test of overidentification",
    "wooldridge_score": "Wooldridge's score test of exogeneity",
}


@pytest.mark.parametrize("method", ["pinv", "qr"])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("kind", ["zero", "constant", "exact_linear"])
def test_overid_and_wooldridge_score_zero_residuals(data, kind, weighted, method):
    exog = data.exog
    endog = data.endog[["x1"]]
    instr = data.instr
    if kind == "zero":
        dep = pd.Series(0.0, index=data.dep.index, name="y")
    elif kind == "constant":
        dep = pd.Series(5.0, index=data.dep.index, name="y")
    else:
        dep = pd.Series(
            exog.to_numpy() @ np.array([1.0, 2.0, -1.0, 0.5])
            + 3.0 * endog["x1"].to_numpy(),
            index=data.dep.index,
            name="y",
        )
    weights = SIMULATED_DATA.weights if weighted else None
    res = IV2SLS(dep, exog, endog, instr, weights=weights).fit(
        cov_type="unadjusted", method=method
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for attr, expected_name in _ZERO_RESIDUAL_TESTS.items():
            stat = getattr(res, attr)
            assert isinstance(stat, InvalidTestStatistic)
            assert np.isnan(stat.stat)
            assert np.isnan(stat.pval)
            assert stat.critical_values is None
            text = str(stat)
            assert expected_name in text
            assert "residuals are zero" in text


def test_just_identified_zero_residuals(data):
    dep = pd.Series(0.0, index=data.dep.index, name="y")
    res = IV2SLS(dep, data.exog, data.endog, data.instr).fit(
        cov_type="unadjusted", method="qr"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for attr in ("sargan", "basmann", "wooldridge_overid"):
            stat = getattr(res, attr)
            assert isinstance(stat, InvalidTestStatistic)
            assert "more instruments than endogenous variables" in str(stat)
        score = res.wooldridge_score
        assert isinstance(score, InvalidTestStatistic)
        assert "Wooldridge's score test of exogeneity" in str(score)
        assert "residuals are zero" in str(score)


def test_overid_and_wooldridge_score_small_scale_nonzero_residuals(data):
    scale = 1e-12
    base = IV2SLS(data.dep, data.exog, data.endog[["x1"]], data.instr).fit(
        cov_type="unadjusted", method="qr"
    )
    scaled = IV2SLS(data.dep * scale, data.exog, data.endog[["x1"]], data.instr).fit(
        cov_type="unadjusted", method="qr"
    )
    for attr in _ZERO_RESIDUAL_TESTS:
        stat = getattr(scaled, attr)
        assert isinstance(stat, WaldTestStatistic)
        assert not isinstance(stat, InvalidTestStatistic)
        assert_allclose(stat.stat, getattr(base, attr).stat, rtol=1e-8)
