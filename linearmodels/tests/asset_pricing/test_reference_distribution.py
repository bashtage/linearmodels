"""
Tests of the reference distribution of the t-statistics of the factor models

With ``debiased=True`` the covariance of the parameters is divided by nobs less a
number of degrees of freedom, and the p-values and confidence intervals use the t
distribution with the same degrees of freedom. With ``debiased=False`` they use the
normal distribution.
"""

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy import stats

from linearmodels.asset_pricing import (
    LinearFactorModel,
    LinearFactorModelGMM,
    TradedFactorModel,
)
from linearmodels.shared.io import _str, pval_format
from linearmodels.tests.asset_pricing._utility import simulate_data

NOBS = 40
NFACTOR = 2

# Degrees of freedom of the t-statistics of the alphas and loadings, and of the risk
# premia, when the covariance is debiased
DF = {
    TradedFactorModel: (NOBS - NFACTOR - 1, NOBS - 1),
    LinearFactorModel: (NOBS - NFACTOR - 1, NOBS - NFACTOR - 1),
    LinearFactorModelGMM: (NOBS - NFACTOR, NOBS - NFACTOR),
}


def fit(model, debiased):
    portfolios, factors = simulate_data(NOBS, 6, NFACTOR, seed=12)
    mod = model(portfolios, factors)
    if model is LinearFactorModelGMM:
        return mod.fit(disp=0, debiased=debiased)
    return mod.fit(debiased=debiased)


def reference(debiased, df):
    return stats.t(df) if debiased else stats.norm()


def cells(table, column):
    """
    The text of one column of a summary table, without the header

    Column 0 holds the names of the parameters. Only the first coefficient table of
    the full summary has a header.
    """
    rows = table.data
    if str(rows[0][1]).strip() == "Parameter":
        rows = rows[1:]
    return [str(row[column]).strip() for row in rows]


@pytest.mark.parametrize("debiased", [False, True])
@pytest.mark.parametrize("model", list(DF))
def test_pvalues(model, debiased):
    res = fit(model, debiased)
    dist = reference(debiased, DF[model][0])
    tstats = np.asarray(res.tstats)
    expected = 2 * dist.sf(np.abs(tstats))
    assert_allclose(np.asarray(res.pvalues), expected, rtol=1e-12)


@pytest.mark.parametrize("model", list(DF))
def test_debiased_pvalues_are_larger(model):
    # The t distribution has heavier tails than the normal
    res = fit(model, True)
    tstats = np.asarray(res.tstats)
    normal = 2 * stats.norm.sf(np.abs(tstats))
    finite = np.isfinite(tstats) & (np.abs(tstats) > 0.5)
    assert np.all(np.asarray(res.pvalues)[finite] > normal[finite])


@pytest.mark.parametrize("debiased", [False, True])
@pytest.mark.parametrize("model", list(DF))
def test_risk_premia_summary(model, debiased):
    res = fit(model, debiased)
    dist = reference(debiased, DF[model][1])
    rp = np.asarray(res.risk_premia)
    se = np.asarray(res.risk_premia_se)
    tstats = np.asarray(res.risk_premia_tstats)
    table = res.summary.tables[1]
    pvalues = 2 * dist.sf(np.abs(tstats))
    lower = rp + se * dist.ppf(0.025)
    upper = rp + se * dist.ppf(0.975)
    assert cells(table, 4) == [pval_format(v) for v in pvalues]
    assert cells(table, 5) == [_str(v).strip() for v in lower]
    assert cells(table, 6) == [_str(v).strip() for v in upper]


@pytest.mark.parametrize("debiased", [False, True])
@pytest.mark.parametrize("model", list(DF))
def test_full_summary_coefficients(model, debiased):
    res = fit(model, debiased)
    dist = reference(debiased, DF[model][0])
    params = np.asarray(res.params)
    se = np.asarray(res.std_errors)
    pvalues = np.asarray(res.pvalues)
    tables = res.full_summary.tables
    # The coefficient tables of the portfolios follow the summary and a blank table
    first = len(res.summary.tables) + 1
    for i in range(params.shape[0]):
        table = tables[first + 2 * i]
        lower = params[i] + se[i] * dist.ppf(0.025)
        upper = params[i] + se[i] * dist.ppf(0.975)
        assert cells(table, 4) == [pval_format(v) for v in pvalues[i]]
        assert cells(table, 5) == [_str(v).strip() for v in lower]
        assert cells(table, 6) == [_str(v).strip() for v in upper]


def test_traded_risk_premia_use_more_degrees_of_freedom():
    # The risk premia of a traded factor model are sample means, whose covariance is
    # divided by nobs - 1, so that their t distribution has nobs - 1 degrees of
    # freedom, and not the nobs - nfactor - 1 of the time-series regressions
    res = fit(TradedFactorModel, True)
    tstats = np.asarray(res.risk_premia_tstats)
    table = res.summary.tables[1]
    expected = 2 * stats.t.sf(np.abs(tstats), NOBS - 1)
    other = 2 * stats.t.sf(np.abs(tstats), NOBS - NFACTOR - 1)
    assert cells(table, 4) == [pval_format(v) for v in expected]
    assert not np.allclose(expected, other)
