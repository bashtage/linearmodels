"""
Tests of the messages for factors that are collinear or contain a constant

has_constant was also True for a matrix that does not have full column rank, so that
collinear factors were reported as containing a constant and the message for factors
without full column rank could not be reached. It is exact now, and portfolios that do
not have full rank have to be checked as well as portfolios that contain a constant.
"""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from scipy.linalg import hadamard

from linearmodels.asset_pricing.model import (
    LinearFactorModel,
    LinearFactorModelGMM,
    TradedFactorModel,
)

MODELS = [TradedFactorModel, LinearFactorModel, LinearFactorModelGMM]
RANK = r"Model cannot be estimated\. factors do not have full column rank\."
CONSTANT = r"factors must not contain a constant or equivalent\."


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    factors = rng.standard_normal((100, 3))
    portfolios = factors @ rng.standard_normal((3, 6)) + rng.standard_normal((100, 6))
    return portfolios, factors


def collinear_factors(kind, factors):
    x1, x2, x3 = factors.T
    ones = np.ones_like(x1)
    cases = {
        "duplicate": np.c_[factors, x1],
        "combination": np.c_[factors, x1 - 2 * x2],
        "combination first": np.c_[x1 + x2, factors],
        # A constant column, or a constant in the span, makes the factors contain one
        "duplicate constant": np.c_[factors, ones, ones],
        "constant in span": np.c_[x1, x2, 1 - x1 - x2],
        "constant in span, collinear": np.c_[x1, x2, 1 - x1 - x2, x1 + x2],
        "constant and duplicate": np.c_[factors, x1, ones],
        "constant not one": np.c_[factors, 3 * ones],
        "constant not one and duplicate": np.c_[factors, 3 * ones, x1],
        "scaled constant in span": np.c_[x1, x2, 5 - 2 * x1 - 2 * x2],
        "x3 only": x3[:, None],
    }
    return cases[kind]


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("kind", ["duplicate", "combination", "combination first"])
@pytest.mark.parametrize("pandas", [False, True])
def test_collinear_factors(data, model, kind, pandas):
    portfolios, factors = data
    collinear = collinear_factors(kind, factors)
    if pandas:
        collinear = pd.DataFrame(collinear)
    with pytest.raises(ValueError, match=RANK):
        model(portfolios, collinear)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize(
    "kind",
    [
        "duplicate constant",
        "constant in span",
        "constant in span, collinear",
        "constant and duplicate",
        "constant not one",
        "constant not one and duplicate",
        "scaled constant in span",
    ],
)
def test_constant_is_reported_as_a_constant(data, model, kind):
    portfolios, factors = data
    with pytest.raises(ValueError, match=CONSTANT):
        model(portfolios, collinear_factors(kind, factors))


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("kind", ["duplicate", "combination", "zeros", "constant"])
def test_portfolios_must_have_full_rank_and_no_constant(data, model, kind):
    portfolios, factors = data
    p1, p2 = portfolios.T[:2]
    bad = {
        "duplicate": np.c_[portfolios, p1],
        "combination": np.c_[portfolios, p1 - 2 * p2],
        "zeros": np.c_[portfolios, np.zeros_like(p1)],
        "constant": np.c_[portfolios, np.ones_like(p1)],
    }[kind]
    with pytest.raises(ValueError, match=r"portfolios must not contain a constant"):
        model(bad, factors)


@pytest.mark.parametrize("model", MODELS)
def test_valid_factors(data, model):
    portfolios, factors = data
    mod = model(portfolios, factors)
    assert mod.factors.shape == (100, 3)
    mod = model(portfolios, collinear_factors("x3 only", factors))
    assert mod.factors.shape == (100, 1)


def test_fewer_observations_than_factors(data):
    # A wide matrix does not have full column rank, whatever it contains
    portfolios, factors = data
    with pytest.raises(ValueError, match=RANK):
        TradedFactorModel(portfolios[:2], factors[:2])


@pytest.mark.parametrize("risk_free", [False, True])
@pytest.mark.parametrize("gls", [False, True])
@pytest.mark.parametrize("units", [1.0, 1e-6, 1e6])
def test_unidentified_risk_premia(risk_free, gls, units):
    # Orthogonal errors give the specified loadings exactly
    # in this sample. Both portfolios and factors have full column rank.
    h = hadamard(64).astype(float)
    factors = h[:, 1:3]
    b = np.arange(1.0, 5.0)
    # With a free intercept the second loading is an affine combination
    # of the first and the intercept. Without it the columns are proportional.
    betas = np.c_[b, 2 * b + int(risk_free)]
    portfolios = factors @ betas.T + h[:, 4:8] + 0.2 * b
    sigma = np.eye(4) + np.outer(b, b) if gls else None
    mod = LinearFactorModel(
        portfolios, factors * [1, units], risk_free=risk_free, sigma=sigma
    )
    with pytest.raises(ValueError, match=r"risk premia.*full column rank"):
        mod.fit()


@pytest.mark.parametrize("risk_free", [False, True])
def test_single_factor_with_no_identifying_variation(risk_free):
    # A zero loading can be estimated as a column of rounding errors.
    # A common nonzero loading is collinear with the risk-free rate.
    h = hadamard(64).astype(float)
    f = h[:, 1:2]
    p = h[:, 4:8] + np.arange(1, 5) * 0.2 + int(risk_free) * f
    mod = LinearFactorModel(p, f, risk_free=risk_free)
    with pytest.raises(ValueError, match=r"risk premia.*full column rank"):
        mod.fit(cov_type="kernel", bandwidth=1, debiased=False)


@pytest.mark.parametrize("risk_free", [False, True])
def test_hedged_portfolios(data, risk_free):
    # Returns hedged to a factor in the sample have loadings of 0 on that factor
    portfolios, factors = data
    x = np.c_[np.ones(100), factors]
    b = np.linalg.lstsq(x, portfolios, rcond=None)[0]
    hedged = portfolios - factors[:, :1] @ b[1:2]
    mod = LinearFactorModel(hedged, factors, risk_free=risk_free)
    with pytest.raises(ValueError, match=r"risk premia.*full column rank"):
        mod.fit()


@pytest.mark.parametrize("risk_free", [False, True])
def test_portfolio_of_zeros(risk_free):
    # Accepted if there are more portfolios than observations
    rng = np.random.default_rng(0)
    f = rng.standard_normal((20, 1))
    p = f @ np.linspace(0.5, 1.5, 30)[None] + rng.standard_normal((20, 30))
    p[:, -1] = 0
    res = LinearFactorModel(p, f, risk_free=risk_free).fit()
    assert_allclose(res.betas.iloc[-1], 0, atol=1e-12)  # a loading of 0
    assert np.isfinite(res.risk_premia_se).all()


@pytest.mark.parametrize("risk_free", [False, True])
@pytest.mark.parametrize("units", [1.0, 1e12])
def test_identified_premia_with_different_units(risk_free, units):
    h = hadamard(64).astype(float)
    f = h[:, 1:3]
    b = np.c_[np.arange(1.0, 5.0), np.array([1, 1, -1, -1]) * 1e-4]
    p = f @ b.T + h[:, 4:8] + b @ [0.125, 0.25] + 0.5 * risk_free
    res = LinearFactorModel(p, f * [1, units], risk_free=risk_free).fit()
    expected = [0.125, 0.25 * units]
    if risk_free:
        expected.insert(0, 0.5)
    assert_allclose(res.risk_premia, expected, rtol=1e-10)


def test_nearly_collinear_loadings():
    h = hadamard(64).astype(float)
    f = h[:, 1:3]
    b = np.arange(1.0, 5.0)
    betas = np.c_[b, 2 * b + 1e-6 * np.array([1, -1, 1, -1])]
    p = f @ betas.T + h[:, 4:8] + betas @ [0.25, 0.5]
    res = LinearFactorModel(p, f).fit()
    assert_allclose(res.risk_premia, [0.25, 0.5], rtol=1e-8)


@pytest.mark.parametrize("risk_free", [False, True])
def test_gmm_explicit_start_does_not_require_two_pass_fit(data, monkeypatch, risk_free):
    portfolios, factors = data
    mod = LinearFactorModelGMM(portfolios, factors, risk_free=risk_free)
    two_pass = LinearFactorModel(portfolios, factors, risk_free=risk_free).fit()
    start = np.r_[
        two_pass.betas.to_numpy().ravel(), two_pass.risk_premia, factors.mean(0)
    ]

    def unexpected_fit(*args, **kwargs):
        pytest.fail("The starting values were supplied")

    monkeypatch.setattr(LinearFactorModel, "fit", unexpected_fit)
    mod.fit(starting=start, disp=0, steps=1)


@pytest.mark.parametrize("units", [1e-15, 1e15])
@pytest.mark.parametrize("risk_free", [False, True])
def test_factor_units_and_first_stage_intercept(units, risk_free):
    # The first-stage solver can also drop a column on account of its units.
    h = hadamard(64).astype(float)
    b = np.arange(1.0, 5.0)
    f = (1 + h[:, 1:2]) * units
    p = h[:, 4:8] + np.outer(h[:, 1], b) + 0.25 * b + 0.5 * risk_free
    res = LinearFactorModel(p, f, risk_free=risk_free).fit()
    assert_allclose(res.betas.to_numpy().ravel() * units, b, rtol=1e-12)
    assert_allclose(res.risk_premia.iloc[-1] / units, 0.25, rtol=1e-12)


@pytest.mark.parametrize("risk_free", [False, True])
def test_identification_with_one_large_portfolio(risk_free):
    # The first portfolio only contains residual variation. Its units
    # should not obscure the factor loadings of the other portfolios.
    h = hadamard(64).astype(float)
    f = h[:, 1:3]
    b = np.array([[0, 0], [1, 0], [0, 0.001], [0, -0.001]])
    p = (h[:, 4:8] + f @ b.T + b @ [0.25, 0.5]) * [1e12, 1, 1, 1]
    res = LinearFactorModel(p, f, risk_free=risk_free).fit()
    assert np.isfinite(res.risk_premia).all()
