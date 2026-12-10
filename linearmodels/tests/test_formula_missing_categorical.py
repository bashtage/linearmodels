"""
A missing value of a categorical variable in a formula is a missing observation.

formulaic encodes a missing categorical value as zeros in all of its dummy
variables when missing values are ignored, so the formulas kept the observation
in the base level. It is now dropped with a MissingValueWarning, as with arrays.
"""

import warnings

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from linearmodels.asset_pricing import LinearFactorModel
from linearmodels.iv import IV2SLS, IVGMM, AbsorbingLS
from linearmodels.panel import PanelOLS, PooledOLS
from linearmodels.shared.exceptions import MissingValueWarning
from linearmodels.system import SUR

MISSING = [3, 50, 120]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(891)
    nobs = 400
    df = pd.DataFrame(
        {
            "x": rng.standard_normal(nobs),
            "z": rng.standard_normal(nobs),
            "g": rng.choice(["a", "b", "c"], nobs).astype(object),
        }
    )
    shift = df["g"].map({"a": 0.0, "b": 1.0, "c": 2.0})
    df["y"] = 1 + df["x"] + shift + rng.standard_normal(nobs)
    df["y2"] = 2 - df["x"] + rng.standard_normal(nobs)
    df["effect"] = pd.Categorical(rng.integers(0, 10, nobs))
    for i in range(5):
        df[f"p{i}"] = df["x"] + rng.standard_normal(nobs)
    df.loc[MISSING, "g"] = None
    return df


def fit_both(fit, data):
    """Fit with the missing values and without the rows that have them."""
    with pytest.warns(MissingValueWarning, match="missing values"):
        res = fit(data)
    observed = np.setdiff1d(np.arange(data.shape[0]), MISSING)
    return res, fit(data.iloc[observed])


@pytest.mark.parametrize("term", ["C(g)", "g", "categorical"])
@pytest.mark.parametrize("model", [IV2SLS, IVGMM])
def test_iv(data, model, term):
    if term == "categorical":
        data = data.assign(categorical=pd.Categorical(data["g"]))

    def fit(d):
        return model.from_formula(f"y ~ 1 + {term} + [x ~ z]", d).fit()

    res, expected = fit_both(fit, data)
    assert res.nobs == expected.nobs == data.shape[0] - len(MISSING)
    assert_allclose(res.params, expected.params, rtol=1e-10)


def test_iv_duplicate_index_labels(data):
    # formulaic cannot drop rows of data whose index has duplicate labels
    data = data.set_axis(np.repeat(np.arange(data.shape[0] // 2), 2))

    def fit(d):
        return IV2SLS.from_formula("y ~ 1 + x + C(g)", d).fit()

    res, expected = fit_both(fit, data)
    assert res.nobs == data.shape[0] - len(MISSING)
    assert_allclose(res.params, expected.params, rtol=1e-10)


def test_absorbing(data):
    def fit(d):
        return AbsorbingLS.from_formula(
            "y ~ 1 + x + C(g)", d, absorb=d[["effect"]]
        ).fit()

    res, expected = fit_both(fit, data)
    assert res.nobs == expected.nobs == data.shape[0] - len(MISSING)
    assert_allclose(res.params, expected.params, rtol=1e-10)


@pytest.mark.parametrize("model", [PooledOLS, PanelOLS])
def test_panel(data, model):
    panel = data.set_axis(pd.MultiIndex.from_product([range(40), range(10)]))
    effects = " + EntityEffects" if model is PanelOLS else ""

    def fit(d):
        return model.from_formula(f"y ~ 1 + x + C(g){effects}", d).fit()

    with pytest.warns(MissingValueWarning, match="missing values"):
        res = fit(panel)
    expected = fit(panel.loc[panel["g"].notna()])
    assert res.nobs == expected.nobs == panel.shape[0] - len(MISSING)
    assert_allclose(res.params, expected.params, rtol=1e-10)


def test_system(data):
    formulas = {"a": "y ~ 1 + x + C(g)", "b": "y2 ~ 1 + x"}

    def fit(d):
        return SUR.from_formula(formulas, d).fit()

    res, expected = fit_both(fit, data)
    assert res.nobs == expected.nobs
    assert_allclose(res.params, expected.params, rtol=1e-10)


@pytest.mark.parametrize("portfolios", [False, True])
def test_asset_pricing(data, portfolios):
    # The factors have no constant, so the dummies of g are interacted with x
    names = [f"p{i}" for i in range(5)]

    def fit(d):
        if portfolios:
            return LinearFactorModel.from_formula(
                "C(g):x", d, portfolios=d[names]
            ).fit()
        return LinearFactorModel.from_formula(" + ".join(names) + " ~ C(g):x", d).fit()

    res, expected = fit_both(fit, data)
    assert res.nobs == expected.nobs == data.shape[0] - len(MISSING)
    assert_allclose(res.params, expected.params, rtol=1e-10)


def test_predict(data):
    res = IV2SLS.from_formula("y ~ 1 + x + C(g)", data.drop(index=MISSING)).fit()
    new = data.iloc[:20]
    with warnings.catch_warnings():
        # formulaic's DataMismatchWarning for the missing value is not shown
        warnings.simplefilter("error")
        pred = res.predict(data=new, missing=True)
        kept = res.predict(data=new)
    observed = new.index != MISSING[0]
    expected = res.predict(data=new.loc[observed], missing=True)
    assert np.isnan(pred.loc[MISSING[0]]).all()
    assert_allclose(pred.loc[observed], expected, rtol=1e-12)
    assert list(kept.index) == list(new.index[observed])
