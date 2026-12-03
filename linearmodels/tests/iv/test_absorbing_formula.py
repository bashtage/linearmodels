import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
from pandas.testing import assert_frame_equal, assert_series_equal
import pytest

from linearmodels.iv._utility import IVFormulaParser
from linearmodels.iv.absorbing import AbsorbingLS, Interaction
from linearmodels.panel.utility import AbsorbingEffectWarning
from linearmodels.shared.exceptions import MissingValueWarning


@pytest.fixture
def data():
    rng = np.random.default_rng(12345)
    nobs = 500
    firm = rng.integers(25, size=nobs)
    cat = rng.integers(4, size=nobs)
    x1 = rng.standard_normal(nobs)
    x2 = np.exp(rng.standard_normal(nobs))
    slope = rng.standard_normal(nobs)
    firm_value = rng.standard_normal(25)[firm]
    y = 1.0 + x1 + np.log(x2) + x1**2 + firm_value + rng.standard_normal(nobs)
    return pd.DataFrame(
        {
            "y": y,
            "x1": x1,
            "x2": x2,
            "cat": pd.Categorical(cat),
            "firm": pd.Categorical(firm),
            "slope": slope,
            "firm_value": firm_value,
            "weights": rng.uniform(0.5, 1.5, size=nobs),
        }
    )


def assert_same_results(formula_res, direct_res):
    assert_series_equal(formula_res.params, direct_res.params)
    assert_frame_equal(formula_res.cov, direct_res.cov)
    assert_allclose(formula_res.rsquared, direct_res.rsquared)
    assert_allclose(formula_res.absorbed_rsquared, direct_res.absorbed_rsquared)
    assert_allclose(formula_res.s2, direct_res.s2)
    assert formula_res.nobs == direct_res.nobs


@pytest.mark.parametrize(
    ("absorb_kind", "use_interactions", "use_weights", "drop_absorbed"),
    [
        ("frame", False, False, False),
        ("interaction", False, False, False),
        ("frame", True, False, False),
        ("frame", False, True, False),
        ("frame", False, False, True),
    ],
)
def test_formula_equivalence(
    data, absorb_kind, use_interactions, use_weights, drop_absorbed
):
    formula = "y ~ 1 + x1 + np.log(x2) + I(x1 ** 2) + C(cat)"
    if drop_absorbed:
        formula += " + firm_value"
    absorb_frame = data[["firm"]]
    absorb = absorb_frame if absorb_kind == "frame" else Interaction(cat=absorb_frame)
    interactions = data[["cat", "slope"]] if use_interactions else None
    weights = data["weights"] if use_weights else None
    parser = IVFormulaParser(formula, data)
    direct = AbsorbingLS(
        parser.dependent,
        parser.exog,
        absorb=absorb,
        interactions=interactions,
        weights=weights,
        drop_absorbed=drop_absorbed,
    )
    mod = AbsorbingLS.from_formula(
        formula,
        data,
        absorb=absorb,
        interactions=interactions,
        weights=weights,
        drop_absorbed=drop_absorbed,
    )

    if drop_absorbed:
        with pytest.warns(AbsorbingEffectWarning):
            formula_res = mod.fit()
        with pytest.warns(AbsorbingEffectWarning):
            direct_res = direct.fit()
    else:
        formula_res = mod.fit()
        direct_res = direct.fit()

    assert_same_results(formula_res, direct_res)
    assert formula_res.params.index.tolist() == direct_res.params.index.tolist()
    assert mod.formula == formula


def test_formula_matches_independent_reference(data):
    categorical = pd.get_dummies(data["cat"], drop_first=True, dtype=float)
    categorical.columns = [f"C(cat)[T.{column}]" for column in categorical]
    exog = pd.DataFrame(
        {
            "Intercept": 1.0,
            "x1": data["x1"],
            "np.log(x2)": np.log(data["x2"]),
            "I(x1 ** 2)": data["x1"] ** 2,
        },
        index=data.index,
    ).join(categorical)
    direct_res = AbsorbingLS(data[["y"]], exog, absorb=data[["firm"]]).fit()
    formula_res = AbsorbingLS.from_formula(
        "y ~ 1 + x1 + np.log(x2) + I(x1 ** 2) + C(cat)",
        data,
        absorb=data[["firm"]],
    ).fit()

    assert_allclose(
        np.asarray(formula_res.params), np.asarray(direct_res.params), rtol=1e-8
    )
    assert_allclose(formula_res.cov.values, direct_res.cov.values, rtol=1e-8)
    assert formula_res.nobs == direct_res.nobs
    assert_allclose(formula_res.rsquared, direct_res.rsquared, rtol=1e-8)
    assert formula_res.params.index.tolist() == [
        "Intercept",
        "x1",
        "np.log(x2)",
        "I(x1 ** 2)",
        "C(cat)[T.1]",
        "C(cat)[T.2]",
        "C(cat)[T.3]",
    ]


def test_formula_intercept_column(data):
    formula_data = data.assign(x=data["x1"])
    assert AbsorbingLS.from_formula("y ~ x", formula_data).exog.cols == [
        "Intercept",
        "x",
    ]
    assert AbsorbingLS.from_formula("y ~ 0 + x", formula_data).exog.cols == ["x"]


def test_formula_without_exog(data):
    formula = "y ~ 0"
    absorb = data[["firm"]]
    formula_res = AbsorbingLS.from_formula(formula, data, absorb=absorb).fit()
    direct_res = AbsorbingLS(data[["y"]], None, absorb=absorb).fit()
    assert_same_results(formula_res, direct_res)


def test_formula_missing_values(data):
    data = data.copy()
    data.loc[[2, 19, 211], "x1"] = np.nan
    formula = "y ~ 1 + x1 + np.log(x2)"
    absorb = data[["firm"]]
    parser = IVFormulaParser(formula, data)
    with pytest.warns(MissingValueWarning, match="missing values"):
        formula_res = AbsorbingLS.from_formula(formula, data, absorb=absorb).fit()
    with pytest.warns(MissingValueWarning, match="missing values"):
        direct_res = AbsorbingLS(parser.dependent, parser.exog, absorb=absorb).fit()
    assert_same_results(formula_res, direct_res)
    assert formula_res.nobs == data.shape[0] - 3


def test_formula_rejects_endogenous_variables(data):
    with pytest.raises(ValueError, match="has no endogenous variables"):
        AbsorbingLS.from_formula("y ~ 1 + x1 + [x2 ~ slope]", data)


@pytest.mark.parametrize(
    "formula", ["y ~ 1 + x1 | firm", "y ~ x1 | firm | year", "y | z ~ x1"]
)
def test_formula_rejects_effect_syntax(data, formula):
    with pytest.raises(ValueError, match="Pass effects to absorb"):
        AbsorbingLS.from_formula(formula, data)


def test_formula_accepts_pipe_in_term(data):
    data = data.copy()
    index = data.index.to_numpy()
    data["a"] = (index % 2).astype(int)
    data["b"] = ((index // 2) % 2).astype(int)
    mod = AbsorbingLS.from_formula("y ~ 1 + x1 + I(a | b)", data, absorb=data[["firm"]])
    assert mod.exog.cols == ["Intercept", "x1", "I(a | b)"]


def test_formula_default_is_empty(data):
    assert AbsorbingLS(data[["y"]], data[["x1"]]).formula == ""
