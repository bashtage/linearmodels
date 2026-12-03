from itertools import product
import pickle

from formulaic.utils.context import capture_context
from formulaic.utils.layered_mapping import LayeredMapping
import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
from pandas import DataFrame, MultiIndex
from pandas.testing import assert_frame_equal
import pytest
from scipy.linalg import lstsq as sp_lstsq

from linearmodels.formula import (
    between_ols,
    fama_macbeth,
    first_difference_ols,
    panel_ols,
    pooled_ols,
    random_effects,
)
from linearmodels.panel.model import (
    BetweenOLS,
    FamaMacBeth,
    FirstDifferenceOLS,
    PanelFormulaParser,
    PanelOLS,
    PooledOLS,
    RandomEffects,
)
from linearmodels.shared.exceptions import MissingValueWarning
from linearmodels.tests._utility import warns_if_missing
from linearmodels.tests.panel._utility import datatypes, generate_data

PERC_MISSING = [0, 0.02, 0.10, 0.33]
TYPES = datatypes


@pytest.fixture(
    params=list(product(PERC_MISSING, TYPES)),
    ids=[str(int(100 * x[0])) + "-" + str(x[1]) for x in product(PERC_MISSING, TYPES)],
)
def data(request):
    missing, datatype = request.param
    return generate_data(missing, datatype, ntk=(91, 7, 5))


@pytest.fixture(params=["y ~ x1 + x2", "y ~ x0 + x1 + x2 + x3 + x4 "], scope="module")
def formula(request):
    return request.param


classes = [PooledOLS, BetweenOLS, FirstDifferenceOLS, RandomEffects, FamaMacBeth]
funcs = [pooled_ols, between_ols, first_difference_ols, random_effects, fama_macbeth]


@pytest.fixture(
    params=list(zip(classes, funcs, strict=False)), ids=[c.__name__ for c in classes]
)
def models(request):
    return request.param


@pytest.fixture(params=[True, False])
def effects(request):
    return request.param


def sigmoid(v):
    return np.exp(v) / (1 + np.exp(v))


def test_basic_formulas(data, models, formula):
    if not isinstance(data.y, DataFrame):
        return
    joined = data.x
    joined["y"] = data.y
    model, formula_func = models
    with warns_if_missing(joined):
        mod = model.from_formula(formula, joined)
    res = mod.fit()
    with warns_if_missing(joined):
        wmod = model.from_formula(formula, joined, weights=data.w)
    wres = wmod.fit()

    with warns_if_missing(joined):
        mod2 = formula_func(formula, joined)
    res2 = mod2.fit()
    assert_allclose(res.params, res2.params)

    parts = formula.split("~")
    variables = parts[1].replace(" 1 ", " const ").split("+")
    variables = [s.strip() for s in variables]
    x = data.x
    with warns_if_missing(data.y, x[variables]):
        res2 = model(data.y, x[variables]).fit()
    with warns_if_missing(data.y, x[variables]):
        wres2 = model(data.y, x[variables], weights=data.w).fit()
    assert_allclose(res.params, res2.params)
    assert_allclose(wres.params, wres2.params)
    assert isinstance(mod, model)
    assert mod.formula == formula

    if model is FirstDifferenceOLS:
        return

    formula = formula.split("~")
    formula[1] = " 1 + " + formula[1]
    formula = "~".join(formula)
    with warns_if_missing(joined):
        mod = model.from_formula(formula, joined)
    pmod = pickle.loads(pickle.dumps(mod))
    res = mod.fit()
    pres = pmod.fit()
    ppres = pickle.loads(pickle.dumps(pres))

    with warns_if_missing(joined):
        mod2 = formula_func(formula, joined)
    res2 = mod2.fit()
    assert_allclose(res.params, res2.params)
    assert_allclose(res.params, pres.params)
    assert_allclose(res.params, ppres.params)

    x["Intercept"] = 1.0
    variables = ["Intercept", *variables]
    with warns_if_missing(data.y, x[variables]):
        mod2 = model(data.y, x[variables])
    res2 = mod2.fit()
    assert_allclose(res.params, res2.params)
    assert mod.formula == formula


def test_basic_formulas_math_op(data, models, formula):
    if not isinstance(data.y, DataFrame):
        return
    joined = data.x
    joined["y"] = data.y
    formula = formula.replace("x0", "np.exp(x0)")
    formula = formula.replace("x1", "sigmoid(x1)")
    model, _ = models
    with warns_if_missing(joined):
        mod = model.from_formula(formula, joined)
    res = mod.fit()
    mod.predict(res.params, data=joined)
    pred = res.predict(data=joined)
    pred = pred.reindex(res.fitted_values.index)
    assert_allclose(pred.values, res.fitted_values.values)


def test_panel_ols_formulas_math_op(data):
    if not isinstance(data.y, DataFrame):
        return
    joined = data.x
    joined["y"] = data.y
    formula = "y ~ x1 + np.exp(x2)"
    with warns_if_missing(joined):
        mod = PanelOLS.from_formula(formula, joined)
    mod.fit()


def test_panel_ols_formula(data):
    if not isinstance(data.y, DataFrame):
        return
    joined = data.x
    joined["y"] = data.y
    formula = "y ~ x1 + x2"
    with warns_if_missing(joined):
        mod = PanelOLS.from_formula(formula, joined)
    assert mod.formula == formula

    formula = "y ~ x1 + x2 + EntityEffects"
    with warns_if_missing(joined):
        mod = PanelOLS.from_formula(formula, joined)
    assert mod.formula == formula
    assert mod.entity_effects is True
    assert mod.time_effects is False

    formula = "y ~ x1 + x2 + TimeEffects"
    with warns_if_missing(joined):
        mod = PanelOLS.from_formula(formula, joined)
    assert mod.formula == formula
    assert mod.time_effects is True
    assert mod.entity_effects is False

    formula = "y ~ x1 + EntityEffects + TimeEffects + x2 "
    with warns_if_missing(joined):
        mod = PanelOLS.from_formula(formula, joined)
    assert mod.formula == formula
    assert mod.entity_effects is True
    assert mod.time_effects is True
    with warns_if_missing(joined):
        mod2 = panel_ols(formula, joined)
    res = mod.fit()
    res2 = mod2.fit()
    assert_allclose(res.params, res2.params)

    formula = "y ~ x1 + EntityEffects + FixedEffects + x2 "
    with pytest.raises(ValueError, match=r"Cannot use both FixedEffects"):
        PanelOLS.from_formula(formula, joined)


def test_basic_formulas_predict(data, models, formula):
    if not isinstance(data.y, DataFrame):
        return
    joined = data.x
    joined["y"] = data.y
    model, formula_func = models
    with warns_if_missing(joined):
        mod = model.from_formula(formula, joined)
    res = mod.fit()
    pred = res.predict(data=joined)

    with warns_if_missing(joined):
        mod2 = formula_func(formula, joined)
    res2 = mod2.fit()
    pred2 = res2.predict(data=joined)
    assert_allclose(pred.values, pred2.values, atol=1e-8)

    parts = formula.split("~")
    variables = parts[1].replace(" 1 ", " const ").split("+")
    variables = [s.strip() for s in variables]
    x = data.x
    with warns_if_missing(data.y, x[variables]):
        res2 = model(data.y, x[variables]).fit()
    pred3 = res2.predict(x[variables])
    pred4 = res.predict(x[variables])
    assert_allclose(pred.values, pred3.values, atol=1e-8)
    assert_allclose(pred.values, pred4.values, atol=1e-8)

    if model is FirstDifferenceOLS:
        return

    formula = formula.split("~")
    formula[1] = " 1 + " + formula[1]
    formula = "~".join(formula)
    with warns_if_missing(joined):
        mod = model.from_formula(formula, joined)
    res = mod.fit()
    pred = res.predict(data=joined)

    x["Intercept"] = 1.0
    variables = ["Intercept", *variables]
    with warns_if_missing(data.y, x[variables]):
        mod2 = model(data.y, x[variables])
    res2 = mod2.fit()
    pred2 = res.predict(x[variables])
    pred3 = res2.predict(x[variables])
    assert_allclose(pred, pred2, atol=1e-8)
    assert_allclose(pred, pred3, atol=1e-8)


def test_formulas_predict_error(data, models, formula):
    if not isinstance(data.y, DataFrame):
        return
    joined = data.x
    joined["y"] = data.y
    model, _ = models
    with warns_if_missing(joined):
        mod = model.from_formula(formula, joined)
    res = mod.fit()
    with pytest.raises(ValueError, match=r"Predictions can only be constructed"):
        res.predict(joined, data=joined)
    with pytest.raises(ValueError, match=r"Predictions can only be constructed"):
        mod.predict(params=res.params, exog=joined, data=joined)

    parts = formula.split("~")
    variables = parts[1].replace(" 1 ", " const ").split("+")
    variables = [s.strip() for s in variables]
    x = data.x
    with warns_if_missing(data.y, x[variables]):
        res = model(data.y, x[variables]).fit()
    with pytest.raises(ValueError, match=r"Unable to use data when the"):
        res.predict(data=joined)


def test_parser(data, formula, effects):
    if not isinstance(data.y, DataFrame):
        return
    if effects:
        formula += " + EntityEffects + TimeEffects"
    joined = data.x
    joined["y"] = data.y
    parser = PanelFormulaParser(formula, joined)
    dep, exog = parser.data
    assert_frame_equal(parser.dependent, dep)
    assert_frame_equal(parser.exog, exog)
    parser.eval_env = 3
    assert parser.eval_env == 3
    parser.eval_env = 2
    assert parser.eval_env == 2
    assert parser.entity_effect == ("EntityEffects" in formula)
    assert parser.time_effect == ("TimeEffects" in formula)

    formula += " + FixedEffects "
    if effects:
        with pytest.raises(ValueError, match=r"Cannot use both FixedEffects"):
            PanelFormulaParser(formula, joined)
    else:
        parser = PanelFormulaParser(formula, joined)
        assert parser.entity_effect


def test_parser_context_eval_env(data):
    joined = data.x
    if isinstance(data.x, np.ndarray):
        pytest.skip("Cannot test with numpy arrays")

    joined["y"] = data.y
    context = capture_context(0)
    parser = PanelFormulaParser("y ~ x1 + np.exp(x2)", joined, eval_env=1)
    assert parser.eval_env == 1
    assert isinstance(parser.exog, pd.DataFrame)
    ctx = parser.context
    assert isinstance(ctx, LayeredMapping)
    parser.context = context
    assert parser.context is context

    parser = PanelFormulaParser("y ~ x1 + np.exp(x2)", joined, context=context)
    assert isinstance(parser.exog, pd.DataFrame)
    assert parser.context is context
    assert parser.eval_env == 2
    parser.eval_env = 1
    assert parser.eval_env == 1
    assert isinstance(parser.exog, pd.DataFrame)


def test_formulas_rank_check(data, models, formula):
    if not isinstance(data.y, DataFrame):
        return
    joined = data.x
    joined["y"] = data.y
    model, _ = models
    with warns_if_missing(joined):
        mod = model.from_formula(formula, joined)
    y = mod.dependent.dataframe.copy()
    x = mod.exog.dataframe.copy()

    def _mr(z):
        return sp_lstsq(z, np.ones(z.shape[0]), lapack_driver="gelsy")[2]

    while _mr(x) == x.shape[1]:
        x.iloc[:, -1] /= 10
    for col in x:
        joined[col] = x[col]
    with pytest.raises(ValueError, match=r"exog does not have"):
        with warns_if_missing(joined):
            model.from_formula(formula, joined)
    with pytest.raises(ValueError, match=r"exog does not have"):
        with warns_if_missing(joined):
            model.from_formula(formula, joined, check_rank=True)
    with pytest.raises(ValueError, match=r"exog does not have"):
        model(y, x)
    with pytest.raises(ValueError, match=r"exog does not have"):
        model(y, x, check_rank=True)

    if model == FamaMacBeth:
        # FMB has tighter checks that cannot be disabled
        return

    # The regressors do not contain a constant, whether or not they have full rank,
    # and so first differences do not reject them either
    with warns_if_missing(joined):
        mod = model.from_formula(formula, joined, check_rank=False)
    res = mod.fit()
    assert isinstance(res.summary.as_text(), str)
    mod = model(y, x, check_rank=False)
    res = mod.fit()
    assert isinstance(res.summary.as_text(), str)


def test_escaped_variable_name():
    data = DataFrame({"var a": np.arange(20 * 5)})
    data.index = MultiIndex.from_product(
        [np.arange(20), np.arange(5)], names=["entity", "time"]
    )
    mod = PanelOLS.from_formula("`var a` ~ 1", data=data)
    res = mod.fit()
    assert_allclose(res.params, data.mean(axis=0))


def test_missing_categorical_value_is_dropped():
    rng = np.random.default_rng(0)
    index = MultiIndex.from_product([range(20), range(6)], names=["entity", "time"])
    df = DataFrame(
        {
            "x": rng.standard_normal(120),
            "g": rng.choice(["a", "b", "c"], 120).astype(object),
        },
        index=index,
    )
    df["y"] = df["x"] + df["g"].map({"a": 0.0, "b": 1.0, "c": 2.0})
    df["y"] += rng.standard_normal(120)
    df.iloc[[3, 50, 90], df.columns.get_loc("g")] = None
    with pytest.warns(MissingValueWarning, match="missing values"):
        mod = PooledOLS.from_formula("y ~ 1 + x + C(g)", df)
    expected = PooledOLS.from_formula("y ~ 1 + x + C(g)", df.dropna()).fit()
    res = mod.fit()
    assert res.nobs == 117
    assert_allclose(res.params, expected.params, rtol=1e-10)
