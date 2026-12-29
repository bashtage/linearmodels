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
from linearmodels.panel.utility import AbsorbingEffectWarning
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


@pytest.mark.parametrize("const", [False, True])
@pytest.mark.parametrize(
    ("effects", "absorbed_col"),
    [
        ("EntityEffects", "entity_const"),
        ("TimeEffects", "time_const"),
        ("EntityEffects + TimeEffects", "both_absorbed"),
    ],
)
def test_panel_ols_formula_drop_absorbed_predict(const, effects, absorbed_col):
    rng = np.random.default_rng(42)
    nentity, ntime = 15, 6
    index = MultiIndex.from_product(
        [np.arange(nentity), np.arange(ntime)], names=["entity", "time"]
    )
    entity_val = rng.standard_normal(nentity)[index.codes[0]]
    time_val = rng.standard_normal(ntime)[index.codes[1]]
    x1 = rng.standard_normal(len(index))
    x2 = rng.standard_normal(len(index))
    y = 0.7 * x1 - 0.4 * x2 + entity_val + time_val + rng.standard_normal(len(index))
    df = DataFrame(
        {
            "y": y,
            "x1": x1,
            "x2": x2,
            "entity_const": entity_val,
            "time_const": time_val,
            "both_absorbed": entity_val + time_val,
        },
        index=index,
    )

    intercept = "1 + " if const else ""
    formula = f"y ~ {intercept}x1 + {absorbed_col} + x2 + {effects}"
    ref_formula = f"y ~ {intercept}x1 + x2 + {effects}"

    mod = PanelOLS.from_formula(formula, df, drop_absorbed=True)
    with pytest.warns(AbsorbingEffectWarning, match=absorbed_col):
        res = mod.fit()
    ref = PanelOLS.from_formula(ref_formula, df).fit()

    expected_vars = (["Intercept"] if const else []) + ["x1", "x2"]
    assert list(res.params.index) == expected_vars
    assert_allclose(res.params, ref.params, rtol=1e-10)

    # In-sample prediction via data=
    in_sample = res.predict(data=df)
    assert_allclose(in_sample.values, res.fitted_values.values, rtol=1e-10)
    assert_frame_equal(in_sample, ref.predict(data=df), atol=1e-10, rtol=1e-10)

    # Out-of-sample prediction via data= (without dependent column)
    new_index = MultiIndex.from_product(
        [np.arange(nentity, nentity + 4), np.arange(ntime, ntime + 3)],
        names=["entity", "time"],
    )
    new_df = DataFrame(
        {
            "x1": rng.standard_normal(len(new_index)),
            "x2": rng.standard_normal(len(new_index)),
            "entity_const": rng.standard_normal(len(new_index)),
            "time_const": rng.standard_normal(len(new_index)),
            "both_absorbed": rng.standard_normal(len(new_index)),
        },
        index=new_index,
    )
    oos = res.predict(data=new_df)
    ref_oos = ref.predict(data=new_df)
    assert_frame_equal(oos, ref_oos, atol=1e-10, rtol=1e-10)

    # Direct model.predict with Series and ndarray params
    assert_frame_equal(mod.predict(res.params, data=new_df), ref_oos, atol=1e-10)
    assert_frame_equal(
        mod.predict(res.params.to_numpy(), data=new_df), ref_oos, atol=1e-10
    )

    # Out-of-sample prediction via exog= with retained columns still agrees
    new_exog = new_df[["x1", "x2"]].copy()
    if const:
        new_exog.insert(0, "Intercept", 1.0)
    assert_frame_equal(res.predict(exog=new_exog), ref_oos, atol=1e-10, rtol=1e-10)


def test_panel_ols_formula_drop_absorbed_predict_categorical_and_transform():
    rng = np.random.default_rng(123)
    nentity, ntime = 12, 5
    index = MultiIndex.from_product(
        [np.arange(nentity), np.arange(ntime)], names=["entity", "time"]
    )
    groups = np.array(["a", "b", "c"])[index.codes[0] % 3]
    x1 = rng.standard_normal(len(index))
    entity_val = rng.standard_normal(nentity)[index.codes[0]]
    y = 1.2 * x1 + entity_val + rng.standard_normal(len(index))
    df = DataFrame({"y": y, "x1": x1, "entity_cat": groups}, index=index)

    mod = PanelOLS.from_formula(
        "y ~ 1 + center(x1) + C(entity_cat) + EntityEffects", df, drop_absorbed=True
    )
    with pytest.warns(AbsorbingEffectWarning, match=r"C\(entity_cat\)"):
        res = mod.fit()
    ref = PanelOLS.from_formula("y ~ 1 + center(x1) + EntityEffects", df).fit()

    assert list(res.params.index) == ["Intercept", "center(x1)"]
    assert_allclose(res.predict(data=df).values, res.fitted_values.values, rtol=1e-10)

    new_index = MultiIndex.from_product(
        [np.arange(nentity, nentity + 3), np.arange(ntime, ntime + 2)],
        names=["entity", "time"],
    )
    new_df = DataFrame(
        {
            "x1": rng.standard_normal(len(new_index)),
            "entity_cat": np.array(["a", "b", "c"])[np.arange(len(new_index)) % 3],
        },
        index=new_index,
    )
    assert_frame_equal(
        res.predict(data=new_df), ref.predict(data=new_df), atol=1e-10, rtol=1e-10
    )


def test_panel_ols_formula_drop_absorbed_predict_validation():
    rng = np.random.default_rng(7)
    nentity, ntime = 10, 5
    index = MultiIndex.from_product(
        [np.arange(nentity), np.arange(ntime)], names=["entity", "time"]
    )
    entity_val = rng.standard_normal(nentity)[index.codes[0]]
    df = DataFrame(
        {
            "y": rng.standard_normal(len(index)),
            "x1": rng.standard_normal(len(index)),
            "x2": rng.standard_normal(len(index)),
            "absorbed": entity_val,
        },
        index=index,
    )

    mod = PanelOLS.from_formula(
        "y ~ 1 + x1 + absorbed + EntityEffects", df, drop_absorbed=True
    )
    with pytest.warns(AbsorbingEffectWarning, match="absorbed"):
        res = mod.fit()

    # Passing full pre-drop exog matrix directly must still raise
    full_exog = df[["x1", "absorbed"]].copy()
    full_exog.insert(0, "Intercept", 1.0)
    with pytest.raises(ValueError, match=r"exog does not have the correct number"):
        res.predict(exog=full_exog)

    # Mismatched params lengths with data= must still raise
    with pytest.raises(ValueError, match=r"exog does not have the correct number"):
        mod.predict(np.ones(3), data=df)
    with pytest.raises(ValueError, match=r"exog does not have the correct number"):
        mod.predict(np.ones(1), data=df)
    with pytest.raises(ValueError, match=r"exog does not have the correct number"):
        mod.predict(pd.Series([1.0], index=["x1"]), data=df)

    # When no variables were absorbed, a subset Series of params must still raise
    ref_mod = PanelOLS.from_formula("y ~ 1 + x1 + x2 + EntityEffects", df)
    ref_mod.fit()
    with pytest.raises(ValueError, match=r"exog does not have the correct number"):
        ref_mod.predict(pd.Series([1.0, 2.0], index=["Intercept", "x1"]), data=df)
