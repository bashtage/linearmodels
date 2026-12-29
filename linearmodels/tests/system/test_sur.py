from linearmodels.compat.scipy import csc_array, lil_array

from collections.abc import Mapping
from itertools import product
import warnings

import numpy as np
from numpy.testing import assert_allclose
from pandas import DataFrame, Series, concat
from pandas.testing import assert_frame_equal, assert_series_equal
import pytest
from scipy.sparse.linalg import inv as spinv
import scipy.stats
import statsmodels.api as sm

from linearmodels.iv.model import _OLS as OLS
from linearmodels.shared.exceptions import MissingValueWarning
from linearmodels.shared.hypotheses import InvalidTestStatistic, WaldTestStatistic
from linearmodels.shared.utility import AttrDict
from linearmodels.system._utility import (
    blocked_column_product,
    blocked_diag_product,
    inv_matrix_sqrt,
)
from linearmodels.system.model import IV3SLS, SUR, IVSystemGMM
from linearmodels.tests._utility import warns_if_missing
from linearmodels.tests.system._utility import (
    generate_data,
    simple_sur,
    weighted_fit_measures,
)

p = [3, [1, 2, 3, 4, 5, 5, 4, 3, 2, 1]]
const = [True, False]
rho = [0.8, 0.0]
common_exog = [True, False]
included_weights = [True, False]
output_dict = [True, False]
params = list(product(p, const, rho, common_exog, included_weights, output_dict))


def gen_id(param):
    idstr = "homo" if isinstance(param[0], list) else "hetero"
    idstr += "-const" if param[1] else ""
    idstr += "-correl" if param[2] != 0 else ""
    idstr += "-common" if param[3] else ""
    idstr += "-weights" if param[4] else ""
    idstr += "-dist" if param[5] else "-tuple"
    return idstr


ids = [gen_id(param) for param in params]


def check_results(res1, res2):
    assert_allclose(res1.params, res2.params)
    assert_allclose(res1.rsquared, res2.rsquared)
    assert_allclose(res1.cov, res2.cov)
    assert_allclose(res1.pvalues, res2.pvalues, atol=1e-6)
    assert_allclose(res1.resids, res2.resids)
    assert_allclose(res1.wresids, res2.wresids)
    assert_allclose(res1.tstats, res2.tstats)
    assert_allclose(res1.std_errors, res2.std_errors)
    if hasattr(res1, "rsquared_adj"):
        assert_allclose(res1.rsquared_adj, res2.rsquared_adj)
    if hasattr(res1, "f_statistic"):
        assert_allclose(res1.f_statistic.stat, res2.f_statistic.stat)
        if res2.f_statistic.df_denom is None:
            # Do not test case of F dist due to DOF differences
            assert_allclose(res1.f_statistic.pval, res2.f_statistic.pval)


def get_res(res):
    d = filter(lambda s: not s.startswith("_"), dir(res))
    for attr in d:
        value = getattr(res, attr)
        if isinstance(value, Mapping):
            for key in value:
                get_res(value[key])


@pytest.fixture(params=params, ids=ids)
def data(request):
    p, const, rho, common_exog, included_weights, output_dict = request.param
    if common_exog and isinstance(p, list):
        p = 3
    return generate_data(
        p=p,
        const=const,
        rho=rho,
        common_exog=common_exog,
        included_weights=included_weights,
        output_dict=output_dict,
    )


@pytest.fixture(scope="module", params=[0, 0.1])
def missing_data(request):
    eqns = generate_data()
    np.random.seed(12345)
    missing = np.random.random_sample(500)
    missing = missing < request.param
    for key in eqns:
        eqns[key]["dependent"][missing] = np.nan
    return eqns


mvreg_params = list(product(const, rho, included_weights))


def mvreg_gen_id(param):
    idstr = "const" if param[0] else ""
    idstr += "-correl" if param[1] != 0 else ""
    idstr += "-weights" if param[2] else ""
    return idstr


mvreg_ids = [mvreg_gen_id(param) for param in mvreg_params]


@pytest.fixture(scope="module", params=mvreg_params, ids=mvreg_ids)
def mvreg_data(request):
    const, rho, included_weights = request.param
    values = generate_data(
        const=const, rho=rho, common_exog=True, included_weights=included_weights
    )
    dep = []
    for key in values:
        exog = values[key]["exog"]
        dep.append(values[key]["dependent"])
    return np.hstack(dep), exog


kernels = ["bartlett", "newey-west", "parzen", "gallant", "qs", "andrews"]
bandwidths = [None, 0, 10]
debiased = [True, False]
kernel_params = list(product(kernels, bandwidths, debiased))
kernel_ids = [
    p[0] + ", BW: " + str(p[1]) + ", Debiased: " + str(p[2]) for p in kernel_params
]


@pytest.fixture(params=kernel_params, ids=kernel_ids)
def kernel_options(request):
    return {
        "kernel": request.param[0],
        "bandwidth": request.param[1],
        "debiased": request.param[2],
    }


@pytest.mark.smoke
def test_smoke(data):
    mod = SUR(data)
    mod.fit()
    mod.fit(cov_type="unadjusted")
    mod.fit(cov_type="unadjusted", method="ols")
    res = mod.fit(full_cov=False)

    get_res(res)


def test_errors():
    with pytest.raises(TypeError, match=r"equations must be a dictionary-like"):
        SUR([])
    with pytest.raises(TypeError, match=r"Contents of each equation must be either"):
        SUR({"a": "absde", "b": 12345})

    moddata = {
        "a": {
            "dependent": np.random.standard_normal((100, 1)),
            "exog": np.random.standard_normal((100, 5)),
        }
    }
    mod = SUR(moddata)
    with pytest.raises(ValueError, match=r"Unknown cov_type"):
        mod.fit(cov_type="unknown")

    moddata = {
        "a": {
            "dependent": np.random.standard_normal((100, 1)),
            "exog": np.random.standard_normal((101, 5)),
        }
    }
    with pytest.raises(ValueError, match=r"Array required to have"):
        SUR(moddata)

    moddata = {
        "a": {
            "dependent": np.random.standard_normal((10, 1)),
            "exog": np.random.standard_normal((10, 20)),
        }
    }
    with pytest.raises(ValueError, match=r"Fewer observations than variables"):
        SUR(moddata)

    x = np.random.standard_normal((100, 2))
    x = np.c_[x, x]
    moddata = {"a": {"dependent": np.random.standard_normal((100, 1)), "exog": x}}
    with pytest.raises(ValueError, match=r"Equation `a` regressor array"):
        SUR(moddata)


def test_unknown_equation_type_message():
    with pytest.raises(TypeError, match=r"equations\[a\] was <class 'str'>"):
        SUR({"a": "absde", "b": 12345})


@pytest.mark.parametrize("bad", [0.0, -1.0, np.inf, -np.inf])
def test_weights_not_strictly_positive(bad):
    eqns = generate_data(k=2, p=2, included_weights=True)
    eqns["equ.1"]["weights"] = eqns["equ.1"]["weights"].copy()
    eqns["equ.1"]["weights"][3] = bad
    with pytest.raises(
        ValueError, match=r"weights in equation 'equ.1' must be strictly"
    ):
        SUR(eqns)


def test_weights_missing_dropped():
    eqns = generate_data(k=2, p=2, included_weights=True)
    eqns["equ.1"]["weights"] = eqns["equ.1"]["weights"].copy()
    eqns["equ.1"]["weights"][3] = np.nan
    with pytest.warns(MissingValueWarning):
        mod = SUR(eqns)
    assert mod._y[0].shape[0] == eqns["equ.0"]["dependent"].shape[0] - 1


@pytest.mark.smoke
def test_mv_reg_smoke(mvreg_data):
    dependent, exog = mvreg_data
    mod = SUR.multivariate_ls(dependent, exog)
    mod.fit()
    mod.fit(cov_type="unadjusted")
    res = mod.fit(cov_type="unadjusted", method="ols")
    assert res.method == "OLS"
    res = mod.fit(full_cov=False)

    get_res(res)


def test_formula():
    data = DataFrame(
        np.random.standard_normal((500, 4)), columns=["y1", "y2", "x1", "x2"]
    )
    formula = {"eq1": "y1 ~ 1 + x1", "eq2": "y2 ~ 1 + x2"}
    mod = SUR.from_formula(formula, data)
    mod.fit()

    formula = "{y1 ~ 1 + x1} {y2 ~ 1 + x2}"
    mod = SUR.from_formula(formula, data)
    mod.fit(cov_type="heteroskedastic")

    formula = """
    {y1 ~ 1 + x1}
    {y2 ~ 1 + x2}
    """
    mod = SUR.from_formula(formula, data)
    mod.fit(cov_type="heteroskedastic")

    formula = """
    {eq.a:y1 ~ 1 + x1}
    {second: y2 ~ 1 + x2}
    """
    mod = SUR.from_formula(formula, data)
    res = mod.fit(cov_type="heteroskedastic")
    assert "eq.a" in res.equation_labels
    assert "second" in res.equation_labels


# TODO: Implement weights
# TODO: 1. MV OLS and OLS (weighted) homo and hetero
# TODO: Implement observation dropping and check


def test_mv_ols_equivalence(mvreg_data):
    dependent, exog = mvreg_data
    mod = SUR.multivariate_ls(dependent, exog)
    res = mod.fit(cov_type="unadjusted")
    keys = res.equation_labels
    assert res.method == "OLS"

    for i in range(dependent.shape[1]):
        ols_mod = OLS(dependent[:, i], exog)
        ols_res = ols_mod.fit(cov_type="unadjusted", debiased=False)
        mv_res = res.equations[keys[i]]
        assert mv_res.method == "OLS"
        check_results(mv_res, ols_res)


def test_mv_ols_equivalence_robust(mvreg_data):
    dependent, exog = mvreg_data
    mod = SUR.multivariate_ls(dependent, exog)
    res = mod.fit(cov_type="robust")
    keys = res.equation_labels

    for i in range(dependent.shape[1]):
        ols_mod = OLS(dependent[:, i], exog)
        ols_res = ols_mod.fit(cov_type="robust", debiased=False)
        mv_res = res.equations[keys[i]]
        check_results(mv_res, ols_res)


def test_mv_ols_equivalence_debiased(mvreg_data):
    dependent, exog = mvreg_data
    mod = SUR.multivariate_ls(dependent, exog)
    res = mod.fit(cov_type="unadjusted", debiased=True)
    keys = res.equation_labels

    for i in range(dependent.shape[1]):
        ols_mod = OLS(dependent[:, i], exog)
        ols_res = ols_mod.fit(cov_type="unadjusted", debiased=True)
        mv_res = res.equations[keys[i]]
        check_results(mv_res, ols_res)


def test_mv_ols_equivalence_hetero_debiased(mvreg_data):
    dependent, exog = mvreg_data
    mod = SUR.multivariate_ls(dependent, exog)
    res = mod.fit(cov_type="robust", debiased=True)
    keys = res.equation_labels

    for i in range(dependent.shape[1]):
        ols_mod = OLS(dependent[:, i], exog)
        ols_res = ols_mod.fit(cov_type="robust", debiased=True)
        mv_res = res.equations[keys[i]]
        check_results(mv_res, ols_res)


def test_gls_eye_mv_ols_equiv(mvreg_data):
    dependent, exog = mvreg_data
    mv_mod = SUR.multivariate_ls(dependent, exog)
    mv_res = mv_mod.fit()
    keys = mv_res.equation_labels

    ad = AttrDict()
    for i in range(dependent.shape[1]):
        key = f"dependent.{i}"
        df = DataFrame(dependent[:, [i]], columns=[key])
        ad[key] = {"dependent": df, "exog": exog.copy()}
    gls_mod = SUR(ad, sigma=np.eye(len(ad)))
    gls_res = gls_mod.fit(method="gls")
    check_results(mv_res, gls_res)

    for i in range(dependent.shape[1]):
        mv_res_eq = mv_res.equations[keys[i]]
        gls_res_eq = gls_res.equations[keys[i]]
        check_results(mv_res_eq, gls_res_eq)

    mv_res = mv_mod.fit(cov_type="robust")
    gls_res = gls_mod.fit(cov_type="robust", method="gls")
    check_results(mv_res, gls_res)

    for i in range(dependent.shape[1]):
        mv_res_eq = mv_res.equations[keys[i]]
        gls_res_eq = gls_res.equations[keys[i]]
        check_results(mv_res_eq, gls_res_eq)

    mv_res = mv_mod.fit(cov_type="robust", debiased=True)
    gls_res = gls_mod.fit(cov_type="robust", method="gls", debiased=True)
    check_results(mv_res, gls_res)

    for i in range(dependent.shape[1]):
        mv_res_eq = mv_res.equations[keys[i]]
        gls_res_eq = gls_res.equations[keys[i]]
        check_results(mv_res_eq, gls_res_eq)


def test_gls_without_mv_ols_equiv(mvreg_data):
    dependent, exog = mvreg_data
    mv_mod = SUR.multivariate_ls(dependent, exog)
    mv_res = mv_mod.fit()
    keys = mv_res.equation_labels

    ad = AttrDict()
    for i in range(dependent.shape[1]):
        key = f"dependent.{i}"
        df = DataFrame(dependent[:, [i]], columns=[key])
        ad[key] = {"dependent": df, "exog": exog.copy()}
    gls_mod = SUR(ad)
    gls_res = gls_mod.fit(method="ols")
    check_results(mv_res, gls_res)

    for i in range(dependent.shape[1]):
        mv_res_eq = mv_res.equations[keys[i]]
        gls_res_eq = gls_res.equations[keys[i]]
        check_results(mv_res_eq, gls_res_eq)

    mv_res = mv_mod.fit(cov_type="robust")
    gls_res = gls_mod.fit(cov_type="robust", method="ols")
    check_results(mv_res, gls_res)

    for i in range(dependent.shape[1]):
        mv_res_eq = mv_res.equations[keys[i]]
        gls_res_eq = gls_res.equations[keys[i]]
        check_results(mv_res_eq, gls_res_eq)

    mv_res = mv_mod.fit(cov_type="robust", debiased=True)
    gls_res = gls_mod.fit(cov_type="robust", method="ols", debiased=True)
    check_results(mv_res, gls_res)

    for i in range(dependent.shape[1]):
        mv_res_eq = mv_res.equations[keys[i]]
        gls_res_eq = gls_res.equations[keys[i]]
        check_results(mv_res_eq, gls_res_eq)


def test_ols_against_gls(data):
    mod = SUR(data)
    res = mod.fit(method="gls")
    if isinstance(data[next(iter(data.keys()))], dict):
        predictions = mod.predict(res.params, equations=data)
        predictions2 = mod.predict(np.asarray(res.params)[:, None], equations=data)
        assert_allclose(predictions, predictions2)
    sigma = res.sigma
    sigma_m12 = inv_matrix_sqrt(np.asarray(sigma))
    key = next(iter(data.keys()))

    if isinstance(data[key], Mapping):
        y = [data[key]["dependent"] for key in data]
        x = [data[key]["exog"] for key in data]
        try:
            w = [data[key]["weights"] for key in data]
        except KeyError:
            w = [np.ones_like(data[key]["dependent"]) for key in data]
    else:
        y = [data[key][0] for key in data]
        x = [data[key][1] for key in data]
        try:
            w = [data[key][2] for key in data]
        except IndexError:
            w = [np.ones_like(data[key][0]) for key in data]

    wy = [_y * np.sqrt(_w / _w.mean()) for _y, _w in zip(y, w, strict=False)]
    wx = [_x * np.sqrt(_w / _w.mean()) for _x, _w in zip(x, w, strict=False)]

    wy = blocked_column_product(wy, sigma_m12)
    wx = blocked_diag_product(wx, sigma_m12)

    ols_res = OLS(wy, wx).fit(debiased=False)
    assert_allclose(res.params, ols_res.params)


def test_constraint_setting(data):
    mod = SUR(data)
    pn = mod.param_names
    c = Series(np.zeros(len(pn)), index=pn)
    c1 = c.copy()
    c1.iloc[::7] = 1
    c2 = c.copy()
    c2.iloc[::11] = 1
    r = concat([c1, c2], axis=1).T
    q = Series([0, 1], index=r.index)

    mod.add_constraints(r)
    mod.fit(method="ols")
    res = mod.fit(method="ols", cov_type="unadjusted")
    assert_allclose(r.values @ res.params.values[:, None], np.zeros((2, 1)), atol=1e-8)
    mod.fit(method="gls")
    res = mod.fit(method="gls", cov_type="unadjusted")
    assert_allclose(r.values @ res.params.values[:, None], np.zeros((2, 1)), atol=1e-8)

    mod.add_constraints(r, q)
    res = mod.fit(method="ols")
    assert_allclose(r.values @ res.params.values[:, None], q.values[:, None], atol=1e-8)
    res = mod.fit(method="gls")
    assert_allclose(r.values @ res.params.values[:, None], q.values[:, None], atol=1e-8)


def test_invalid_constraints(data):
    # 1. Wrong types
    mod = SUR(data)
    pn = mod.param_names
    c = Series(np.zeros(len(pn)), index=pn)
    c1 = c.copy()
    c1.iloc[::7] = 1
    c2 = c.copy()
    c2.iloc[::11] = 1
    r = concat([c1, c2], axis=1).T
    q = Series([0, 1], index=r.index)
    with pytest.raises(TypeError, match=r"r must be a DataFram"):
        mod.add_constraints(r.values)
    with pytest.raises(TypeError, match=r"q must be a Series"):
        mod.add_constraints(r, q.values)

    # 2. Wrong shape
    with pytest.raises(ValueError, match=r"r is incompatible with the"):
        mod.add_constraints(r.iloc[:, :-2])
    with pytest.raises(ValueError, match=r"Constraint inputs are not shape"):
        mod.add_constraints(r, q.iloc[:-1])

    # 3. Redundant constraint
    r = concat([c1, c1], axis=1).T
    with pytest.raises(ValueError, match=r"Constraints must be non-redundant"):
        mod.add_constraints(r)

    # 4. Infeasible constraint
    with pytest.raises(ValueError, match=r"One or more constraints are"):
        mod.add_constraints(r, q)


def test_contrains_reset(data):
    mod = SUR(data)
    pn = mod.param_names
    c = Series(np.zeros(len(pn)), index=pn)
    c1 = c.copy()
    c1.iloc[::7] = 1
    c2 = c.copy()
    c2.iloc[::11] = 1
    r = concat([c1, c2], axis=1).T
    q = Series([0, 1], index=r.index)
    mod.add_constraints(r, q)
    cons = mod.constraints
    assert_allclose(np.asarray(cons.r), np.asarray(r))
    assert_allclose(np.asarray(cons.q), np.asarray(q))
    mod.reset_constraints()
    cons = mod.constraints
    assert cons is None


def test_missing(data):
    primes = [11, 13, 17, 19, 23]
    for i, key in enumerate(data):
        if isinstance(data[key], Mapping):
            data[key]["dependent"][:: primes[i % 5]] = np.nan
        else:
            data[key][0][:: primes[i % 5]] = np.nan

    with warnings.catch_warnings(record=True) as w:
        SUR(data)
        assert len(w) == 1
        assert "missing" in w[0].message.args[0]


def test_formula_errors():
    data = DataFrame(
        np.random.standard_normal((500, 4)), columns=["y1", "y2", "x1", "x2"]
    )
    with pytest.raises(TypeError, match=r"formula must be a string"):
        SUR.from_formula(np.ones(10), data)


def test_formula_repeated_key():
    data = DataFrame(
        np.random.standard_normal((500, 4)), columns=["y1", "y2", "x1", "x2"]
    )

    formula = """
    {first:y1 ~ 1 + x1}
    {first: y2 ~ 1 + x2}
    """
    mod = SUR.from_formula(formula, data)
    res = mod.fit()
    assert "first" in res.equation_labels
    assert "first.0" in res.equation_labels


def test_formula_weights():
    data = DataFrame(
        np.random.standard_normal((500, 4)), columns=["y1", "y2", "x1", "x2"]
    )
    weights = DataFrame(np.random.chisquare(5, (500, 2)), columns=["eq1", "eq2"])
    formula = {"eq1": "y1 ~ 1 + x1", "eq2": "y2 ~ 1 + x1"}
    mod = SUR.from_formula(formula, data, weights=weights)
    mod.fit()
    expected = weights.values[:, [0]]
    assert_allclose(mod._w[0], expected / expected.mean())
    expected = weights.values[:, [1]]
    assert_allclose(mod._w[1], expected / expected.mean())

    formula = "{y1 ~ 1 + x1} {y2 ~ 1 + x2}"
    weights = DataFrame(np.random.chisquare(5, (500, 2)), columns=["y1", "y2"])
    mod = SUR.from_formula(formula, data, weights=weights)
    mod.fit()
    expected = weights.values[:, [0]]
    assert_allclose(mod._w[0], expected / expected.mean())
    expected = weights.values[:, [1]]
    assert_allclose(mod._w[1], expected / expected.mean())


def test_formula_partial_weights():
    data = DataFrame(
        np.random.standard_normal((500, 4)), columns=["y1", "y2", "x1", "x2"]
    )
    weights = DataFrame(np.random.chisquare(5, (500, 1)), columns=["eq2"])
    formula = {"eq1": "y1 ~ 1 + x1", "eq2": "y2 ~ 1 + x1"}
    with warnings.catch_warnings(record=True) as w:
        mod = SUR.from_formula(formula, data, weights=weights)
        assert len(w) == 1
        assert "Weights" in w[0].message.args[0]
        assert "eq1" in w[0].message.args[0]
        assert "eq2" not in w[0].message.args[0]
    mod.fit()
    expected = np.ones((500, 1))
    assert_allclose(mod._w[0], expected / expected.mean())
    expected = weights.values[:, [0]]
    assert_allclose(mod._w[1], expected / expected.mean())

    formula = "{y1 ~ 1 + x1} {y2 ~ 1 + x2}"
    weights = DataFrame(np.random.chisquare(5, (500, 1)), columns=["y2"])
    with warnings.catch_warnings(record=True) as w:
        mod = SUR.from_formula(formula, data, weights=weights)
        assert len(w) == 1
        assert "y1" in w[0].message.args[0]
        assert "y2" not in w[0].message.args[0]

    expected = np.ones((500, 1))
    assert_allclose(mod._w[0], expected / expected.mean())
    expected = weights.values[:, [0]]
    assert_allclose(mod._w[1], expected / expected.mean())


def test_invalid_equation_labels(data):
    data = {i: data[key] for i, key in enumerate(data)}
    with pytest.raises(ValueError, match=r"Equation labels \(keys\)"):
        SUR(data)


def test_against_direct_model(data):
    keys = list(data.keys())
    if not isinstance(data[keys[0]], Mapping):
        return
    if "weights" in data[keys[0]]:
        return
    y = []
    x = []
    data_copy = {}
    for i in range(min(3, len(data))):
        data_copy[keys[i]] = data[keys[i]]
        y.append(data[keys[i]]["dependent"])
        x.append(data[keys[i]]["exog"])

    direct = simple_sur(y, x)
    mod = SUR(data_copy)
    res = mod.fit(method="ols")
    assert_allclose(res.params.values[:, None], direct.beta0)

    res = mod.fit(method="gls")
    assert_allclose(res.params.values[:, None], direct.beta1)


def test_restricted_f_statistic():
    data = generate_data(k=2, p=2)
    mod = SUR(data)
    r = DataFrame(np.zeros((1, 6)), columns=mod.param_names)
    r.iloc[0, 1] = 1.0
    mod.add_constraints(r)
    res = mod.fit()
    eqn = res.equations[res.equation_labels[0]]
    assert isinstance(eqn.f_statistic, InvalidTestStatistic)


def test_model_repr(data):
    mod = SUR(data)
    mod_repr = mod.__repr__()
    assert str(len(data)) in mod_repr
    assert str(hex(id(mod))) in mod_repr
    assert "Seemingly Unrelated Regression (SUR)" in mod_repr


@pytest.mark.smoke
def test_mv_ols_hac_smoke(kernel_options):
    data = generate_data(
        p=3,
        const=True,
        rho=0.8,
        common_exog=False,
        included_weights=False,
        output_dict=True,
    )
    mod = SUR(data)
    res = mod.fit(cov_type="kernel", **kernel_options)
    assert "Kernel (HAC) " in str(res)
    assert "Kernel: {}".format(kernel_options["kernel"]) in str(res)
    if kernel_options["bandwidth"] == 0:
        res_base = mod.fit(cov_type="robust", debiased=kernel_options["debiased"])
        assert_allclose(res.tstats, res_base.tstats)


def test_invalid_kernel_options(kernel_options):
    data = generate_data(
        p=3,
        const=True,
        rho=0.8,
        common_exog=False,
        included_weights=False,
        output_dict=True,
    )
    mod = SUR(data)
    ko = dict(kernel_options.items())
    ko["bandwidth"] = "None"
    with pytest.raises(TypeError, match=r"bandwidth must be either None"):
        mod.fit(cov_type="kernel", **ko)
    ko = dict(kernel_options.items())
    ko["kernel"] = 1
    with pytest.raises(TypeError, match=r"kernel must be the name of a kernel"):
        mod.fit(cov_type="kernel", **ko)


@pytest.mark.parametrize("bandwidth", [np.nan, np.inf, -np.inf])
def test_kernel_nonfinite_bandwidth(bandwidth):
    mod = SUR(generate_data(k=2))
    with pytest.raises(ValueError, match=r"^bandwidth must be finite\.$"):
        mod.fit(cov_type="kernel", bandwidth=bandwidth)


def test_fitted(data):
    mod = SUR(data)
    res = mod.fit()
    expected = []
    for i, key in enumerate(res.equations):
        eq = res.equations[key]
        fv = res.fitted_values[key].copy()
        fv.name = "fitted_values"
        assert_series_equal(eq.fitted_values, fv)
        b = eq.params.values
        direct = mod._x[i] @ b
        expected.append(direct[:, None])
        assert_allclose(eq.fitted_values, direct, atol=1e-8)
    expected = np.concatenate(expected, 1)
    expected = DataFrame(
        expected,
        index=mod._dependent[i].pandas.index,
        columns=list(res.equations),
    )
    assert_frame_equal(expected, res.fitted_values)


def test_predict(missing_data):
    with warns_if_missing(missing_data):
        mod = SUR(missing_data)
    res = mod.fit()
    pred_no_missing = res.predict(equations=missing_data, missing=False, dataframe=True)
    pred_missing = res.predict(equations=missing_data, missing=True, dataframe=True)
    assert pred_no_missing.shape[0] <= pred_missing.shape[0]
    pred = res.predict()
    for key in pred:
        assert_series_equal(
            pred[key].iloc[:, 0], res.equations[key].fitted_values, check_names=False
        )
    pred = res.predict(fitted=False, idiosyncratic=True)
    for key in pred:
        assert_series_equal(
            pred[key].iloc[:, 0], res.equations[key].resids, check_names=False
        )
    pred = res.predict(fitted=True, idiosyncratic=True)
    assert isinstance(pred, dict)
    for key in res.equations:
        assert key in pred

    pred = res.predict(dataframe=True)
    assert isinstance(pred, DataFrame)
    assert_frame_equal(pred, res.fitted_values)
    pred = res.predict(fitted=False, idiosyncratic=True, dataframe=True)
    assert isinstance(pred, DataFrame)
    assert_frame_equal(pred, res.resids)
    pred = res.predict(fitted=True, idiosyncratic=True, dataframe=True)
    assert isinstance(pred, dict)
    assert "fitted_values" in pred
    assert_frame_equal(pred["fitted_values"], res.fitted_values)
    assert "idiosyncratic" in pred
    assert_frame_equal(pred["idiosyncratic"], res.resids)

    nobs = missing_data[next(iter(missing_data.keys()))]["dependent"].shape[0]
    pred = res.predict(fitted=True, idiosyncratic=False, dataframe=True, missing=True)
    assert pred.shape[0] == nobs

    pred = res.predict(fitted=True, idiosyncratic=True, missing=True)
    for key in pred:
        assert pred[key].shape[0] == nobs


def test_predict_error(missing_data):
    with warns_if_missing(missing_data):
        mod = SUR(missing_data)
    res = mod.fit()
    with pytest.raises(ValueError, match=r"At least one output must be selected"):
        res.predict(fitted=False, idiosyncratic=False)


def reference_mcelroy(u, y, sigma):
    u = np.asarray(u)
    nobs = u.shape[0]
    sigma = np.asarray(sigma)
    y = np.asarray(y)
    u = u.T.ravel()
    y = y.T.ravel()
    sigma_inv = np.linalg.inv(sigma)
    omega_inv = np.kron(sigma_inv, np.eye(nobs))
    num = u @ omega_inv @ u
    iota = np.ones((nobs, 1))
    core = np.kron(sigma_inv, np.eye(nobs) - iota @ iota.T / nobs)
    denom = y @ core @ y

    return 1 - num / denom


def reference_berndt(u, y):
    u = np.asarray(u)
    nobs = u.shape[0]
    num = np.linalg.det(u.T @ u / nobs)
    y = np.asarray(y)
    mu = y.mean(0)
    y = y - mu
    denom = np.linalg.det(y.T @ y / nobs)
    return 1 - num / denom


def test_system_r2_direct():
    eqns = generate_data(k=3)
    mod = SUR(eqns)
    res = mod.fit(method="ols", cov_type="unadjusted")
    y = np.hstack([eqns[eq]["dependent"] for eq in eqns])
    ref = reference_mcelroy(res.resids, y, res.sigma)
    assert_allclose(ref, res.system_rsquared.mcelroy)
    ref = reference_berndt(res.resids, y)
    assert_allclose(ref, res.system_rsquared.berndt)

    res = mod.fit(method="gls", cov_type="unadjusted", iter_limit=100)
    y = np.hstack([eqns[eq]["dependent"] for eq in eqns])
    ref = reference_mcelroy(res.resids, y, res.sigma)
    assert_allclose(ref, res.system_rsquared.mcelroy)
    ref = reference_berndt(res.resids, y)
    assert_allclose(ref, res.system_rsquared.berndt)


@pytest.mark.parametrize("debiased", [False, True])
@pytest.mark.parametrize("weights", [np.ones(4), np.arange(1, 5)])
def test_berndt_r2_with_supplied_sigma(debiased, weights):
    y = np.array([0, 2, 1, 5])
    x = np.column_stack((np.ones(4), np.arange(4)))
    eqns = {"eq": {"dependent": y, "exog": x, "weights": weights}}
    res = SUR(eqns, sigma=[[10.0]]).fit(method="gls", debiased=debiased)

    # With one equation, the determinant ratio reduces to the WLS R-squared.
    expected = sm.WLS(y, x, weights=weights).fit().rsquared
    assert_allclose(res.system_rsquared.berndt, expected)


@pytest.mark.parametrize("method", ["ols", "gls"])
def test_weighted_residuals_and_r2(method):
    eqns = generate_data(k=3, p=3, const=True, rho=0.8, included_weights=True)
    res = SUR(eqns).fit(method=method)
    rss = tss = 0.0
    for key, eqn in eqns.items():
        eq_res = res.equations[key]
        direct = weighted_fit_measures(eqn, eq_res.params)
        # The residuals are those of the model and do not use the weights
        assert_allclose(eq_res.resids, direct.resid.squeeze())
        assert_allclose(res.resids[key], direct.resid.squeeze())
        assert_allclose(
            eq_res.fitted_values + eq_res.resids, eqn["dependent"].squeeze()
        )
        if method == "ols":
            assert_allclose(eq_res.wresids, direct.wresid.squeeze())
        assert_allclose(eq_res.resid_ss, direct.rss)
        assert_allclose(eq_res.total_ss, direct.tss)
        assert_allclose(eq_res.rsquared, 1 - direct.rss / direct.tss)
        rss += direct.rss
        tss += direct.tss
    assert_allclose(res.resid_ss, rss)
    assert_allclose(res.rsquared, 1 - rss / tss)


@pytest.mark.parametrize("method", ["ols", "gls"])
def test_weighted_system_r2_single_equation(method):
    # With one equation and a constant, every measure is the R2 of the equation
    eqns = generate_data(k=1, p=3, const=True, included_weights=True)
    res = SUR(eqns).fit(method=method)
    direct = weighted_fit_measures(eqns["equ.0"], res.params)
    r2 = 1 - direct.rss / direct.tss
    assert_allclose(res.rsquared, r2)
    for name in ("mcelroy", "berndt", "judge", "dhrymes"):
        assert_allclose(res.system_rsquared[name], r2)


@pytest.mark.parametrize("method", ["ols", "gls"])
def test_weighted_residual_correlation_tests(method):
    # The tests use the residuals scaled by the weights, which estimate the residual
    # covariance
    eqns = generate_data(k=3, p=3, const=True, rho=0.8, included_weights=True)
    res = SUR(eqns).fit(method=method)
    wresid = np.column_stack(
        [
            weighted_fit_measures(eqn, res.equations[key].params).wresid
            for key, eqn in eqns.items()
        ]
    )
    nobs = wresid.shape[0]
    corr = np.corrcoef(wresid.T)
    assert_allclose(
        res.breusch_pagan().stat, nobs * (corr[np.tril_indices(3, -1)] ** 2).sum()
    )
    sigma = wresid.T @ wresid / nobs
    lr = nobs * (np.log(np.diag(sigma)).sum() - np.linalg.slogdet(sigma)[1])
    assert_allclose(res.likelihood_ratio().stat, lr)


def test_iterated_gls_cov_uses_final_sigma():
    eqns = generate_data(k=3, p=3, const=True)
    res = SUR(eqns).fit(cov_type="unadjusted", iterate=True, iter_limit=500, tol=1e-12)
    assert res.iterations > 2

    xs = [np.asarray(eqns[key]["exog"]) for key in eqns]
    nobs = xs[0].shape[0]
    x = np.zeros((len(xs) * nobs, sum(xi.shape[1] for xi in xs)))
    col = 0
    for i, xi in enumerate(xs):
        x[i * nobs : (i + 1) * nobs, col : col + xi.shape[1]] = xi
        col += xi.shape[1]
    sigma_inv = np.linalg.inv(np.asarray(res.sigma))
    expected = np.linalg.inv(x.T @ np.kron(sigma_inv, np.eye(nobs)) @ x)
    assert_allclose(res.cov, expected, rtol=1e-6)


def test_weighted_gls_robust_covariance_against_wls():
    # With one equation, GLS is WLS and the robust covariance is HC0
    rng = np.random.default_rng(20261012)
    nobs = 200
    x = np.column_stack([np.ones(nobs), rng.standard_normal((nobs, 2))])
    y = x @ np.array([1.0, 0.5, -0.3]) + rng.standard_normal(nobs) * (
        1 + np.abs(x[:, 1])
    )
    w = rng.chisquare(5, nobs) / 5
    ref = sm.WLS(y, x, weights=w / w.mean()).fit(cov_type="HC0")
    eqns = {"a": {"dependent": y[:, None], "exog": x, "weights": w[:, None]}}
    for method in ("ols", "gls"):
        res = SUR(eqns).fit(method=method, cov_type="robust")
        assert_allclose(res.params, ref.params)
        assert_allclose(res.std_errors, ref.bse)


def scale_by_sqrt_weights(eqns):
    """The same equations without weights, with the data scaled by sqrt(weights)"""
    scaled = {}
    for key, eqn in eqns.items():
        w = np.sqrt(eqn["weights"] / eqn["weights"].mean())
        scaled[key] = {k: v * w for k, v in eqn.items() if k != "weights"}
    return scaled


@pytest.mark.parametrize("method", ["ols", "gls"])
@pytest.mark.parametrize("cov_type", ["unadjusted", "robust", "kernel", "clustered"])
def test_weighted_covariance_is_covariance_of_scaled_data(method, cov_type):
    # Weighted estimation is estimation on the data scaled by the square root of the
    # normalized weights, so the covariance must be the same for every estimator
    eqns = generate_data(k=3, p=3, const=True, rho=0.8, included_weights=True)
    nobs = eqns["equ.0"]["dependent"].shape[0]
    kwargs = {}
    if cov_type == "kernel":
        kwargs["bandwidth"] = 3
    elif cov_type == "clustered":
        kwargs["clusters"] = np.random.default_rng(0).integers(0, 25, nobs)
    res = SUR(eqns).fit(method=method, cov_type=cov_type, **kwargs)
    scaled = SUR(scale_by_sqrt_weights(eqns)).fit(
        method=method, cov_type=cov_type, **kwargs
    )
    assert_allclose(res.params, scaled.params)
    assert_allclose(res.cov, scaled.cov)


def direct_gls(eqns, scale):
    y = []
    x = []
    for key in eqns:
        y.append(eqns[key]["dependent"])
        x.append(eqns[key]["exog"])
    y = scale * np.vstack(y)

    n, k = x[0].shape
    _x = lil_array((len(x) * n, len(x) * k))
    for i, val in enumerate(x):
        _x[i * n : (i + 1) * n, i * k : (i + 1) * k] = val

    b = spinv(csc_array(_x.T @ _x)) @ (_x.T @ y)
    e = y - _x @ b
    e = e.reshape((-1, n)).T
    sigma = e.T @ e / n
    omega_inv = np.kron(np.linalg.inv(sigma), np.eye(n))
    b_gls = np.linalg.inv(_x.T @ omega_inv @ _x) @ (_x.T @ omega_inv @ y)
    xpx = _x.T @ omega_inv @ _x / n
    xpxi = np.linalg.inv(xpx)
    e = y - _x @ b_gls
    xe = (_x.T @ omega_inv).T * e
    _xe = np.zeros((n, len(x) * k))
    for i in range(len(x)):
        _xe += xe[i * n : (i + 1) * n]
    xeex = _xe.T @ _xe / n
    cov = xpxi @ xeex @ xpxi / n
    return b_gls, cov, xpx, xeex, _xe


@pytest.mark.parametrize("method", ["ols", "gls"])
@pytest.mark.parametrize("cov_type", ["unadjusted", "robust", "hac", "clustered"])
def test_tvalues_homogeneity(method, cov_type):
    eqns = generate_data(k=3)
    mod = SUR(eqns)
    kwargs = {}

    base = direct_gls(eqns, 1)
    base_tstat = np.squeeze(base[0]) / np.sqrt(np.diag(base[1]))
    base_100 = direct_gls(eqns, 1 / 100)
    base_100_tstat = np.squeeze(base_100[0]) / np.sqrt(np.diag(base_100[1]))
    assert_allclose(base_tstat, base_100_tstat)

    if cov_type == "hac":
        kwargs["bandwidth"] = 1
    elif cov_type == "clustered":
        key0 = next(iter(eqns.keys()))
        nobs = eqns[key0]["dependent"].shape[0]
        rs = np.random.RandomState(231823)
        kwargs["clusters"] = rs.randint(0, nobs // 5, size=(nobs, 1))
    res0 = mod.fit(method=method, cov_type=cov_type, **kwargs)
    for key in eqns:
        eqns[key]["dependent"] = eqns[key]["dependent"] / 100.0

    mod = SUR(eqns)
    res1 = mod.fit(method=method, cov_type=cov_type, **kwargs)
    assert_allclose(res0.tstats, res1.tstats)
    if cov_type == "robust" and method == "gls":
        assert_allclose(res0.tstats, base_tstat)
        assert_allclose(res1.tstats, base_100_tstat)


@pytest.mark.parametrize("k", [1, 3])
def test_brequsch_pagan(k):
    eqns = generate_data(k=k)
    mod = SUR(eqns)
    res = mod.fit()
    stat = res.breusch_pagan()
    if k == 1:
        assert isinstance(stat, InvalidTestStatistic)
        assert "Breusch-Pagan" in str(stat)
        assert np.isnan(stat.stat)
        return
    rho = np.asarray(res.resids.corr())
    nobs = res.resids.shape[0]
    direct = 0.0
    for i in range(3):
        for j in range(i + 1, 3):
            direct += rho[i, j] ** 2
    direct *= nobs
    assert isinstance(stat, WaldTestStatistic)
    assert_allclose(stat.stat, direct)
    assert stat.df == 3
    assert_allclose(stat.pval, scipy.stats.chi2(3).sf(direct))
    assert "Residuals are uncorrelated" in stat.null
    assert "Breusch-Pagan" in str(stat)


@pytest.mark.parametrize("k", [1, 3])
def test_likelihood_ratio(k):
    eqns = generate_data(k=k)
    mod = SUR(eqns)
    res = mod.fit()
    stat = res.likelihood_ratio()
    if k == 1:
        assert isinstance(stat, InvalidTestStatistic)
        assert "Likelihood Ratio Test" in str(stat)
        assert np.isnan(stat.stat)
        return
    eps = np.asarray(res.resids)
    sigma = eps.T @ eps / eps.shape[0]
    nobs = res.resids.shape[0]
    direct = np.linalg.slogdet(sigma * np.eye(k))[1]
    direct -= np.linalg.slogdet(sigma)[1]
    direct *= nobs
    assert isinstance(stat, WaldTestStatistic)
    assert_allclose(stat.stat, direct)
    assert stat.df == 3
    assert_allclose(stat.pval, scipy.stats.chi2(3).sf(direct))
    assert "Covariance is diagonal" in stat.null
    assert "Likelihood Ratio Test" in str(stat)


def test_unknown_method():
    mod = SUR(generate_data(k=3))
    with pytest.raises(ValueError, match=r"method must be 'ols' or 'gls'"):
        mod.fit(method="other")


def test_sur_contraint_with_value():
    n = 100
    rg = np.random.RandomState(np.random.MT19937(12345))
    x1 = rg.normal(size=n)
    x2 = rg.normal(size=n)
    x3 = rg.normal(size=n)

    y1 = 3 + 1.5 * x1 - 2.0 * x2 + np.random.normal(size=n)
    y2 = -1 + 0.5 * x2 + 1.2 * x3 + np.random.normal(size=n)

    data = DataFrame({"x1": x1, "x2": x2, "x3": x3, "y1": y1, "y2": y2})

    equations = {"eq1": "y1 ~ x1 + x2", "eq2": "y2 ~ x2 + x3"}

    model = SUR.from_formula(equations, data)

    # coefficients of eq1_x1 and eq2_x2 are equal
    r = DataFrame(
        [[0] * 4], columns=model.param_names, index=["rest"], dtype=np.float64
    )
    r.iloc[0, 0] = -1
    r.iloc[0, 2] = 1

    q = Series([0])
    model.add_constraints(r, q)
    result = model.fit()

    # No error without q
    model = SUR.from_formula(equations, data)
    model.add_constraints(r)
    result_without_q = model.fit()
    assert_allclose(result.params, result_without_q.params)


@pytest.mark.parametrize("seed", range(6))
def test_sur_singular_sigma_more_equations_than_obs(seed):
    rng = np.random.default_rng(seed)
    nobs = 4
    eqs = {
        f"e{i}": {
            "dependent": Series(rng.normal(size=nobs)),
            "exog": DataFrame({"x": rng.normal(size=nobs)}),
        }
        for i in range(5)
    }
    mod = SUR(eqs)
    with pytest.raises(np.linalg.LinAlgError, match="fewer observations"):
        mod.fit(method="gls")
    # OLS, diagonal GLS, and GLS with sigma=I are all equation-by-equation OLS
    ols = mod.fit(method="ols").params
    assert np.all(np.isfinite(ols))
    assert_allclose(mod.fit(method="gls", full_cov=False).params, ols)
    assert_allclose(SUR(eqs, sigma=np.eye(5)).fit(method="gls").params, ols)


def test_sur_singular_sigma_collinear_equations():
    rng = np.random.default_rng(1)
    nobs = 20
    y = Series(rng.normal(size=nobs))
    x1 = DataFrame({"x1": rng.normal(size=nobs)})
    x2 = DataFrame({"x2": rng.normal(size=nobs)})
    # Identical equations produce identical residuals and rank-1 sigma
    eqs = {
        "e0": {"dependent": y, "exog": x1},
        "e1": {"dependent": y, "exog": x1},
    }
    mod = SUR(eqs)
    with pytest.raises(np.linalg.LinAlgError, match="singular"):
        mod.fit(method="gls")
    assert np.all(np.isfinite(mod.fit(method="ols").params))

    # Zero-variance residual equation is singular even under full_cov=False
    eqs_zero = {
        "e0": {
            "dependent": Series(np.ones(nobs)),
            "exog": DataFrame({"c": np.ones(nobs)}),
        },
        "e1": {"dependent": y, "exog": x2},
    }
    with pytest.raises(np.linalg.LinAlgError, match="singular"):
        SUR(eqs_zero).fit(method="gls", full_cov=False)


@pytest.mark.parametrize(
    ("bad_sigma", "match"),
    [
        (np.array([[1.0, np.nan], [np.nan, 1.0]]), "missing or infinite"),
        (np.array([[1.0, 0.5], [0.0, 1.0]]), "symmetric"),
        (np.array([[1.0, 2.0], [2.0, 1.0]]), "positive semidefinite"),
        (np.array([[-1.0, 0.0], [0.0, 1.0]]), "positive semidefinite"),
    ],
)
def test_sur_invalid_user_sigma(bad_sigma, match):
    rng = np.random.default_rng(2)
    nobs = 20
    eqs = {
        f"e{i}": {
            "dependent": Series(rng.normal(size=nobs)),
            "exog": DataFrame({"x": rng.normal(size=nobs)}),
        }
        for i in range(2)
    }
    with pytest.raises(ValueError, match=match):
        SUR(eqs, sigma=bad_sigma)


def test_singular_user_sigma_in_diagonal_gls():
    rng = np.random.default_rng(2)
    eqs = {key: (rng.normal(size=20), rng.normal(size=20)) for key in ("a", "b")}
    model = SUR(eqs, sigma=np.ones((2, 2)))
    expected = SUR(eqs, sigma=np.eye(2)).fit(method="gls")
    assert_allclose(model.fit(method="gls", full_cov=False).params, expected.params)
    assert_allclose(model.fit(method="ols").params, expected.params)
    with pytest.raises(np.linalg.LinAlgError, match="singular"):
        model.fit(method="gls", full_cov=True)


def test_inv_matrix_sqrt_not_positive_definite():
    for mat in [np.array([[1.0, 1.0], [1.0, 1.0]]), np.array([[1.0, 2.0], [2.0, 1.0]])]:
        with pytest.raises(np.linalg.LinAlgError, match="not positive definite"):
            inv_matrix_sqrt(mat)


def test_gls_covariance_in_different_units():
    rng = np.random.default_rng(42)
    x = rng.normal(size=40)
    y = rng.normal(size=40)
    eqs = {"a": (y, x), "b": (1e8 * y, x)}
    sigma = np.diag([1.0, 1e16])
    mod = SUR(eqs, sigma=sigma)
    fit = mod.fit(method="gls", full_cov=False)
    assert_allclose(fit.params.iloc[0], fit.params.iloc[1] / 1e8)
    assert_allclose(inv_matrix_sqrt(sigma), np.diag([1.0, 1e-8]), atol=0)


@pytest.mark.parametrize("model", [SUR, IV3SLS, IVSystemGMM])
def test_empty_equations(model):
    data = DataFrame({"y": np.arange(5.0), "x": np.arange(5.0) ** 2})
    match = "equations must contain at least one equation"
    with pytest.raises(ValueError, match=match):
        model({})
    with pytest.raises(ValueError, match=match):
        model.from_formula({}, data)


def test_multivariate_ls_without_dependent():
    data = DataFrame({"y": np.arange(5.0), "x": np.arange(5.0) ** 2})
    with pytest.raises(ValueError, match="at least one equation"):
        SUR.multivariate_ls(data[[]], data[["x"]])


@pytest.mark.parametrize("debiased", [False, True])
def test_constant_only_equation_f_statistic(debiased):
    rng = np.random.default_rng(123)
    data = DataFrame({"y1": rng.standard_normal(50)})
    mod = SUR.from_formula({"eq1": "y1 ~ 1"}, data=data)
    res = mod.fit(debiased=debiased)
    eqn = res.equations["eq1"]
    stat = eqn.f_statistic
    assert isinstance(stat, InvalidTestStatistic)
    assert np.isnan(stat.stat)
    assert np.isnan(stat.pval)
    assert "Model contains no non-constant regressors" in str(stat)
    assert "Equation F-statistic" in str(stat)
    assert "F-statistic" in str(eqn.summary)
    assert "eq1" in str(res.summary)


@pytest.mark.parametrize("debiased", [False, True])
@pytest.mark.parametrize(
    ("model", "eq2_formula"),
    [
        (SUR, "y2 ~ 1 + x1"),
        (IV3SLS, "y2 ~ 1 + [x1 ~ z1]"),
        (IVSystemGMM, "y2 ~ 1 + [x1 ~ z1]"),
    ],
)
def test_mixed_system_constant_only_f_statistic(model, eq2_formula, debiased):
    rng = np.random.default_rng(456)
    nobs = 50
    z1 = rng.standard_normal(nobs)
    x1 = 0.7 * z1 + rng.standard_normal(nobs)
    data = DataFrame(
        {
            "y1": rng.standard_normal(nobs),
            "y2": 1.5 * x1 + rng.standard_normal(nobs),
            "x1": x1,
            "z1": z1,
        }
    )
    mod = model.from_formula({"eq1": "y1 ~ 1", "eq2": eq2_formula}, data=data)
    res = mod.fit(debiased=debiased)
    f1 = res.equations["eq1"].f_statistic
    f2 = res.equations["eq2"].f_statistic
    assert isinstance(f1, InvalidTestStatistic)
    assert "Model contains no non-constant regressors" in str(f1)
    assert isinstance(f2, WaldTestStatistic)
    assert not isinstance(f2, InvalidTestStatistic)
    assert f2.df == 1
    assert np.isfinite(f2.stat)


def test_sur_non_str_column_labels():
    rng = np.random.default_rng(42)
    nobs = 60
    y1 = rng.standard_normal((nobs, 1))
    x1 = rng.standard_normal((nobs, 2))
    y2 = rng.standard_normal((nobs, 1))
    x2 = rng.standard_normal((nobs, 2))

    eqs_int = {
        "eq1": (DataFrame(y1), DataFrame(x1)),
        "eq2": (DataFrame(y2), DataFrame(x2)),
    }
    eqs_str = {
        "eq1": (DataFrame(y1, columns=["0"]), DataFrame(x1, columns=["0", "1"])),
        "eq2": (DataFrame(y2, columns=["0"]), DataFrame(x2, columns=["0", "1"])),
    }

    mod = SUR(eqs_int)
    assert mod.param_names == ["eq1_0", "eq1_1", "eq2_0", "eq2_1"]
    res = mod.fit()
    expected = SUR(eqs_str).fit()
    assert_series_equal(res.params, expected.params)
    assert list(res.equations["eq1"].params.index) == ["0", "1"]
    assert "eq1" in str(res.summary)
    assert "eq1" in str(res.equations["eq1"].summary)

    # SUR.multivariate_ls with RangeIndex columns on both dependent and exog
    y_all = DataFrame(np.hstack([y1, y2]))
    x_all = DataFrame(x1)
    mls_res = SUR.multivariate_ls(y_all, x_all).fit()
    assert list(mls_res.params.index) == ["0_0", "0_1", "1_0", "1_1"]
    assert len(str(mls_res.summary)) > 0

    # Integer-named Series and column labels that are not all of one type
    eqs_mixed = {
        "eq1": (
            Series(y1[:, 0], name=1),
            DataFrame(x1, columns=["a", 1.5]),
        ),
        "eq2": (
            Series(y2[:, 0], name=2),
            Series(x2[:, 0], name=10),
        ),
    }
    mixed_res = SUR(eqs_mixed).fit()
    assert list(mixed_res.params.index) == [
        "eq1_a",
        "eq1_1.5",
        "eq2_10",
    ]
    assert len(str(mixed_res.summary)) > 0
    assert len(str(mixed_res.equations["eq1"].summary)) > 0


@pytest.mark.parametrize("model_cls", [IV3SLS, IVSystemGMM])
def test_system_iv_non_str_column_labels(model_cls):
    rng = np.random.default_rng(7)
    nobs = 80
    x1 = rng.standard_normal((nobs, 2))
    z1 = rng.standard_normal((nobs, 2))
    e1 = 0.6 * z1[:, [0]] + 0.4 * z1[:, [1]] + rng.standard_normal((nobs, 1))
    y1 = x1 @ np.array([[1.0], [-0.5]]) + 0.8 * e1 + rng.standard_normal((nobs, 1))

    x2 = rng.standard_normal((nobs, 2))
    z2 = rng.standard_normal((nobs, 2))
    e2 = 0.5 * z2[:, [0]] - 0.3 * z2[:, [1]] + rng.standard_normal((nobs, 1))
    y2 = x2 @ np.array([[-0.2], [0.7]]) + 0.4 * e2 + rng.standard_normal((nobs, 1))

    eqs_int = {
        "eq1": (DataFrame(y1), DataFrame(x1), DataFrame(e1), DataFrame(z1)),
        "eq2": (DataFrame(y2), DataFrame(x2), DataFrame(e2), DataFrame(z2)),
    }
    eqs_str = {
        "eq1": (
            DataFrame(y1, columns=["0"]),
            DataFrame(x1, columns=["0", "1"]),
            DataFrame(e1, columns=["0"]),
            DataFrame(z1, columns=["0", "1"]),
        ),
        "eq2": (
            DataFrame(y2, columns=["0"]),
            DataFrame(x2, columns=["0", "1"]),
            DataFrame(e2, columns=["0"]),
            DataFrame(z2, columns=["0", "1"]),
        ),
    }

    mod = model_cls(eqs_int)
    assert mod.param_names == [
        "eq1_0",
        "eq1_1",
        "eq1_0",
        "eq2_0",
        "eq2_1",
        "eq2_0",
    ]
    res = mod.fit()
    expected = model_cls(eqs_str).fit()
    assert_series_equal(res.params, expected.params)
    assert "Instruments" in str(res.summary)
    assert "Endogenous: 0" in str(res.equations["eq1"].summary)
    assert "Instruments: 0, 1" in str(res.equations["eq1"].summary)

    if model_cls is IV3SLS:
        miv_res = IV3SLS.multivariate_iv(
            DataFrame(np.hstack([y1, y2])),
            DataFrame(x1),
            DataFrame(e1),
            DataFrame(z1),
        ).fit()
        assert list(miv_res.params.index) == [
            "0_0",
            "0_1",
            "0_0",
            "1_0",
            "1_1",
            "1_0",
        ]
        assert "Instruments" in str(miv_res.summary)
