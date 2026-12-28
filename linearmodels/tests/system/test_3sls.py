from itertools import product

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
from pandas import DataFrame
from pandas.testing import assert_frame_equal, assert_series_equal
import pytest

from linearmodels.iv import IV2SLS
from linearmodels.system.model import IV3SLS
from linearmodels.tests.system._utility import (
    generate_3sls_data,
    generate_3sls_data_v2,
    simple_3sls,
    weighted_fit_measures,
)

nexog = [3, [1, 2, 3, 4, 5]]
nendog = [2, [1, 2, 1, 2, 1]]
ninstr = [3, 2, [2, 3, 2, 3, 2]]

const = [True, False]
rho = [0.8, 0.0]
common_exog = [True, False]
included_weights = [True, False]
output_dict = [True, False]
params = list(
    product(
        nexog, nendog, ninstr, const, rho, common_exog, included_weights, output_dict
    )
)

nexog = [[0, 1, 2]]
nendog = [[1, 0, 1]]
ninstr = [[2, 0, 1]]

# Explicitly test variables that have no columns
add_params = list(
    product(
        nexog, nendog, ninstr, const, rho, common_exog, included_weights, output_dict
    )
)

params += add_params


def gen_id(param):
    idstr = "homo" if isinstance(param[0], list) else "hetero"
    idstr += f"-{param[0]}"
    idstr += "-homo_endog" if isinstance(param[1], list) else "-hetero_endog"
    idstr += f"-{param[1]}"
    idstr += "-homo_instr" if isinstance(param[2], list) else "-hetero_instr"
    idstr += f"-{param[2]}"
    idstr += "-const" if param[3] else ""
    idstr += "-correl" if param[4] != 0 else ""
    idstr += "-common" if param[5] else ""
    idstr += "-weights" if param[6] else ""
    idstr += "-dict" if param[7] else "-tuple"
    return idstr


ids = [gen_id(param) for param in params]


@pytest.fixture(params=params, ids=ids)
def data(request):
    p, en, instr, const, rho, common_exog, included_weights, output_dict = request.param
    list_like = isinstance(p, list) or isinstance(en, list) or isinstance(instr, list)
    k = 4
    if common_exog and list_like:
        p = 3
        en = 2
        instr = 3
    elif list_like:

        def safe_len(a):
            a = np.array(a)
            if a.ndim == 0:
                return 0
            return len(a)

        k = max(map(safe_len, [p, en, instr]))

    return generate_3sls_data(
        n=250,
        k=k,
        p=p,
        en=en,
        instr=instr,
        const=const,
        rho=rho,
        common_exog=common_exog,
        included_weights=included_weights,
        output_dict=output_dict,
    )


def test_direct_simple(data):
    mod = IV3SLS(data)
    res = mod.fit(cov_type="unadjusted")

    y = []
    x = []
    z = []
    for key in data:
        val = data[key]
        if isinstance(val, tuple):
            y.append(val[0])
            nobs = val[0].shape[0]
            v1 = val[1] if val[1] is not None else np.empty((nobs, 0))
            v2 = val[2] if val[2] is not None else np.empty((nobs, 0))
            v3 = val[3] if val[3] is not None else np.empty((nobs, 0))
            x.append(np.concatenate([v1, v2], 1))
            z.append(np.concatenate([v1, v3], 1))
            if len(val) == 5:
                return  # weighted
        else:
            y.append(val["dependent"])
            nobs = val["dependent"].shape[0]
            vexog = val["exog"] if val["exog"] is not None else np.empty((nobs, 0))
            vendog = val["endog"] if val["endog"] is not None else np.empty((nobs, 0))
            vinstr = (
                val["instruments"]
                if val["instruments"] is not None
                else np.empty((nobs, 0))
            )
            x.append(np.concatenate([vexog, vendog], 1))
            z.append(np.concatenate([vexog, vinstr], 1))
            if "weights" in val:
                return  # weighted
    out = simple_3sls(y, x, z)
    assert_allclose(res.params.values, out.beta1.squeeze())
    assert_allclose(res.sigma, out.sigma)
    assert_allclose(np.asarray(res.resids), out.eps, atol=1e-4)
    assert_allclose(np.diag(res.cov), np.diag(out.cov))


def test_single_equation(data):
    key = next(iter(data.keys()))
    data = {key: data[key]}

    mod = IV3SLS(data)
    res = mod.fit(cov_type="unadjusted")

    y = []
    x = []
    z = []
    for key in data:
        val = data[key]
        if isinstance(val, tuple):
            y.append(val[0])
            x.append(np.concatenate([val[1], val[2]], 1))
            z.append(np.concatenate([val[1], val[3]], 1))
            if len(val) == 5:
                return  # weighted
        else:
            y.append(val["dependent"])
            x.append(np.concatenate([val["exog"], val["endog"]], 1))
            z.append(np.concatenate([val["exog"], val["instruments"]], 1))
            if "weights" in val:
                return  # weighted
    out = simple_3sls(y, x, z)
    assert_allclose(res.params.values, out.beta1.squeeze())
    assert_allclose(res.sigma, out.sigma)
    assert_allclose(np.asarray(res.resids), out.eps)
    assert_allclose(np.diag(res.cov), np.diag(out.cov))


@pytest.mark.parametrize("method", ["ols", "gls"])
def test_weighted_residuals_and_r2(method):
    data = generate_3sls_data(
        n=250,
        k=3,
        p=3,
        en=2,
        instr=3,
        const=True,
        rho=0.8,
        common_exog=False,
        included_weights=True,
        output_dict=True,
    )
    res = IV3SLS(data).fit(method=method)
    rss = tss = 0.0
    for key, eqn in data.items():
        eq_res = res.equations[key]
        direct = weighted_fit_measures(eqn, eq_res.params)
        # The residuals are those of the model and do not use the weights
        assert_allclose(eq_res.resids, direct.resid.squeeze())
        assert_allclose(
            eq_res.fitted_values + eq_res.resids, eqn["dependent"].squeeze()
        )
        if method == "ols":
            assert_allclose(eq_res.wresids, direct.wresid.squeeze())
        assert_allclose(eq_res.resid_ss, direct.rss)
        assert_allclose(eq_res.rsquared, 1 - direct.rss / direct.tss)
        rss += direct.rss
        tss += direct.tss
    assert_allclose(res.rsquared, 1 - rss / tss)


@pytest.mark.parametrize("common_exog", [True, False])
def test_weighted_against_transformed_data(common_exog):
    # Weighted 3SLS is 3SLS on the data scaled by the square root of the
    # (normalized) weights, including in the first stage
    data = generate_3sls_data(
        n=250,
        k=3,
        p=3,
        en=2,
        instr=3,
        const=True,
        rho=0.8,
        common_exog=common_exog,
        included_weights=True,
        output_dict=True,
    )
    res = IV3SLS(data).fit(cov_type="unadjusted")

    y = []
    x = []
    z = []
    for val in data.values():
        w = np.sqrt(val["weights"] / val["weights"].mean())
        y.append(val["dependent"] * w)
        x.append(np.concatenate([val["exog"], val["endog"]], 1) * w)
        z.append(np.concatenate([val["exog"], val["instruments"]], 1) * w)
    out = simple_3sls(y, x, z)
    assert_allclose(res.params.values, out.beta1.squeeze())
    assert_allclose(res.sigma, out.sigma)
    assert_allclose(np.diag(res.cov), np.diag(out.cov))


@pytest.mark.parametrize("method", ["ols", "gls"])
@pytest.mark.parametrize("cov_type", ["unadjusted", "robust", "kernel", "clustered"])
def test_weighted_covariance_is_covariance_of_scaled_data(method, cov_type):
    # Weighted estimation is estimation on the data scaled by the square root of the
    # normalized weights, so the covariance must be the same for every estimator
    data = generate_3sls_data(
        n=250,
        k=3,
        p=3,
        en=2,
        instr=3,
        const=True,
        rho=0.8,
        common_exog=False,
        included_weights=True,
        output_dict=True,
    )
    scaled = {}
    for key, eqn in data.items():
        w = np.sqrt(eqn["weights"] / eqn["weights"].mean())
        scaled[key] = {k: v * w for k, v in eqn.items() if k != "weights"}
    kwargs = {}
    if cov_type == "kernel":
        kwargs["bandwidth"] = 3
    elif cov_type == "clustered":
        kwargs["clusters"] = np.random.default_rng(0).integers(0, 25, 250)
    res = IV3SLS(data).fit(method=method, cov_type=cov_type, **kwargs)
    expected = IV3SLS(scaled).fit(method=method, cov_type=cov_type, **kwargs)
    assert_allclose(res.params, expected.params)
    assert_allclose(res.cov, expected.cov)


@pytest.mark.parametrize("bandwidth", [np.nan, np.inf])
def test_kernel_nonfinite_bandwidth(bandwidth):
    mod = IV3SLS(generate_3sls_data_v2(k=2))
    with pytest.raises(ValueError, match=r"^bandwidth must be finite\.$"):
        mod.fit(cov_type="kernel", bandwidth=bandwidth)


def test_weighted_just_identified_against_iv2sls():
    # With the same instruments in every equation and each equation exactly
    # identified, 3SLS reduces to equation-by-equation 2SLS, also with weights
    rs = np.random.RandomState(1234)
    n = 500
    z = rs.standard_normal((n, 2))
    x = rs.standard_normal(n)
    e = rs.standard_normal((n, 2))
    v = rs.standard_normal((n, 2)) + 0.5 * e
    endog = z @ np.array([[1.0, -0.3], [0.5, 1.0]]) + v
    exog = pd.DataFrame({"const": np.ones(n), "x": x})
    dep = np.column_stack(
        [1 + 0.5 * x + endog[:, 0] + e[:, 0], -1 + x - 0.5 * endog[:, 1] + e[:, 1]]
    )
    weights = rs.uniform(0.2, 3, n)
    instr = pd.DataFrame({"z": z[:, 0]})
    eqns = {}
    for i in range(2):
        eqns[f"eq{i}"] = {
            "dependent": dep[:, i],
            "exog": exog,
            "endog": pd.DataFrame({f"endog{i}": endog[:, i]}),
            "instruments": instr,
            "weights": weights,
        }
    res = IV3SLS(eqns).fit(cov_type="unadjusted")
    for key, eqn in eqns.items():
        iv2sls = IV2SLS(
            eqn["dependent"],
            eqn["exog"],
            eqn["endog"],
            eqn["instruments"],
            weights=weights,
        ).fit(cov_type="unadjusted")
        params = res.params[[f"{key}_{col}" for col in iv2sls.params.index]]
        assert_allclose(params.values, iv2sls.params.values)


def test_too_few_instruments():
    n = 200
    dep = np.random.standard_normal((n, 2))
    exog = np.random.standard_normal((n, 3))
    endog = np.random.standard_normal((n, 2))
    instr = np.random.standard_normal((n, 1))
    eqns = {}
    for i in range(2):
        eqns[f"eqn.{i}"] = (dep[:, i], exog, endog, instr)
    with pytest.raises(ValueError, match=r"Equation `eqn.0`"):
        IV3SLS(eqns)


def test_redundant_instruments():
    n = 200
    dep = np.random.standard_normal((n, 2))
    exog = np.random.standard_normal((n, 3))
    endog = np.random.standard_normal((n, 2))
    instr = np.random.standard_normal((n, 1))
    instr = np.concatenate([exog, instr], 1)
    eqns = {}
    for i in range(2):
        eqns[f"eqn.{i}"] = (dep[:, i], exog, endog, instr)
    with pytest.raises(
        ValueError, match=r"Equation eqn.0 instrument array is not full"
    ):
        IV3SLS(eqns)


def test_too_many_instruments():
    n = 50
    dep = np.random.standard_normal((n, 2))
    exog = np.random.standard_normal((n, 3))
    endog = np.random.standard_normal((n, 2))
    instr = np.random.standard_normal((n, n + 1))
    eqns = {}
    for i in range(2):
        eqns[f"eqn.{i}"] = (dep[:, i], exog, endog, instr)
    with pytest.raises(ValueError, match=r"Fewer observations than instruments"):
        IV3SLS(eqns)


def test_wrong_input_type():
    n = 200
    dep = np.random.standard_normal((n, 2))
    exog = np.random.standard_normal((n, 3))
    endog = np.random.standard_normal((n, 2))
    instr = np.random.standard_normal((n, 1))
    instr = np.concatenate([exog, instr], 1)
    eqns = [(dep[:, i], exog, endog, instr) for i in range(2)]
    with pytest.raises(TypeError, match=r"equations must be a dictionar"):
        IV3SLS(eqns)

    eqns = {}
    for i in range(2):
        eqns[i] = (dep[:, i], exog, endog, instr)
    with pytest.raises(ValueError, match=r"Equation labels \(keys\)"):
        IV3SLS(eqns)


def test_multivariate_iv():
    n = 250
    dep = np.random.standard_normal((n, 2))
    exog = np.random.standard_normal((n, 3))
    exog = DataFrame(exog, columns=[f"exog.{i}" for i in range(3)])
    endog = np.random.standard_normal((n, 2))
    endog = DataFrame(endog, columns=[f"endog.{i}" for i in range(2)])
    instr = np.random.standard_normal((n, 3))
    instr = DataFrame(instr, columns=[f"instr.{i}" for i in range(3)])
    eqns = {}
    for i in range(2):
        eqns[f"dependent.{i}"] = (dep[:, i], exog, endog, instr)
    mod = IV3SLS(eqns)
    res = mod.fit()

    common_mod = IV3SLS.multivariate_iv(dep, exog, endog, instr)
    common_res = common_mod.fit()

    assert_series_equal(res.params, common_res.params)


def test_multivariate_iv_bad_data():
    n = 250
    dep = np.random.standard_normal((n, 2))
    instr = np.random.standard_normal((n, 3))
    instr = DataFrame(instr, columns=[f"instr.{i}" for i in range(3)])

    with pytest.raises(ValueError, match=r"At least one of exog or endog"):
        IV3SLS.multivariate_iv(dep, None, None, instr)


def test_fitted(data):
    mod = IV3SLS(data)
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


def test_no_exog():
    data = generate_3sls_data_v2(nexog=0, const=False)
    mod = IV3SLS(data)
    res = mod.fit()

    data = generate_3sls_data_v2(nexog=0, const=False, omitted="drop")
    mod = IV3SLS(data)
    res2 = mod.fit()

    data = generate_3sls_data_v2(nexog=0, const=False, omitted="empty")
    mod = IV3SLS(data)
    res3 = mod.fit()

    data = generate_3sls_data_v2(nexog=0, const=False, output_dict=False)
    mod = IV3SLS(data)
    res4 = mod.fit()

    data = generate_3sls_data_v2(
        nexog=0, const=False, output_dict=False, omitted="empty"
    )
    mod = IV3SLS(data)
    res5 = mod.fit()
    assert_series_equal(res.params, res2.params)
    assert_series_equal(res.params, res3.params)
    assert_series_equal(res.params, res4.params)
    assert_series_equal(res.params, res5.params)


def test_no_endog():
    data = generate_3sls_data_v2(nendog=0, ninstr=0)
    mod = IV3SLS(data)
    res = mod.fit()

    data = generate_3sls_data_v2(nendog=0, ninstr=0, omitted="drop")
    mod = IV3SLS(data)
    res2 = mod.fit()

    data = generate_3sls_data_v2(nendog=0, ninstr=0, omitted="empty")
    mod = IV3SLS(data)
    res3 = mod.fit()

    data = generate_3sls_data_v2(nendog=0, ninstr=0, output_dict=False)
    mod = IV3SLS(data)
    res4 = mod.fit()

    data = generate_3sls_data_v2(nendog=0, ninstr=0, output_dict=False, omitted="empty")
    mod = IV3SLS(data)
    res5 = mod.fit()
    assert_series_equal(res.params, res2.params)
    assert_series_equal(res.params, res3.params)
    assert_series_equal(res.params, res4.params)
    assert_series_equal(res.params, res5.params)


def test_uneven_shapes():
    data = generate_3sls_data_v2()
    eq = data[next(iter(data.keys()))]
    eq["weights"] = np.ones(eq.dependent.shape[0] // 2)
    with pytest.raises(ValueError, match=r"Dependent, exogenous, endogenous"):
        IV3SLS(data)


def test_predict_simultaneous_equations():
    rs = np.random.RandomState(1234)
    e = rs.standard_normal((40000, 2))
    x = rs.standard_normal((40000, 2))
    y2 = x[:, 1] / 2 - x[:, 0] / 2 + e[:, 1] / 2 - e[:, 0] / 2
    y1 = x[:, 1] / 2 + x[:, 0] / 2 + e[:, 1] / 2 + e[:, 0] / 2
    df = pd.DataFrame(np.column_stack([y1, y2, x]), columns=["y1", "y2", "x1", "x2"])
    data = {
        "y1": {
            "dependent": df.y1,
            "exog": df.x1,
            "endog": df.y2,
            "instruments": df.x2,
        },
        "y2": {
            "dependent": df.y2,
            "exog": df.x2,
            "endog": df.y1,
            "instruments": df.x1,
        },
    }
    res = IV3SLS(data).fit()
    base_pred = res.predict(dataframe=True)
    pred_data = {
        "y1": {
            "exog": df.x1,
            "endog": df.y2,
        },
        "y2": {
            "exog": df.x2,
            "endog": df.y1,
        },
    }
    exog_pred_data = res.predict(pred_data, dataframe=True)
    assert_frame_equal(base_pred, exog_pred_data)

    rs = np.random.RandomState(12345)
    e = rs.standard_normal((1000, 2))
    x = rs.standard_normal((1000, 2))
    y2 = x[:, 1] / 2 - x[:, 0] / 2 + e[:, 1] / 2 - e[:, 0] / 2
    y1 = x[:, 1] / 2 + x[:, 0] / 2 + e[:, 1] / 2 + e[:, 0] / 2
    df = pd.DataFrame(np.column_stack([y1, y2, x]), columns=["y1", "y2", "x1", "x2"])
    pred_data = {
        "y1": {
            "exog": df.x1,
            "endog": df.y2,
        },
        "y2": {
            "exog": df.x2,
            "endog": df.y1,
        },
    }
    exog_pred_data = res.predict(pred_data, dataframe=True)
    assert exog_pred_data.shape == (1000, 2)
    assert_allclose(
        res.params.y1_x1 * df.x1 + res.params.y1_y2 * df.y2, exog_pred_data.iloc[:, 0]
    )
    assert_allclose(
        res.params.y2_x2 * df.x2 + res.params.y2_y1 * df.y1, exog_pred_data.iloc[:, 1]
    )


def test_common_regressors_different_instruments():
    # The regressors are the same in both equations but the instruments are not, so
    # three-stage least squares differs from equation by equation 2SLS
    rng = np.random.default_rng(1)
    nobs = 400
    exog = np.column_stack([np.ones(nobs), rng.standard_normal(nobs)])
    z = rng.standard_normal((nobs, 4))
    e = 0.8 * rng.standard_normal((nobs, 1)) + 0.6 * rng.standard_normal((nobs, 2))
    endog = (
        0.7 * z[:, [0]]
        + 0.7 * z[:, [2]]
        + 0.5 * e.sum(1, keepdims=True)
        + rng.standard_normal((nobs, 1))
    )
    y = [
        exog @ np.array([1.0, 0.5]) + 0.8 * endog[:, 0] + e[:, 0],
        exog @ np.array([-1.0, 0.3]) + 0.4 * endog[:, 0] + e[:, 1],
    ]
    instruments = [z[:, :2], z[:, 2:]]
    eqns = {
        f"eq{i}": {
            "dependent": y[i],
            "exog": exog,
            "endog": endog,
            "instruments": instruments[i],
        }
        for i in range(2)
    }
    res = IV3SLS(eqns).fit()
    assert res.method == "GLS"
    x = [np.column_stack([exog, endog])] * 2
    zs = [np.column_stack([exog, instruments[i]]) for i in range(2)]
    out = simple_3sls([v[:, None] for v in y], x, zs)
    assert_allclose(res.params.values, out.beta1.squeeze())
    assert not np.allclose(res.params, IV3SLS(eqns).fit(method="ols").params)

    # With the same instruments there is nothing to gain from GLS
    shared = z[:, :2]
    for eqn in eqns.values():
        eqn["instruments"] = shared
    mod = IV3SLS(eqns)
    assert mod._common_exog
    assert mod.fit().method == "OLS"


@pytest.mark.parametrize("empty_endog", [None, pd.DataFrame()])
def test_equation_summary_instruments_without_endog(empty_endog):
    rng = np.random.default_rng(123)
    nobs = 60
    df = DataFrame(
        rng.standard_normal((nobs, 9)),
        columns=["y1", "y2", "y3", "x1", "x2", "x3", "e2", "z1", "z2"],
    )
    endog_eq1 = (
        DataFrame(index=df.index) if isinstance(empty_endog, DataFrame) else empty_endog
    )
    eqns = {
        "eq1": {
            "dependent": df[["y1"]],
            "exog": df[["x1"]],
            "endog": endog_eq1,
            "instruments": df[["z1"]],
        },
        "eq2": {
            "dependent": df[["y2"]],
            "exog": df[["x2"]],
            "endog": df[["e2"]],
            "instruments": df[["z2"]],
        },
        "eq3": {
            "dependent": df[["y3"]],
            "exog": df[["x3"]],
        },
    }
    res = IV3SLS(eqns).fit()
    sys_summary = res.summary.as_text()
    assert "Instruments" in sys_summary
    assert "z1" in sys_summary

    eq1_summary = res.equations["eq1"].summary.as_text()
    assert "Instruments: z1" in eq1_summary
    assert "Endogenous:" not in eq1_summary

    eq2_summary = res.equations["eq2"].summary.as_text()
    assert "Endogenous: e2" in eq2_summary
    assert "Instruments: z2" in eq2_summary

    eq3_summary = res.equations["eq3"].summary.as_text()
    assert "Endogenous:" not in eq3_summary
    assert "Instruments:" not in eq3_summary
