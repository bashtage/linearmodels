from linearmodels.compat.statsmodels import Summary

from numpy import asarray
from numpy.testing import assert_allclose
from pandas import DataFrame
from pandas.testing import assert_frame_equal, assert_series_equal
import pytest

from linearmodels.iv.data import IVData
from linearmodels.iv.model import IV2SLS, IVGMM, IVGMMCUE, IVLIML
from linearmodels.tests.iv._utility import generate_data
from linearmodels.tests.panel._utility import assert_frame_similar


@pytest.fixture(scope="module")
def data():
    return generate_data()


@pytest.fixture(scope="module", params=[IV2SLS, IVLIML, IVGMM, IVGMMCUE])
def model(request):
    return request.param


def result_checker(res):
    for attr in dir(res):
        if attr.startswith("_") or attr in (
            "test_linear_constraint",
            "wald_test",
            "tf_conf_int",
        ):
            continue
        print(attr)
        if attr == "summary":
            print(attr)
        if attr == "first_stage":
            result_checker(getattr(res, attr))
        _attr = getattr(res, attr)
        if callable(_attr):
            _attr()
        else:
            assert isinstance(_attr, object)
            assert isinstance(str(_attr), str)


# IVGMM and IVGMMCUE warn about the default bandwidth of the kernel
# covariance, which is tested in test_gmm_kernel_bandwidth.py, so the bandwidth
# is given
def test_results(data, model):
    mod = model(data.dep, data.exog, data.endog, data.instr)
    # OLS-like results
    result_checker(model(data.dep, data.exog, None, None).fit())

    result_checker(mod.fit(cov_type="unadjusted"))
    result_checker(mod.fit(cov_type="robust"))
    result_checker(mod.fit(cov_type="kernel", bandwidth=5))
    result_checker(mod.fit(cov_type="clustered", clusters=data.clusters))


def test_results_single(data, model):
    mod = model(data.dep, data.exog[:, 0], data.endog[:, 0], data.instr[:, 0])
    result_checker(mod.fit(cov_type="unadjusted"))
    result_checker(mod.fit(cov_type="robust"))
    result_checker(mod.fit(cov_type="kernel", bandwidth=5))
    result_checker(mod.fit(cov_type="clustered", clusters=data.clusters))


def test_results_no_exog(data, model):
    mod = model(data.dep, None, data.endog[:, 0], data.instr[:, 0])
    result_checker(mod.fit(cov_type="unadjusted"))
    result_checker(mod.fit(cov_type="robust"))
    result_checker(mod.fit(cov_type="kernel", bandwidth=5))
    result_checker(mod.fit(cov_type="clustered", clusters=data.clusters))


def test_fitted_predict(data, model):
    mod = model(data.dep, None, data.endog, data.instr)
    res = mod.fit()
    assert_series_equal(res.idiosyncratic, res.resids)
    y = mod.dependent.pandas
    expected = asarray(y) - asarray(res.resids)[:, None]
    expected = DataFrame(expected, y.index, ["fitted_values"])
    assert_frame_similar(expected, res.fitted_values)
    assert_allclose(expected, res.fitted_values)
    pred = res.predict()
    nobs = res.resids.shape[0]
    assert isinstance(pred, DataFrame)
    assert pred.shape == (nobs, 1)
    pred = res.predict(idiosyncratic=True, missing=True)
    nobs = IVData(data.dep).pandas.shape[0]
    assert pred.shape == (nobs, 2)
    assert list(pred.columns) == ["fitted_values", "residual"]


def test_fitted_predict_exception(data, model):
    mod = model(data.dep, None, data.endog, data.instr)
    res = mod.fit()
    df = DataFrame([[1]])
    with pytest.raises(ValueError, match=r"Unable to use data when the model was "):
        res.predict(data=df)


def test_predict_no_selection(data, model):
    mod = model(data.dep, None, data.endog, data.instr)
    res = mod.fit()
    with pytest.raises(ValueError, match=r"At least one output must be selected"):
        res.predict(fitted=False, idiosyncratic=False, missing=True)


@pytest.mark.parametrize("include_vars", ["exog", "both", "endog"])
def test_fitted_predict_combinations(data, model, include_vars):
    args = (data.dep,)
    if include_vars in ("exog", "both"):
        args += (data.exog,)
    else:
        args += (None,)
    if include_vars in ("endog", "both"):
        args += (data.endog, data.instr)
    else:
        args += (None, None)

    mod = model(*args)
    res = mod.fit()
    assert_series_equal(res.idiosyncratic, res.resids)
    y = mod.dependent.pandas
    expected = asarray(y) - asarray(res.resids)[:, None]
    expected = DataFrame(expected, y.index, ["fitted_values"])
    assert_frame_similar(expected, res.fitted_values)
    assert_allclose(expected, res.fitted_values)
    pred = res.predict()
    pred2 = res.predict(exog=args[1], endog=args[2])
    pred2.columns = pred.columns
    assert_frame_equal(pred, pred2)
    nobs = res.resids.shape[0]
    assert isinstance(pred, DataFrame)
    assert pred.shape == (nobs, 1)
    pred = res.predict(idiosyncratic=True, missing=True)
    nobs = IVData(data.dep).pandas.shape[0]
    assert pred.shape == (nobs, 2)
    assert list(pred.columns) == ["fitted_values", "residual"]


def test_first_stage_summary_int_columns(data, model):
    exog_arr = data.exog[:, :2]
    endog_arr = data.endog[:, :1]
    instr_arr = data.instr[:, :2]

    exog = DataFrame(exog_arr, columns=[10, 11])
    endog = DataFrame(endog_arr, columns=[0])
    instr = DataFrame(instr_arr, columns=[20, 21])

    exog_str = DataFrame(exog_arr, columns=["10", "11"])
    endog_str = DataFrame(endog_arr, columns=["0"])
    instr_str = DataFrame(instr_arr, columns=["20", "21"])

    res = model(data.dep, exog, endog, instr).fit()
    res_str = model(data.dep, exog_str, endog_str, instr_str).fit()

    fs = res.first_stage
    fs_str = res_str.first_stage
    assert list(fs.diagnostics.index) == [0]
    assert list(fs.individual.keys()) == ["0"]
    assert_frame_equal(
        fs.diagnostics.reset_index(drop=True),
        fs_str.diagnostics.reset_index(drop=True),
    )

    smry = fs.summary
    smry_str = fs_str.summary
    assert isinstance(smry, Summary)
    assert str(fs) == smry_str.as_text()
    assert smry.as_csv() == smry_str.as_csv()
    assert smry.as_html() == smry_str.as_html()
    assert smry.as_latex() == smry_str.as_latex()

    smry, smry_str = res.summary, res_str.summary
    assert smry.extra_txt == smry_str.extra_txt
    assert smry.tables[1].as_text() == smry_str.tables[1].as_text()


@pytest.mark.parametrize(
    ("exog_cols", "endog_cols", "instr_cols"),
    [
        ([10, 11], [0, 1], [20, 21, 22]),
        (["x0", "x1"], [0, "e1"], ["z0", "z1", "z2"]),
        (["x0", "x1"], [1.5, 2.5], ["z0", "z1", "z2"]),
    ],
)
def test_first_stage_summary_non_str_columns(data, exog_cols, endog_cols, instr_cols):
    exog_arr = data.exog[:, : len(exog_cols)]
    endog_arr = data.endog[:, : len(endog_cols)]
    instr_arr = data.instr[:, : len(instr_cols)]

    exog = DataFrame(exog_arr, columns=exog_cols)
    endog = DataFrame(endog_arr, columns=endog_cols)
    instr = DataFrame(instr_arr, columns=instr_cols)

    exog_str = DataFrame(exog_arr, columns=[str(c) for c in exog_cols])
    endog_str = DataFrame(endog_arr, columns=[str(c) for c in endog_cols])
    instr_str = DataFrame(instr_arr, columns=[str(c) for c in instr_cols])

    res = IV2SLS(data.dep, exog, endog, instr).fit()
    res_str = IV2SLS(data.dep, exog_str, endog_str, instr_str).fit()

    fs = res.first_stage
    fs_str = res_str.first_stage
    assert list(fs.diagnostics.index) == list(endog_cols)
    assert list(fs.individual.keys()) == [str(c) for c in endog_cols]
    assert fs.summary.as_text() == fs_str.summary.as_text()

    smry, smry_str = res.summary, res_str.summary
    assert smry.extra_txt == smry_str.extra_txt
    assert smry.tables[1].as_text() == smry_str.tables[1].as_text()
