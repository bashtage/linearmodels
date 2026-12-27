from numpy import arange, asarray
from numpy.testing import assert_allclose
from pandas import CategoricalIndex, DataFrame, Index, MultiIndex
from pandas.testing import assert_frame_equal, assert_index_equal, assert_series_equal
import pytest

from linearmodels.iv.data import IVData
from linearmodels.iv.model import IV2SLS, IVGMM, IVGMMCUE, IVLIML
from linearmodels.shared.exceptions import IndexWarning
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
        if attr.startswith("_") or attr in ("test_linear_constraint", "wald_test"):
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


@pytest.mark.parametrize(
    ("exog_index", "endog_index"),
    [
        (Index([100, 101, 102, 103, 104]), Index([200, 201, 202, 203, 204])),
        (Index(["a", "b", "c", "d", "e"]), Index(["e", "d", "c", "b", "a"])),
        (
            MultiIndex.from_tuples([("a", 1), ("a", 2), ("b", 1), ("b", 2), ("c", 1)]),
            Index(arange(5)),
        ),
        (
            CategoricalIndex(["a", "b", "c", "d", "e"]),
            CategoricalIndex(["x", "y", "z", "u", "v"]),
        ),
        (Index([0, 0, 1, 1, 2]), Index([10, 11, 12, 13, 14])),
    ],
)
def test_predict_mismatched_indices_align_to_exog(data, exog_index, endog_index):
    mod = IV2SLS(data.dep, data.exog, data.endog, data.instr)
    res = mod.fit()
    exog_arr = data.exog[:5]
    endog_arr = data.endog[:5]
    expected_values = res.predict(exog=exog_arr, endog=endog_arr).to_numpy()

    exog = DataFrame(exog_arr, index=exog_index)
    endog = DataFrame(endog_arr, index=endog_index)
    original_endog_index = endog.index.copy()

    with pytest.warns(IndexWarning, match="index of exog"):
        pred_model = mod.predict(res.params, exog=exog, endog=endog)
    with pytest.warns(IndexWarning, match="index of exog"):
        pred_results = res.predict(exog=exog, endog=endog)

    expected = DataFrame(expected_values, index=exog.index, columns=["predictions"])
    assert_frame_equal(pred_model, expected)
    assert_frame_equal(pred_results, expected)
    assert_index_equal(endog.index, original_endog_index)
