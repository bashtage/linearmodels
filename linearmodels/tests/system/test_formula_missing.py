"""
Missing values in the formulas of the system models are dropped in every block.

The formulas of the system models are parsed by the parser of the IV models. A missing value
in the dependent variable, the endogenous regressors or the instruments raised an error,
while a missing value in the exogenous regressors, and in the arrays that the models
use, dropped the observation and raised a MissingValueWarning.
"""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from linearmodels.shared.exceptions import MissingValueWarning
from linearmodels.system import IV3SLS, SUR, IVSystemGMM

NOBS = 150
ROWS = [3, 40]
IV_FORMULA = {"eq1": "y1 ~ 1 + x1 + [e1 ~ z1 + z2]", "eq2": "y2 ~ 1 + x2"}
SUR_FORMULA = {"eq1": "y1 ~ 1 + x1", "eq2": "y2 ~ 1 + x2"}


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        rng.standard_normal((NOBS, 7)),
        columns=["y1", "y2", "x1", "x2", "e1", "z1", "z2"],
    )
    df["e1"] = df["e1"] + df["z1"] + df["z2"]
    df["y1"] = df["y1"] + df["e1"]
    return df


@pytest.mark.parametrize("cls", [IV3SLS, IVSystemGMM])
@pytest.mark.parametrize("column", ["y1", "x1", "e1", "z1", "y2", "x2"])
def test_missing_value_in_each_block(frame, cls, column):
    data = frame.copy()
    data.iloc[ROWS, data.columns.get_loc(column)] = np.nan
    with pytest.warns(MissingValueWarning, match="missing values"):
        mod = cls.from_formula(IV_FORMULA, data)
    res = mod.fit()
    expected = cls.from_formula(IV_FORMULA, frame.drop(index=ROWS)).fit()
    assert res.nobs == expected.nobs
    assert_allclose(res.params, expected.params, rtol=1e-8)
    assert_allclose(res.cov, expected.cov, rtol=1e-6)


@pytest.mark.parametrize("column", ["y1", "x1", "y2", "x2"])
def test_sur_missing_value_in_each_block(frame, column):
    data = frame.copy()
    data.iloc[ROWS, data.columns.get_loc(column)] = np.nan
    with pytest.warns(MissingValueWarning, match="missing values"):
        mod = SUR.from_formula(SUR_FORMULA, data)
    res = mod.fit()
    expected = SUR.from_formula(SUR_FORMULA, frame.drop(index=ROWS)).fit()
    assert_allclose(res.params, expected.params, rtol=1e-8)


@pytest.mark.parametrize(
    ("cls", "formula"),
    [
        (SUR, SUR_FORMULA),
        (IV3SLS, IV_FORMULA),
        (IVSystemGMM, IV_FORMULA),
    ],
)
def test_out_of_sample_predict_missing(frame, cls, formula):
    res = cls.from_formula(formula, frame).fit()
    new = frame.iloc[:7].copy()
    # Row 1 missing in eq1 only; row 3 missing in both equations
    new.iloc[1, new.columns.get_loc("x1")] = np.nan
    new.iloc[3, new.columns.get_loc("x1")] = np.nan
    new.iloc[3, new.columns.get_loc("x2")] = np.nan

    raw = res.model.predict(res.params, data=new)

    # missing=True preserves all rows and equation columns
    df_keep = res.predict(data=new, missing=True, dataframe=True)
    pd.testing.assert_frame_equal(df_keep, raw)
    dict_keep = res.predict(data=new, missing=True, dataframe=False)
    assert list(dict_keep.keys()) == ["eq1", "eq2"]
    for col in ["eq1", "eq2"]:
        pd.testing.assert_series_equal(dict_keep[col], raw[col])

    # missing=False drops all-NaN rows in DataFrame output and NaNs per equation in dict
    df_drop = res.predict(data=new, missing=False, dataframe=True)
    assert list(df_drop.columns) == ["eq1", "eq2"]
    assert list(df_drop.index) == [0, 1, 2, 4, 5, 6]
    pd.testing.assert_frame_equal(df_drop, raw.drop(index=[3]))

    dict_drop = res.predict(data=new, missing=False, dataframe=False)
    assert list(dict_drop["eq1"].index) == [0, 2, 4, 5, 6]
    assert list(dict_drop["eq2"].index) == [0, 1, 2, 4, 5, 6]
    pd.testing.assert_series_equal(dict_drop["eq1"], raw["eq1"].dropna())
    pd.testing.assert_series_equal(dict_drop["eq2"], raw["eq2"].dropna())
    pd.testing.assert_frame_equal(pd.concat(dict_drop, axis=1).sort_index(), df_drop)


def test_out_of_sample_predict_all_missing_column(frame):
    res = SUR.from_formula(SUR_FORMULA, frame).fit()
    new = frame.iloc[:5].copy()
    new["x1"] = np.nan

    raw = res.model.predict(res.params, data=new)

    df_keep = res.predict(data=new, missing=True, dataframe=True)
    pd.testing.assert_frame_equal(df_keep, raw)

    # An equation column that is all NaN must not be dropped along axis=1
    df_drop = res.predict(data=new, missing=False, dataframe=True)
    assert list(df_drop.columns) == ["eq1", "eq2"]
    pd.testing.assert_frame_equal(df_drop, raw)

    dict_drop = res.predict(data=new, missing=False, dataframe=False)
    assert len(dict_drop["eq1"]) == 0
    pd.testing.assert_series_equal(dict_drop["eq2"], raw["eq2"])
    pd.testing.assert_frame_equal(pd.concat(dict_drop, axis=1).sort_index(), df_drop)

    # If all equations are all-NaN, rows are dropped while equation columns remain
    all_nan = new.copy()
    all_nan["x2"] = np.nan
    df_empty = res.predict(data=all_nan, missing=False, dataframe=True)
    assert df_empty.shape == (0, 2)
    assert list(df_empty.columns) == ["eq1", "eq2"]
    df_all_nan_keep = res.predict(data=all_nan, missing=True, dataframe=True)
    assert df_all_nan_keep.shape == (5, 2)
    assert df_all_nan_keep.isna().all().all()


def test_out_of_sample_predict_equations_missing():
    rng = np.random.default_rng(1)
    n = 60
    eqns = {
        "eq1": {
            "dependent": pd.Series(rng.standard_normal(n)),
            "exog": pd.DataFrame({"c": np.ones(n), "x1": rng.standard_normal(n)}),
        },
        "eq2": {
            "dependent": pd.Series(rng.standard_normal(n)),
            "exog": pd.DataFrame({"c": np.ones(n), "x2": rng.standard_normal(n)}),
        },
    }
    res = SUR(eqns).fit()

    oos = {
        "eq1": {"exog": eqns["eq1"]["exog"].iloc[:6].copy()},
        "eq2": {"exog": eqns["eq2"]["exog"].iloc[:6].copy()},
    }
    oos["eq1"]["exog"].iloc[1, 1] = np.nan
    oos["eq1"]["exog"].iloc[4, 1] = np.nan
    oos["eq2"]["exog"].iloc[4, 1] = np.nan

    raw = res.model.predict(res.params, equations=oos)
    df_keep = res.predict(equations=oos, missing=True, dataframe=True)
    df_drop = res.predict(equations=oos, missing=False, dataframe=True)
    dict_keep = res.predict(equations=oos, missing=True, dataframe=False)
    dict_drop = res.predict(equations=oos, missing=False, dataframe=False)

    pd.testing.assert_frame_equal(df_keep, raw)
    pd.testing.assert_frame_equal(df_drop, raw.drop(index=[4]))
    assert df_drop.shape[0] < df_keep.shape[0]
    pd.testing.assert_series_equal(dict_keep["eq1"], raw["eq1"])
    pd.testing.assert_series_equal(dict_keep["eq2"], raw["eq2"])
    pd.testing.assert_series_equal(dict_drop["eq1"], raw["eq1"].dropna())
    pd.testing.assert_series_equal(dict_drop["eq2"], raw["eq2"].dropna())
    pd.testing.assert_frame_equal(pd.concat(dict_drop, axis=1).sort_index(), df_drop)
