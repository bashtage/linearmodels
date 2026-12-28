from typing import cast

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
from pandas.testing import assert_frame_equal, assert_series_equal
import pytest

from linearmodels.iv import IV2SLS
from linearmodels.iv.data import IVData
from linearmodels.shared.exceptions import MissingValueWarning
from linearmodels.typing.data import BoolArray

try:
    import xarray as xr

    MISSING_XARRAY = False
except ImportError:
    MISSING_XARRAY = True


def test_numpy_2d() -> None:
    x = np.empty((10, 2))
    xdh = IVData(x)
    assert xdh.ndim == x.ndim
    assert xdh.cols == ["x.0", "x.1"]
    assert xdh.rows == list(np.arange(10))
    assert_equal(xdh.ndarray, x)
    df = pd.DataFrame(x, columns=xdh.cols, index=xdh.rows)
    assert_frame_equal(xdh.pandas, df)
    assert xdh.shape == (10, 2)
    assert xdh.labels == {0: xdh.rows, 1: xdh.cols}


def test_numpy_1d() -> None:
    x = np.empty(10)
    xdh = IVData(x)
    assert xdh.ndim == 2
    assert xdh.cols == ["x"]
    assert xdh.rows == list(np.arange(10))
    assert_equal(xdh.ndarray, x[:, None])
    df = pd.DataFrame(x[:, None], columns=xdh.cols, index=xdh.rows)
    assert_frame_equal(xdh.pandas, df)
    assert xdh.shape == (10, 1)


def test_pandas_df_numeric() -> None:
    x = np.empty((10, 2))
    index = pd.date_range("2017-01-01", periods=10)
    xdf = pd.DataFrame(x, columns=["a", "b"], index=index)
    xdh = IVData(xdf)
    assert xdh.ndim == 2
    assert xdh.cols == list(xdf.columns)
    assert xdh.rows == list(xdf.index)
    assert_equal(xdh.ndarray, x)
    df = pd.DataFrame(x, columns=xdh.cols, index=xdh.rows).asfreq("D")
    assert_frame_equal(xdh.pandas, df)
    assert xdh.shape == (10, 2)


def test_pandas_series_numeric() -> None:
    x = np.empty(10)
    index = pd.date_range("2017-01-01", periods=10)
    xs = pd.Series(x, name="charlie", index=index)
    xdh = IVData(xs)
    assert xdh.ndim == 2
    assert xdh.cols == [xs.name]
    assert xdh.rows == list(xs.index)
    assert_equal(xdh.ndarray, x[:, None])
    df = pd.DataFrame(x[:, None], columns=xdh.cols, index=xdh.rows).asfreq("D")
    assert_frame_equal(xdh.pandas, df)
    assert xdh.shape == (10, 1)


@pytest.mark.skipif(MISSING_XARRAY, reason="xarray not installed")
def test_xarray_1d() -> None:
    x_np = np.random.randn(10)
    x = xr.DataArray(x_np)
    dh = IVData(x, "some_variable")
    assert_equal(dh.ndarray, x_np[:, None])
    assert dh.rows == list(np.arange(10))
    assert dh.cols == ["some_variable.0"]
    expected = pd.DataFrame(x_np, columns=dh.cols, index=dh.rows)
    assert_frame_equal(expected, dh.pandas)

    index = pd.date_range("2017-01-01", periods=10)
    x = xr.DataArray(x_np, [("time", index)])
    dh = IVData(x, "some_variable")
    assert_equal(dh.ndarray, x_np[:, None])
    assert_series_equal(pd.Series(dh.rows), pd.Series(list(index)))
    assert dh.cols == ["some_variable.0"]
    expected = pd.DataFrame(x_np[:, None], columns=dh.cols, index=dh.rows)
    assert_frame_equal(expected, dh.pandas)


@pytest.mark.skipif(MISSING_XARRAY, reason="xarray not installed")
def test_xarray_2d() -> None:
    x_np = np.random.randn(10, 2)
    x = xr.DataArray(x_np)
    dh = IVData(x)
    assert_equal(dh.ndarray, x_np)
    assert dh.rows == list(np.arange(10))
    assert dh.cols == ["x.0", "x.1"]
    expected = pd.DataFrame(x_np, columns=dh.cols, index=dh.rows)
    assert_frame_equal(expected, dh.pandas)

    index = pd.date_range("2017-01-01", periods=10)
    x = xr.DataArray(x_np, [("time", index), ("variables", ["apple", "banana"])])
    dh = IVData(x)
    assert_equal(dh.ndarray, x_np)
    assert_series_equal(pd.Series(dh.rows), pd.Series(list(index)))
    assert dh.cols == ["apple", "banana"]
    expected = pd.DataFrame(x_np, columns=dh.cols, index=dh.rows)
    assert_frame_equal(expected, dh.pandas)


def test_invalid_types() -> None:
    with pytest.raises(ValueError, match=r"x has too many dims."):
        IVData(np.empty((1, 1, 1)))
    with pytest.raises(ValueError, match=r"x has too many dims"):
        IVData(np.empty((10, 2, 2)))

    class AnotherClass:
        _ndim = 2

        @property
        def ndim(self) -> int:
            return self._ndim

    with pytest.raises(TypeError, match=r"x must be array_like.*Got AnotherClass"):
        # Intentional typing failure
        IVData(AnotherClass())


def test_string_cat_equiv() -> None:
    s1 = pd.Series(["a", "b", "a", "b", "c", "d", "a", "b"])
    s2 = pd.Series(np.arange(8.0))
    s3 = pd.Series(
        ["apple", "banana", "apple", "banana", "cherry", "date", "apple", "banana"]
    )
    df = pd.DataFrame({"string": s1, "number": s2, "other_string": s3})
    dh = IVData(df)
    df_cat = df.copy()
    df_cat["string"] = df_cat["string"].astype("category")
    dh_cat = IVData(df_cat)
    assert_frame_equal(dh.pandas, dh_cat.pandas)


def test_existing_datahandler() -> None:
    x = np.empty((10, 2))
    index = pd.date_range("2017-01-01", periods=10)
    xdf = pd.DataFrame(x, columns=["a", "b"], index=index)
    xdh = IVData(xdf)
    xdh2 = IVData(xdh)
    assert xdh is not xdh2
    assert xdh.cols == xdh2.cols
    assert xdh.rows == xdh2.rows
    assert_equal(xdh.ndarray, xdh2.ndarray)
    assert xdh.ndim == xdh2.ndim
    assert_frame_equal(xdh.pandas, xdh2.pandas)


def test_categorical() -> None:
    index = pd.date_range("2017-01-01", periods=10)
    cat = pd.Categorical(["a", "b", "a", "b", "a", "a", "b", "c", "c", "a"])
    num = np.empty(10)
    df = pd.DataFrame({"cat": cat, "num": num}, index=index)
    dh = IVData(df)
    assert dh.ndim == 2
    assert dh.shape == (10, 3)
    assert sorted(dh.cols) == sorted(["cat.b", "cat.c", "num"])
    assert dh.rows == list(index)
    assert_equal(dh.pandas["num"].values, num)
    assert_equal(
        dh.pandas["cat.b"].values, cast("BoolArray", (cat == "b")).astype(float)
    )
    assert_equal(
        dh.pandas["cat.c"].values, cast("BoolArray", (cat == "c")).astype(float)
    )


def test_categorical_series() -> None:
    index = pd.date_range("2017-01-01", periods=10)
    cat = pd.Categorical(["a", "b", "a", "b", "a", "a", "b", "c", "c", "a"])
    s = pd.Series(cat, name="cat", index=index)
    dh = IVData(s)
    assert dh.ndim == 2
    assert dh.shape == (10, 2)
    assert sorted(dh.cols) == sorted(["cat.b", "cat.c"])
    assert dh.rows == list(index)
    assert_equal(
        dh.pandas["cat.b"].values, cast("BoolArray", (cat == "b")).astype(float)
    )
    assert_equal(
        dh.pandas["cat.c"].values, cast("BoolArray", (cat == "c")).astype(float)
    )


def test_categorical_no_conversion() -> None:
    index = pd.date_range("2017-01-01", periods=10)
    cat = pd.Categorical(["a", "b", "a", "b", "a", "a", "b", "c", "c", "a"])
    s = pd.Series(cat, index=index, name="cat")
    dh = IVData(s, convert_dummies=False)
    assert dh.ndim == 2
    assert dh.shape == (10, 1)
    assert dh.cols == ["cat"]
    assert dh.rows == list(index)
    df = pd.DataFrame(s)
    assert_frame_equal(dh.pandas, df)


def test_categorical_keep_first() -> None:
    index = pd.date_range("2017-01-01", periods=10)
    cat = pd.Categorical(["a", "b", "a", "b", "a", "a", "b", "c", "c", "a"])
    num = np.empty(10)
    df = pd.DataFrame({"cat": cat, "num": num}, index=index)
    dh = IVData(df, drop_first=False)
    assert dh.ndim == 2
    assert dh.shape == (10, 4)
    assert sorted(dh.cols) == sorted(["cat.a", "cat.b", "cat.c", "num"])
    assert dh.rows == list(index)
    assert_equal(dh.pandas["num"].values, num)
    assert_equal(
        dh.pandas["cat.a"].values, cast("BoolArray", (cat == "a")).astype(float)
    )
    assert_equal(
        dh.pandas["cat.b"].values, cast("BoolArray", (cat == "b")).astype(float)
    )
    assert_equal(
        dh.pandas["cat.c"].values, cast("BoolArray", (cat == "c")).astype(float)
    )


def test_nobs_missing_error() -> None:
    with pytest.raises(ValueError, match=r"nobs required whe"):
        IVData(None)


def test_incorrect_nobs() -> None:
    x = np.empty((10, 1))
    with pytest.raises(ValueError, match=r"Array required to have"):
        IVData(x, nobs=100)


def test_mixed_data() -> None:
    s = pd.Series([1, 2, "a", -3.0])
    with pytest.raises(ValueError, match=r"Only numeric, string  or categorica"):
        IVData(s)


def test_duplicate_column_names():
    x = pd.DataFrame(np.ones((3, 2)), columns=["x", "x"])
    with pytest.raises(ValueError, match=r"DataFrame contains duplicate column names"):
        IVData(x)


@pytest.mark.parametrize("drop_first", [True, False])
def test_categorical_missing_values(drop_first: bool) -> None:
    values = pd.Series(pd.Categorical(["a", None, "b", "a"]), name="group")
    data = IVData(values, drop_first=drop_first)
    assert_equal(data.isnull.to_numpy(), [False, True, False, False])
    assert np.isnan(data.ndarray[1]).all()
    assert_equal(data.pandas["group.b"].iloc[[0, 2, 3]].to_numpy(), [0, 1, 0])
    data.drop(data.isnull)
    assert data.rows == [0, 2, 3]
    assert not data.isnull.any()


@pytest.mark.parametrize("drop_first", [True, False])
def test_categorical_missing_values_with_unused_category(drop_first: bool) -> None:
    values = pd.Series(
        pd.Categorical(["a", None, "b", "a"], categories=["a", "b", "unused"]),
        name="group",
    )
    data = IVData(values, drop_first=drop_first)
    assert "group.unused" not in data.cols
    assert_equal(data.isnull.to_numpy(), [False, True, False, False])


def test_categorical_all_missing_values() -> None:
    # No dummy column is used, so the columns are kept and every observation is
    # missing
    values = pd.Series(
        pd.Categorical([None, None, None], categories=["a", "b"]), name="group"
    )
    data = IVData(values, drop_first=False)
    assert data.cols == ["group.a", "group.b"]
    assert data.isnull.all()
    assert np.isnan(data.ndarray).all()


def test_categorical_missing_values_in_several_columns() -> None:
    frame = pd.DataFrame(
        {
            "g": pd.Categorical(["a", None, "b", "a", "b"]),
            "h": pd.Categorical(["x", "y", None, "y", "x"]),
            "v": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )
    data = IVData(frame)
    assert_equal(data.isnull.to_numpy(), [False, True, True, False, False])


def test_categorical_missing_values_in_a_model() -> None:
    # The observations with a missing category are dropped with a warning, and the
    # estimates are those of the model without them
    rng = np.random.default_rng(858)
    nobs = 200
    labels = rng.choice(["a", "b", "c"], nobs).astype(object)
    labels[rng.choice(nobs, 20, replace=False)] = None
    x = rng.standard_normal(nobs)
    y = 1 + x + 0.5 * (labels == "b") - 0.7 * (labels == "c")
    y = y + rng.standard_normal(nobs)
    exog = pd.DataFrame({"const": 1.0, "x": x, "g": pd.Categorical(labels)})
    with pytest.warns(MissingValueWarning, match="missing values"):
        res = IV2SLS(y, exog, None, None).fit()

    keep = exog["g"].notna().to_numpy()
    dummies = pd.get_dummies(
        exog["g"][keep], prefix="g", prefix_sep=".", drop_first=True, dtype=float
    )
    regressors = np.column_stack([np.ones(keep.sum()), x[keep], dummies])
    expected = np.linalg.lstsq(regressors, y[keep], rcond=None)[0]
    assert res.nobs == keep.sum()
    assert list(res.params.index) == ["const", "x", "g.b", "g.c"]
    assert_allclose(res.params, expected, rtol=1e-10)


@pytest.mark.parametrize("dtype", ["object", "str", "string"])
@pytest.mark.parametrize("drop_first", [True, False])
def test_strings_with_missing_values_match_categoricals(
    dtype: str, drop_first: bool
) -> None:
    values = pd.Series(["US", "UK", None, "US"], dtype=dtype, name="country")
    original = values.copy()
    data = IVData(values, drop_first=drop_first)
    expected = IVData(values.astype("category"), drop_first=drop_first)
    assert_frame_equal(data.pandas, expected.pandas)
    assert_equal(data.isnull.to_numpy(), [False, False, True, False])
    assert_series_equal(values, original)


def test_string_missing_values_in_a_model() -> None:
    frame = pd.DataFrame(
        {
            "country": ["US", "UK", None, "US", "UK", "US"],
            "constant": 1.0,
        }
    )
    y = pd.Series([1.0, 2.0, 100.0, 2.0, 3.0, 4.0])
    with pytest.warns(MissingValueWarning):
        result = IV2SLS(y, frame, None, None).fit()
    observed = frame["country"].notna()
    expected = IV2SLS(y[observed], frame.loc[observed], None, None).fit()
    assert result.nobs == 5
    assert_allclose(result.params, expected.params, rtol=1e-12)


@pytest.mark.parametrize("dtype", ["object", "str", "string"])
def test_strings_all_missing_values_raise(dtype: str) -> None:
    values = pd.Series([None, None, None], dtype=dtype, name="country")
    with pytest.raises(ValueError, match="categorical data permitted"):
        IVData(values)


@pytest.mark.parametrize("name", [0, 0.0, False, ""])
def test_pandas_series_falsy_name_preserved(name: object) -> None:
    s = pd.Series([1.0, 2.0, 3.0], name=name)
    dh = IVData(s, var_name="dependent")
    assert dh.cols == [name]
    assert type(dh.cols[0]) is type(name)
    assert_frame_equal(dh.pandas, pd.DataFrame({name: s}))


def test_pandas_series_unnamed_uses_var_name() -> None:
    s = pd.Series([1.0, 2.0, 3.0])
    assert s.name is None
    assert IVData(s).cols == ["x"]
    dh = IVData(s, var_name="dependent")
    assert dh.cols == ["dependent"]
    assert_frame_equal(dh.pandas, pd.DataFrame({"dependent": s}))


def test_pandas_series_zero_name_matches_dataframe_and_categorical() -> None:
    df = pd.DataFrame([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    from_series = IVData(df[0], var_name="dependent")
    from_frame = IVData(df[[0]], var_name="dependent")
    assert from_series.cols == [0]
    assert from_series.cols == from_frame.cols
    assert_frame_equal(from_series.pandas, from_frame.pandas)

    cat = pd.Series(pd.Categorical(["a", "b", "a", "c"]), name=0)
    dh_cat = IVData(cat, var_name="group")
    assert dh_cat.cols == ["0.b", "0.c"]
    assert_frame_equal(dh_cat.pandas, IVData(cat.to_frame(), var_name="group").pandas)


def test_iv2sls_preserves_zero_named_dependent_series() -> None:
    rng = np.random.default_rng(31)
    nobs = 20
    df = pd.DataFrame(
        np.column_stack(
            [rng.standard_normal(nobs), np.ones(nobs), rng.standard_normal(nobs)]
        )
    )
    mod = IV2SLS(df[0], df[[1, 2]], None, None)
    assert mod.dependent.cols == [0]
    res = mod.fit(method="qr")
    assert res.model.dependent.cols == [0]
