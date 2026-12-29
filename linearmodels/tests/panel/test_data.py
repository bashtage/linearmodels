from datetime import datetime
from itertools import product

import numpy as np
from numpy.linalg import lstsq, pinv
from numpy.testing import assert_allclose, assert_equal
from pandas import Categorical, DataFrame, MultiIndex, Series, date_range, get_dummies
from pandas.api.types import is_string_dtype
from pandas.testing import assert_frame_equal, assert_index_equal
import pytest

from linearmodels.panel.data import PanelData, _Panel
from linearmodels.panel.model import PanelOLS, PooledOLS, panel_structure_stats
from linearmodels.shared.exceptions import MissingValueWarning, UnknownOptionError
from linearmodels.shared.utility import panel_to_frame
from linearmodels.tests._utility import warns_if_missing
from linearmodels.tests.panel._utility import MISSING_XARRAY, datatypes, generate_data

try:
    import xarray as xr
except ImportError:
    pass


PERC_MISSING = [0, 0.02, 0.10, 0.33]
TYPES = datatypes


@pytest.fixture(
    params=list(product(PERC_MISSING, TYPES)),
    ids=[str(int(100 * x[0])) + "-" + str(x[1]) for x in product(PERC_MISSING, TYPES)],
)
def data(request):
    missing, datatype = request.param
    return generate_data(missing, datatype, ntk=(231, 7, 5))


@pytest.fixture
def mi_df():
    np.random.seed(12345)
    n, t, k = 11, 7, 3
    x = np.random.standard_normal((k, t, n))
    major = date_range("12-31-1999", periods=7)
    items = [f"var.{i}" for i in range(1, k + 1)]
    minor = [f"entities.{i}" for i in range(1, n + 1)]
    return panel_to_frame(x, items, major, minor, swap=True)


def test_numpy_3d():
    n, t, k = 11, 7, 3
    x = np.random.random((k, t, n))
    dh = PanelData(x)
    assert_equal(x, dh.values3d)
    assert dh.nentity == n
    assert dh.nobs == t
    assert dh.nvar == k
    assert_equal(np.reshape(x.T, (n * t, k)), dh.values2d)
    items = [f"entity.{i}" for i in range(n)]
    obs = list(range(t))
    var_names = [f"x.{i}" for i in range(k)]
    expected_frame = panel_to_frame(
        np.reshape(x, (k, t, n)),
        items=var_names,
        major_axis=obs,
        minor_axis=items,
        swap=True,
    )
    expected_frame.index = expected_frame.index.set_names(["entity", "time"])
    assert_frame_equal(dh.dataframe, expected_frame)


def test_numpy_1d():
    n = 11
    x = np.random.random(n)
    with pytest.raises(ValueError, match=r"2 or 3-d array required"):
        PanelData(x)


def test_numpy_2d():
    n, t, k = 11, 7, 1
    x = np.random.random((t, n))
    dh = PanelData(x)
    assert dh.nentity == n
    assert dh.nobs == t
    assert dh.nvar == k
    assert_equal(np.reshape(x.T, (n * t, k)), dh.values2d)
    assert_equal(np.reshape(x, (k, t, n)), dh.values3d)


def test_pandas_multiindex_dataframe():
    n, t, k = 11, 7, 3
    x = np.random.random((n, t, k))
    major = date_range("12-31-1999", periods=7)
    minor = [f"var.{i}" for i in range(1, k + 1)]
    items = [f"item.{i}" for i in range(1, n + 1)]
    x = panel_to_frame(x, items=items, major_axis=major, minor_axis=minor, swap=True)
    PanelData(x)


def test_pandas_dataframe():
    t, n = 11, 7
    x = np.random.random((t, n))
    index = date_range("12-31-1999", periods=t)
    cols = [f"entity.{i}" for i in range(1, n + 1)]
    x = DataFrame(x, columns=cols, index=index)
    PanelData(x)


def test_existing_panel_data():
    n, t, k = 11, 7, 3
    x = np.random.random((k, t, n))
    major = date_range("12-31-1999", periods=7)
    items = [f"var.{i}" for i in range(1, k + 1)]
    minor = [f"entities.{i}" for i in range(1, n + 1)]
    x = panel_to_frame(x, items=items, major_axis=major, minor_axis=minor, swap=True)
    dh = PanelData(x)
    dh2 = PanelData(dh)
    assert_frame_equal(dh.dataframe, dh2.dataframe)


@pytest.mark.skipif(MISSING_XARRAY, reason="xarray is not installed")
def test_xarray_2d():
    n, t = 11, 7
    x = np.random.random((t, n))
    x = xr.DataArray(
        x,
        dims=("time", "entity"),
        coords={"entity": ["firm." + str(i) for i in range(n)]},
    )
    dh = PanelData(x)
    assert_equal(dh.values2d, np.reshape(x.values.T, (n * t, 1)))


@pytest.mark.skipif(MISSING_XARRAY, reason="xarray is not installed")
def test_xarray_3d():
    n, t, k = 11, 7, 13
    x = np.random.random((k, t, n))
    x = xr.DataArray(
        x,
        dims=("var", "time", "entity"),
        coords={
            "entity": ["firm." + str(i) for i in range(n)],
            "var": ["x." + str(i) for i in range(k)],
        },
    )
    dh = PanelData(x)
    assert_equal(np.reshape(x.values.T, (n * t, k)), dh.values2d)


@pytest.mark.skipif(MISSING_XARRAY, reason="xarray is not installed")
def test_xarray_3d_datetime_labels():
    # The time labels of a DataArray with datetime64[ns] coordinates were the
    # integer nanoseconds, so the DataArray did not match a pandas input with the
    # same dates
    nperiod, nentity = 6, 8
    rg = np.random.default_rng(0)
    months = np.arange("2000-01", "2000-07", dtype="datetime64[M]")
    time = months.astype("datetime64[ns]")
    entities = [f"firm{i}" for i in range(nentity)]
    x = xr.DataArray(
        rg.standard_normal((2, nperiod, nentity)),
        coords={"vars": ["x0", "x1"], "time": time, "entities": entities},
        dims=["vars", "time", "entities"],
    )
    x_frame = DataFrame(
        x.values.transpose(2, 1, 0).reshape(nentity * nperiod, 2),
        index=MultiIndex.from_product([entities, time]),
        columns=["x0", "x1"],
    )
    times = PanelData(x).index.get_level_values(1)
    assert times.dtype == np.dtype("datetime64[ns]")
    assert_frame_equal(PanelData(x).dataframe, PanelData(x_frame).dataframe)

    y = DataFrame(rg.standard_normal((nperiod, nentity)), index=time, columns=entities)
    res = PanelOLS(y, x, entity_effects=True).fit()
    expected = PanelOLS(y, x_frame, entity_effects=True).fit()
    assert_allclose(res.params, expected.params)


def test_dimensions(mi_df):
    dh = PanelData(mi_df)
    assert dh.nentity == len(mi_df.index.levels[0])
    assert dh.nvar == mi_df.shape[1]
    assert dh.nobs == len(mi_df.index.levels[1])


def test_drop(mi_df):
    dh = PanelData(mi_df)
    orig = dh.dataframe.copy()
    sel = np.zeros(orig.shape[0], dtype=bool)
    sel[::3] = True
    dh.drop(sel)
    assert dh.dataframe.shape[0] == len(sel) - sel.sum()


@pytest.mark.parametrize(
    ("names", "col"),
    [
        (["id", "id"], "y"),
        (["id", "id"], "id"),
        (["id", "_id_"], "id"),
    ],
)
def test_drop_duplicate_or_colliding_index_names(names, col):
    index = MultiIndex.from_product([["a", "b", "c"], [1, 2, 3]], names=names)
    frame = DataFrame({col: np.arange(9.0)}, index=index)
    dh = PanelData(frame)
    drop_mask = (index.get_level_values(0) == "b") | (index.get_level_values(1) == 2)
    dh.drop(drop_mask)

    assert dh.dataframe.index.names == names
    assert list(dh.dataframe.index.levels[0]) == ["a", "c"]
    assert list(dh.dataframe.index.levels[1]) == [1, 3]
    assert dh.nentity == 2
    assert dh.nobs == 2
    assert dh.dataframe.shape == (4, 1)
    assert_equal(dh.entity_ids.ravel(), [0, 0, 1, 1])
    assert_equal(dh.time_ids.ravel(), [0, 1, 0, 1])
    assert_equal(dh.dataframe[col].to_numpy(), [0.0, 2.0, 6.0, 8.0])


@pytest.mark.parametrize(
    "names",
    [
        ["entity", "time"],
        ["id", "id"],
        [None, None],
        [None, "time"],
        ["id", "_id_"],
    ],
)
def test_minimize_multiindex_preserves_names(names):
    index = MultiIndex.from_product([["a", "b", "c"], [1, 2, 3]], names=names)
    frame = DataFrame({"id": np.arange(9.0)}, index=index)
    sliced = frame.loc[(index.get_level_values(0) != "b")]

    minimized = PanelData._minimize_multiindex(sliced)
    assert minimized.index.names == names
    assert list(minimized.index.levels[0]) == ["a", "c"]
    assert list(minimized.index.levels[1]) == [1, 2, 3]
    assert_equal(minimized.index.codes[0], [0, 0, 0, 1, 1, 1])
    assert_frame_equal(minimized, sliced, check_exact=True)


def test_panel_ols_missing_with_duplicate_index_names():
    rng = np.random.default_rng(12345)
    entities = ["a", "b", "c", "d", "e"]
    times = [1, 2, 3, 4]
    nobs = len(entities) * len(times)
    y = rng.standard_normal(nobs)
    x = rng.standard_normal(nobs)
    y[:4] = np.nan  # Drop an entire entity to exercise MultiIndex minimization

    dup_idx = MultiIndex.from_product([entities, times], names=["id", "id"])
    dup_df = DataFrame({"y": y, "x": x}, index=dup_idx)
    std_idx = MultiIndex.from_product([entities, times], names=["entity", "time"])
    std_df = DataFrame({"y": y, "x": x}, index=std_idx)

    with pytest.warns(MissingValueWarning, match="missing values"):
        dup_res = PanelOLS(dup_df["y"], dup_df[["x"]], entity_effects=True).fit()
    with pytest.warns(MissingValueWarning, match="missing values"):
        std_res = PanelOLS(std_df["y"], std_df[["x"]], entity_effects=True).fit()

    assert dup_res.nobs == std_res.nobs == 16
    assert_allclose(dup_res.params, std_res.params, rtol=1e-12)
    assert dup_res.resids.index.names == ["id", "id"]


def test_labels(mi_df):
    dh = PanelData(mi_df)
    assert dh.vars == list(mi_df.columns)
    assert dh.time == list(mi_df.index.levels[1])
    assert dh.entities == list(mi_df.index.get_level_values(0).unique())


def test_missing(mi_df):
    mi_df = mi_df.copy()
    entities = mi_df.index.levels[0]
    for entity in entities[::3]:
        mi_df.loc[entity] = np.nan
    dh = PanelData(mi_df)
    assert_equal(dh.isnull, np.any(np.isnan(dh.values2d), 1))


def test_incorrect_dataframe():
    grouped = np.array([[i] * 10 for i in range(10)]).ravel()
    df = DataFrame(
        {
            "a": np.arange(100),
            "b": grouped,
            "c": np.random.permutation(grouped),
            "data": np.random.randn(100),
        }
    )
    df = df.set_index(["a", "b", "c"])
    with pytest.raises(ValueError, match=r"DataFrame input must have"):
        PanelData(df)


def test_incorrect_types():
    with pytest.raises(TypeError, match=r"Only ndarrays, DataFrames"):
        PanelData(list(np.random.randn(10)))


@pytest.mark.skipif(MISSING_XARRAY, reason="xarray is not installed")
def test_incorrect_types_xarray():
    with pytest.raises(ValueError, match=r"Only 2-d or 3-d DataArrays"):
        PanelData(xr.DataArray(np.random.randn(10)))


def test_ids(mi_df):
    data = PanelData(mi_df)
    eids = data.entity_ids
    assert eids.shape == (77, 1)
    assert len(np.unique(eids)) == 11
    for i in range(0, len(eids), 7):
        assert np.ptp(eids[i : i + 7]) == 0
        assert np.all((eids[i + 8 :] - eids[i]) != 0)

    tids = data.time_ids
    assert tids.shape == (77, 1)
    assert len(np.unique(tids)) == 7
    for i in range(11):
        assert np.ptp(tids[i::7]) == 0


def test_entity_ids_with_missing_index():
    n, t = 4, 3
    index = MultiIndex.from_tuples(
        [(np.nan if i == 0 else f"e{i}", j) for i in range(n) for j in range(1, t + 1)],
        names=["entity", "time"],
    )
    data = PanelData(DataFrame(np.random.standard_normal((n * t, 2)), index=index))
    with pytest.raises(ValueError, match="entity index contains missing"):
        _ = data.entity_ids


def test_time_ids_with_missing_index():
    n, t = 4, 3
    index = MultiIndex.from_tuples(
        [(f"e{i}", np.nan if j == 1 else j) for i in range(n) for j in range(1, t + 1)],
        names=["entity", "time"],
    )
    data = PanelData(DataFrame(np.random.standard_normal((n * t, 2)), index=index))
    with pytest.raises(ValueError, match="time index contains missing"):
        _ = data.time_ids


def test_panel_structure_stats_negative_ids():
    with pytest.raises(ValueError, match="non-negative"):
        panel_structure_stats(np.array([0, 1, -1]), "test")


def test_str_repr(mi_df):
    data = PanelData(mi_df)
    assert "PanelData" in str(data)
    assert str(hex(id(data))) in data.__repr__()


def test_demean(mi_df):
    data = PanelData(mi_df)
    fe = data.demean("entity")
    expected = data.values3d.copy()
    for i in range(3):
        expected[i] -= expected[i].mean(0)
    assert_allclose(fe.values3d, expected)

    te = data.demean("time")
    expected = data.values3d.copy()
    for i in range(3):
        expected[i] -= expected[i].mean(1)[:, None]
    assert_allclose(te.values3d, expected)


def test_demean_against_groupby(data):
    dh = PanelData(data.x)
    df = dh.dataframe

    def demean(x):
        return x - x.mean()

    entity_demean = df.groupby(level=0).transform(demean)
    res = dh.demean("entity")
    assert_allclose(entity_demean.values, res.values2d)

    time_demean = df.groupby(level=1).transform(demean)
    res = dh.demean("time")
    assert_allclose(time_demean.values, res.values2d)


def test_demean_against_dummy_regression(data):
    dh = PanelData(data.x)
    dh.drop(dh.isnull)

    df = dh.dataframe
    no_index = df.reset_index()

    cat = Categorical(no_index[df.index.levels[0].name])
    d = get_dummies(cat, drop_first=False).astype(np.float64)
    dummy_demeaned = df.values - d @ lstsq(d, df.values, rcond=None)[0]
    entity_demean = dh.demean("entity")
    assert_allclose(1 + np.abs(entity_demean.values2d), 1 + np.abs(dummy_demeaned))

    cat = Categorical(no_index[df.index.levels[1].name])
    d = get_dummies(cat, drop_first=False).astype(np.float64)
    dummy_demeaned = df.values - d @ lstsq(d, df.values, rcond=None)[0]
    time_demean = dh.demean("time")
    assert_allclose(1 + np.abs(time_demean.values2d), 1 + np.abs(dummy_demeaned))

    cat = Categorical(no_index[df.index.levels[0].name])
    d1 = get_dummies(cat, drop_first=False).astype(np.float64)
    cat = Categorical(no_index[df.index.levels[1].name])
    d2 = get_dummies(cat, drop_first=True).astype(np.float64)
    d = np.c_[d1.values, d2.values]
    dummy_demeaned = df.values - d @ lstsq(d, df.values, rcond=None)[0]
    both_demean = dh.demean("both")
    assert_allclose(1 + np.abs(both_demean.values2d), 1 + np.abs(dummy_demeaned))


def test_demean_missing(mi_df):
    values = np.require(mi_df, requirements="W")
    values.flat[::13] = np.nan
    mi_df.loc[:, :] = values
    data = PanelData(mi_df)
    fe = data.demean("entity")
    expected = data.values3d.copy()
    for i in range(3):
        expected[i] -= np.nanmean(expected[i], 0)
    assert_allclose(fe.values3d, expected)

    te = data.demean("time")
    expected = data.values3d.copy()
    for i in range(3):
        expected[i] -= np.nanmean(expected[i], 1)[:, None]
    assert_allclose(te.values3d, expected)


def test_demean_many_missing(mi_df):
    entities = mi_df.index.levels[0]
    times = mi_df.index.levels[1]
    skips = (3, 5, 2)
    for column, skip in zip(mi_df, skips, strict=False):
        for entity in entities[::skip]:
            mi_df.loc[entity, column] = np.nan
        mi_df.index = mi_df.index.swaplevel()
        for time in times[::skip]:
            mi_df.loc[time, column] = np.nan
        mi_df.index = mi_df.index.swaplevel()
    data = PanelData(mi_df)
    fe = data.demean("entity")
    orig_nan = np.isnan(data.values3d.ravel())
    fe_nan = np.isnan(fe.values3d.ravel())
    assert np.all(fe_nan[orig_nan])
    expected = data.values3d.copy()
    for i in range(3):
        mu = np.ones(expected[i].shape[1]) * np.nan
        for j in range(expected[i].shape[1]):
            if np.any(np.isfinite(expected[i][:, j])):
                mu[j] = np.nanmean(expected[i][:, j])
        expected[i] -= mu
    assert_allclose(fe.values3d, expected)

    te = data.demean("time")
    expected = data.values3d.copy()
    for i in range(3):
        mu = np.ones((expected[i].shape[0], 1)) * np.nan
        for j in range(expected[i].shape[0]):
            if np.any(np.isfinite(expected[i][j])):
                mu[j, 0] = np.nanmean(expected[i][j])
        expected[i] -= mu
    assert_allclose(te.values3d, expected)


def test_demean_many_missing_dropped(mi_df):
    entities = mi_df.index.levels[0]
    times = mi_df.index.levels[1]
    column = mi_df.columns[0]
    for entity in entities[::3]:
        mi_df.loc[entity, column] = np.nan
    mi_df.index = mi_df.index.swaplevel()
    for time in times[::3]:
        mi_df.loc[time, column] = np.nan
    mi_df.index = mi_df.index.swaplevel()

    data = PanelData(mi_df)
    data.drop(data.isnull)
    fe = data.demean("entity")

    expected = data.values2d.copy()
    eid = data.entity_ids.ravel()
    for i in np.unique(eid):
        expected[eid == i] -= np.nanmean(expected[eid == i], 0)

    assert_allclose(fe.values2d, expected)


def test_demean_both_large_t():
    x = np.random.standard_normal((1, 100, 10))
    time = date_range("1-1-2000", periods=100)
    entities = [f"entity.{i}" for i in range(10)]
    data = panel_to_frame(x, ["x"], time, entities, swap=True)
    data = PanelData(data)
    demeaned = data.demean("both")

    df = data.dataframe
    no_index = df.reset_index()
    cat = Categorical(no_index[df.index.levels[0].name])
    d1 = get_dummies(cat, drop_first=False).astype(np.float64)
    cat = Categorical(no_index[df.index.levels[1].name])
    d2 = get_dummies(cat, drop_first=True).astype(np.float64)
    d = np.c_[d1.values, d2.values]
    dummy_demeaned = df.values - d @ pinv(d) @ df.values
    assert_allclose(1 + np.abs(demeaned.values2d), 1 + np.abs(dummy_demeaned))


def test_demean_invalid(mi_df):
    data = PanelData(mi_df)
    with pytest.raises(ValueError, match=r"Unknown group"):
        data.demean("unknown")


@pytest.mark.parametrize("low_memory", [False, True], ids=["default", "low_memory"])
@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "weighted"])
def test_demean_both_return_panel_false(mi_df, low_memory, weighted):
    data = PanelData(mi_df)
    weights = None
    if weighted:
        rng = np.random.default_rng(12345)
        weights = PanelData(
            DataFrame(
                rng.uniform(0.5, 2.0, (mi_df.shape[0], 1)),
                index=mi_df.index,
                columns=["w"],
            )
        )

    expected_panel = data.demean(
        "both", weights=weights, return_panel=True, low_memory=low_memory
    )
    arr = data.demean(
        "both", weights=weights, return_panel=False, low_memory=low_memory
    )
    ent_arr = data.demean("entity", weights=weights, return_panel=False)
    time_arr = data.demean("time", weights=weights, return_panel=False)

    assert isinstance(arr, np.ndarray)
    assert arr.shape == ent_arr.shape == time_arr.shape == expected_panel.values2d.shape
    assert arr.dtype == ent_arr.dtype == time_arr.dtype == np.float64
    assert_allclose(arr, expected_panel.values2d)


@pytest.mark.parametrize("low_memory", [False, True], ids=["default", "low_memory"])
def test_demean_both_return_panel_false_unbalanced_and_single_group(mi_df, low_memory):
    # Unbalanced panel: return_panel=False returns 2-D observed rows matching entity/time
    unbalanced = PanelData(mi_df.iloc[::2])
    expected_panel = unbalanced.demean("both", return_panel=True, low_memory=low_memory)
    arr = unbalanced.demean("both", return_panel=False, low_memory=low_memory)
    ent_arr = unbalanced.demean("entity", return_panel=False)
    assert isinstance(arr, np.ndarray)
    assert arr.shape == ent_arr.shape == expected_panel.values2d.shape
    assert arr.dtype == ent_arr.dtype == np.float64
    assert_allclose(arr, expected_panel.values2d)

    # Single entity (no entity dummy columns to project out in _demean_both)
    single_entity = PanelData(mi_df.loc[[mi_df.index.levels[0][0]]])
    expected_single = single_entity.demean(
        "both", return_panel=True, low_memory=low_memory
    )
    arr_single = single_entity.demean("both", return_panel=False, low_memory=low_memory)
    assert isinstance(arr_single, np.ndarray)
    assert arr_single.shape == expected_single.values2d.shape
    assert arr_single.dtype == np.float64
    assert_allclose(arr_single, expected_single.values2d)


@pytest.mark.parametrize("method", ["count", "mean", "demean", "dummies"])
def test_unknown_group(mi_df, method):
    data = PanelData(mi_df)
    with pytest.raises(UnknownOptionError, match=r"Unknown group: 'times'"):
        getattr(data, method)("times")


def test_dummies(mi_df):
    data = PanelData(mi_df)
    edummy = data.dummies()
    assert edummy.shape == (77, 11)
    assert np.all(edummy.sum(axis=0) == 7)
    tdummy = data.dummies(group="time")
    assert tdummy.shape == (77, 7)
    assert np.all(tdummy.sum(axis=0) == 11)
    tdummy_drop = data.dummies(group="time", drop_first=True)
    assert tdummy_drop.shape == (77, 6)
    assert np.all(tdummy.sum(axis=0) == 11)
    with pytest.raises(ValueError, match=r"Unknown group"):
        data.dummies("unknown")


def test_roundtrip_3d(data):
    x = data.x
    xpd = PanelData(x)
    xv = x if isinstance(x, np.ndarray) else x.values
    if isinstance(x, DataFrame):
        assert_equal(xpd.values2d, xv)
    else:
        assert_equal(xpd.values3d, xv)


def test_series_multiindex(mi_df):
    from_df = PanelData(mi_df.iloc[:, [0]])
    from_series = PanelData(mi_df.iloc[:, 0])
    assert_frame_equal(from_df.dataframe, from_series.dataframe)


def test_invalid_seires(mi_df):
    si = mi_df.reset_index()
    with pytest.raises(ValueError, match=r"Series can only be used"):
        PanelData(si.iloc[:, 0])


def test_demean_missing_alt_types(data):
    check = isinstance(data.x, (DataFrame, np.ndarray))
    xpd = PanelData(data.x)
    xpd.drop(xpd.isnull)
    entity_demean = xpd.demean("entity")
    expected = xpd.dataframe.groupby(level=0).transform(lambda s: s - s.mean())
    assert_frame_equal(
        entity_demean.dataframe,
        expected,
        check_index_type=check,
        check_column_type=check,
    )

    time_demean = xpd.demean("time")
    expected = xpd.dataframe.groupby(level=1).transform(lambda s: s - s.mean())
    assert_frame_equal(
        time_demean.dataframe, expected, check_index_type=check, check_column_type=check
    )


def test_mean_missing(data):
    xpd = PanelData(data.x)
    xpd.drop(xpd.isnull)
    entity_mean = xpd.mean("entity")
    expected = xpd.dataframe.groupby(level=0).mean()
    expected = expected.loc[xpd.entities]
    expected.columns.name = None
    assert_frame_equal(entity_mean, expected)

    time_mean = xpd.mean("time")
    expected = xpd.dataframe.groupby(level=1).mean()
    expected = expected.loc[xpd.time]
    expected.columns.name = None
    assert_frame_equal(time_mean, expected)


def test_count(data):
    xpd = PanelData(data.x)
    xpd.drop(xpd.isnull)
    entity_mean = xpd.count("entity")
    expected = xpd.dataframe.groupby(level=0).count()
    expected = expected.loc[xpd.entities]
    expected.columns.name = None
    expected = expected.astype(np.int64)
    assert_frame_equal(entity_mean, expected)

    time_mean = xpd.count("time")
    expected = xpd.dataframe.groupby(level=1).count()
    expected = expected.loc[xpd.time]
    expected.columns.name = None
    expected = expected.astype(np.int64)
    assert_frame_equal(time_mean, expected)


def test_first_difference(data):
    x = PanelData(data.x)
    x.first_difference()


def test_first_difference_orders_time_when_first_entity_enters_late():
    idx = MultiIndex.from_tuples(
        [
            (0, 2002),
            (0, 2003),
            (1, 2000),
            (1, 2001),
            (1, 2002),
            (1, 2003),
        ],
        names=["firm", "year"],
    )
    toy = DataFrame({"y": [20.0, 30.0, 0.0, 1.0, 2.0, 3.0]}, index=idx)
    got = PanelData(toy).first_difference().dataframe
    expected = DataFrame(
        {"y": [10.0, 1.0, 1.0, 1.0]},
        index=MultiIndex.from_tuples(
            [(0, 2003), (1, 2001), (1, 2002), (1, 2003)],
            names=["firm", "year"],
        ),
    )
    assert_frame_equal(got, expected)


def test_demean_simple_weighted(data):
    x = PanelData(data.x)
    w = PanelData(data.w)
    missing = x.isnull | w.isnull
    x.drop(missing)
    w.drop(missing)
    w.dataframe.iloc[:, 0] = 1
    unweighted_entity_demean = x.demean("entity")
    weighted_entity_demean = x.demean("entity", weights=w)
    assert_allclose(
        unweighted_entity_demean.dataframe, weighted_entity_demean.dataframe
    )

    unweighted_entity_demean = x.demean("time")
    weighted_entity_demean = x.demean("time", weights=w)
    assert_allclose(
        unweighted_entity_demean.dataframe, weighted_entity_demean.dataframe
    )


def test_demean_weighted(data):
    x = PanelData(data.x)
    w = PanelData(data.w)
    missing = x.isnull | w.isnull
    x.drop(missing)
    w.drop(missing)

    entity_demean = x.demean("entity", weights=w)
    d = get_dummies(Categorical(x.index.codes[0]))
    d = d.values
    root_w = np.sqrt(w.values2d)
    wx = root_w * x.values2d
    wd = d * root_w
    mu = wd @ lstsq(wd, wx, rcond=None)[0]
    e = wx - mu
    assert_allclose(1 + np.abs(entity_demean.values2d), 1 + np.abs(e))

    time_demean = x.demean("time", weights=w)
    d = get_dummies(Categorical(x.index.codes[1]))
    d = d.values
    root_w = np.sqrt(w.values2d)
    wx = root_w * x.values2d
    wd = d * root_w
    mu = wd @ lstsq(wd, wx, rcond=None)[0]
    e = wx - mu
    assert_allclose(1 + np.abs(time_demean.values2d), 1 + np.abs(e))


def test_mean_weighted(data):
    x = PanelData(data.x)
    w = PanelData(data.w)
    missing = x.isnull | w.isnull
    x.drop(missing)
    w.drop(missing)
    entity_mean = x.mean("entity", weights=w)
    c = x.index.levels[0][x.index.codes[0]]
    d = get_dummies(Categorical(c, ordered=True))
    d = d[entity_mean.index]
    d = d.values
    root_w = np.sqrt(w.values2d)
    wx = root_w * x.values2d
    wd = d * root_w
    mu = lstsq(wd, wx, rcond=None)[0]
    assert_allclose(entity_mean, mu)

    time_mean = x.mean("time", weights=w)
    c = x.index.levels[1][x.index.codes[1]]
    d = get_dummies(Categorical(c, ordered=True))
    d = d[list(time_mean.index)]
    d = d.values
    root_w = np.sqrt(w.values2d)
    wx = root_w * x.values2d
    wd = d * root_w
    mu = pinv(wd) @ wx
    assert_allclose(time_mean, mu)


@pytest.mark.parametrize("unit_weights", [True, False])
def test_mean_weighted_missing(mi_df, unit_weights):
    # A missing value has no weight in the mean of its group
    values = np.require(mi_df, requirements="W")
    values.flat[::13] = np.nan
    mi_df.loc[:, :] = values
    data = PanelData(mi_df)
    rs = np.random.RandomState(0)
    nobs = values.shape[0]
    w = np.ones(nobs) if unit_weights else rs.uniform(0.5, 2.0, nobs)
    weights = PanelData(DataFrame(w, index=mi_df.index, columns=["w"]))
    for level, group in enumerate(("entity", "time")):
        mean = data.mean(group, weights=weights)
        codes = np.asarray(mi_df.index.codes[level])
        labels = mi_df.index.levels[level][np.unique(codes)]
        expected = np.empty((len(labels), values.shape[1]))
        for i, code in enumerate(np.unique(codes)):
            for j in range(values.shape[1]):
                col = values[codes == code, j]
                keep = np.isfinite(col)
                expected[i, j] = np.average(col[keep], weights=w[codes == code][keep])
        assert_allclose(mean.loc[labels], expected)
        if unit_weights:
            assert_allclose(mean, data.mean(group))


@pytest.mark.parametrize("unit_weights", [True, False])
def test_demean_weighted_missing(mi_df, unit_weights):
    # A missing value has no weight in the mean that is removed from its group
    values = np.require(mi_df, requirements="W")
    values.flat[::13] = np.nan
    mi_df.loc[:, :] = values
    data = PanelData(mi_df)
    rs = np.random.RandomState(0)
    nobs = values.shape[0]
    w = np.ones(nobs) if unit_weights else rs.uniform(0.5, 2.0, nobs)
    weights = PanelData(DataFrame(w, index=mi_df.index, columns=["w"]))
    for level, group in enumerate(("entity", "time")):
        demeaned = data.demean(group, weights=weights)
        codes = np.asarray(mi_df.index.codes[level])
        expected = values.copy()
        for code in np.unique(codes):
            for j in range(values.shape[1]):
                col = values[codes == code, j]
                keep = np.isfinite(col)
                mu = np.average(col[keep], weights=w[codes == code][keep])
                expected[codes == code, j] = np.sqrt(w[codes == code]) * (col - mu)
        assert_allclose(demeaned.values2d, expected)
        if unit_weights:
            assert_allclose(demeaned.values2d, data.demean(group).values2d)


def test_mean_weighted_all_missing_group():
    # The weighted mean of a group without observations of a variable is missing
    index = MultiIndex.from_product([["a", "b"], [0, 1, 2]])
    x = DataFrame({"x": [1.0, 2.0, 6.0, np.nan, np.nan, np.nan]}, index=index)
    w = DataFrame({"w": [1.0, 1.0, 2.0, 1.0, 1.0, 1.0]}, index=index)
    mean = PanelData(x).mean("entity", weights=PanelData(w))
    assert_allclose(mean.loc["a", "x"], 3.75)
    assert np.isnan(mean.loc["b", "x"])


def test_categorical_conversion():
    t, n = 3, 1000
    string = np.random.choice(["a", "b", "c"], (t, n))
    num = np.random.randn(t, n)
    time = date_range("1-1-2000", periods=t)
    entities = [f"entity.{i}" for i in range(n)]
    p = panel_to_frame(
        None, items=["a", "b"], major_axis=time, minor_axis=entities, swap=True
    )
    p["a"] = string.T.ravel()
    p["b"] = num.T.ravel()
    p = p[["a", "b"]]
    panel = PanelData(p, convert_dummies=False)
    df = panel.dataframe.copy()
    df["a"] = Categorical(df["a"])
    panel = PanelData(df, convert_dummies=True)

    df = panel.dataframe
    assert df.shape == (3000, 3)
    s = string.T.ravel()
    a_locs = np.where(s == "a")
    b_locs = np.where(s == "b")
    c_locs = np.where(s == "c")
    assert np.all(df.loc[:, "a.b"].values[a_locs] == 0.0)
    assert np.all(df.loc[:, "a.b"].values[b_locs] == 1.0)
    assert np.all(df.loc[:, "a.b"].values[c_locs] == 0.0)

    assert np.all(df.loc[:, "a.c"].values[a_locs] == 0.0)
    assert np.all(df.loc[:, "a.c"].values[b_locs] == 0.0)
    assert np.all(df.loc[:, "a.c"].values[c_locs] == 1.0)


def test_string_conversion():
    t, n = 3, 1000
    string = np.random.choice(["a", "b", "c"], (t, n))
    num = np.random.randn(t, n)
    time = date_range("1-1-2000", periods=t)
    entities = [f"entity.{i}" for i in range(n)]
    p = panel_to_frame(
        None, items=["a", "b"], major_axis=time, minor_axis=entities, swap=True
    )
    p["a"] = string.T.ravel()
    p["b"] = num.T.ravel()
    p = p[["a", "b"]]
    panel = PanelData(p, var_name="OtherEffect")
    df = panel.dataframe
    assert df.shape == (3000, 3)
    s = string.T.ravel()
    a_locs = np.where(s == "a")
    b_locs = np.where(s == "b")
    c_locs = np.where(s == "c")
    assert np.all(df.loc[:, "a.b"].values[a_locs] == 0.0)
    assert np.all(df.loc[:, "a.b"].values[b_locs] == 1.0)
    assert np.all(df.loc[:, "a.b"].values[c_locs] == 0.0)

    assert np.all(df.loc[:, "a.c"].values[a_locs] == 0.0)
    assert np.all(df.loc[:, "a.c"].values[b_locs] == 0.0)
    assert np.all(df.loc[:, "a.c"].values[c_locs] == 1.0)


def test_string_nonconversion():
    t, n = 3, 1000
    string = np.random.choice(["a", "b", "c"], (t, n))
    num = np.random.randn(t, n)
    time = date_range("1-1-2000", periods=t)
    entities = [f"entity.{i}" for i in range(n)]
    p = panel_to_frame(
        None, items=["a", "b"], major_axis=time, minor_axis=entities, swap=True
    )
    p["a"] = string.T.ravel()
    p["b"] = num.T.ravel()
    panel = PanelData(p, var_name="OtherEffect", convert_dummies=False)
    assert is_string_dtype(panel.dataframe["a"].dtype)
    assert np.all(panel.dataframe["a"] == string.T.ravel())


def test_repr_html(mi_df):
    data = PanelData(mi_df)
    html = data._repr_html_()
    assert "<br/>" in html


@pytest.mark.parametrize("weighting", ["none", "weighted", "missing-weight"])
@pytest.mark.parametrize("method", ["one-way", "two-way", "both", "low-memory"])
def test_demean_observed_values(method, weighting):
    # An unbalanced panel needs more than one pass to remove both effects.
    index = MultiIndex.from_tuples(
        [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (2, 1), (2, 2)]
    )
    frame = DataFrame(
        {
            "complete": [1, 2, 0, 1, -1, 2, 3],
            "partial": [1, np.nan, 3, 4, 2, 1, 0],
            "singleton": [np.nan] * 6 + [1],
            "empty": np.nan,
        },
        index=index,
    )
    frame["same_sample"] = 2 * frame["partial"] - 1
    data = PanelData(frame)
    weights = None
    w = np.ones(7)
    if weighting != "none":
        w = np.arange(1.0, 8.0)
        if weighting == "missing-weight":
            w[3] = np.nan
        weights = PanelData(DataFrame({"w": w}, index=index))
    groups = DataFrame({"entity": data.entity_ids.ravel()}, index=index)
    if method != "one-way":
        groups["time"] = data.time_ids.ravel()
    if method in ("both", "low-memory"):
        result = data.demean("both", weights, low_memory=method == "low-memory")
    else:
        result = data.general_demean(groups, weights)

    # Regress each column on the group dummies over its own observed rows.
    dummies = get_dummies(groups, columns=list(groups), dtype=float).to_numpy()
    expected = DataFrame(np.nan, index=data.index, columns=frame.columns)
    for col in frame:
        valid = frame[col].notna().to_numpy() & ~np.isnan(w)
        if not valid.any():
            continue
        root_w = np.sqrt(w[valid])
        x = root_w[:, None] * dummies[valid]
        y = root_w * frame.loc[valid, col].to_numpy()
        expected.loc[valid, col] = y - x @ lstsq(x, y, rcond=None)[0]
    # The iterative methods stop at a change of 1e-8 standard deviations.
    assert_frame_equal(result.dataframe, expected, rtol=0, atol=1e-7)


def test_demean_both_different_weights():
    # The same observed rows do not imply the same weighted dummy regression.
    rng = np.random.default_rng(220)
    index = MultiIndex.from_product([range(3), range(3)])
    frame = DataFrame(rng.standard_normal((9, 2)), index=index)
    frame.iloc[0] = np.nan
    weights = DataFrame(rng.uniform(0.5, 2, frame.shape), index=index)
    result = PanelData(frame).demean("both", PanelData(weights))
    for col in frame:
        expected = PanelData(frame[[col]]).demean("both", PanelData(weights[[col]]))
        assert_frame_equal(result.dataframe[[col]], expected.dataframe)

    with pytest.raises(ValueError, match="one column per variable"):
        PanelData(frame[[0]]).demean("both", PanelData(weights))


def test_general_demean_empty_groups(mi_df):
    with pytest.raises(ValueError, match="at least one variable"):
        PanelData(mi_df).general_demean(DataFrame(index=mi_df.index))


def test_general_demean_oneway(mi_df):
    y = PanelData(mi_df)
    dm1 = y.demean("entity")
    g = DataFrame(y.entity_ids, index=y.index)
    dm2 = y.general_demean(g)
    assert_allclose(dm1.values2d, dm2.values2d)

    dm1 = y.demean("time")
    g = DataFrame(y.time_ids, index=y.index)
    dm2 = y.general_demean(g)
    assert_allclose(dm1.values2d, dm2.values2d, atol=1e-10)

    g = DataFrame(np.random.randint(0, 10, g.shape), index=y.index)
    dm2 = y.general_demean(g)
    g = Categorical(g.iloc[:, 0])
    d = get_dummies(g)
    dm1 = y.values2d - d @ lstsq(d, y.values2d, rcond=None)[0]
    assert_allclose(dm1, dm2.values2d, atol=1e-10)


def test_general_demean_fractional_groups():
    index = MultiIndex.from_product(
        [["entity.0", "entity.1"], [0, 1]], names=["entity", "time"]
    )
    frame = DataFrame({"value": [1.0, 3.0, 10.0, 14.0]}, index=index)
    groups = DataFrame({"group": [1.2, 1.2, 1.7, 1.7]}, index=index)
    expected = np.array([[-1.0], [1.0], [-2.0], [2.0]])

    actual = PanelData(frame).general_demean(groups)

    assert_allclose(actual.values2d, expected)


def test_general_demean_fractional_groups_twoway():
    index = MultiIndex.from_product(
        [[f"entity.{i}" for i in range(4)], range(4)], names=["entity", "time"]
    )
    values = np.arange(16, dtype=np.float64) ** 2 + np.arange(16) % 3
    frame = DataFrame({"value": values}, index=index)
    groups = DataFrame(
        {
            "group.0": np.repeat([1.2, 1.2, 1.7, 1.7], 4),
            "group.1": np.tile([-0.2, -0.2, 0.2, 0.2], 4),
        },
        index=index,
    )
    d1 = get_dummies(Categorical(groups.iloc[:, 0])).astype(np.float64)
    d2 = get_dummies(Categorical(groups.iloc[:, 1]), drop_first=True).astype(np.float64)
    dummies = np.c_[d1, d2]
    expected = frame.values - dummies @ lstsq(dummies, frame.values, rcond=None)[0]

    actual = PanelData(frame).general_demean(groups)

    assert_allclose(actual.values2d, expected, rtol=1e-10)


def test_general_demean_missing_groups():
    index = MultiIndex.from_product(
        [["entity.0", "entity.1"], [0, 1]], names=["entity", "time"]
    )
    frame = DataFrame({"value": [1.0, 3.0, 10.0, 14.0]}, index=index)
    groups = DataFrame({"group": [1.2, np.nan, 1.7, 1.7]}, index=index)

    with pytest.raises(ValueError, match="groups must not contain missing values"):
        PanelData(frame).general_demean(groups)


def test_general_demean_twoway(mi_df):
    y = PanelData(mi_df)
    dm1 = y.demean("both")
    g = DataFrame(y.entity_ids, index=y.index)
    g["column2"] = Series(y.time_ids.squeeze(), index=y.index)
    dm2 = y.general_demean(g)
    assert_allclose(dm1.values2d, dm2.values2d, atol=1e-10)

    g = DataFrame(np.random.randint(0, 10, g.shape), index=y.index)
    dm2 = y.general_demean(g)
    g1 = Categorical(g.iloc[:, 0])
    d1 = get_dummies(g1)
    g2 = Categorical(g.iloc[:, 1])
    d2 = get_dummies(g2, drop_first=True)
    d = np.c_[d1, d2]
    dm1 = y.values2d - d @ lstsq(d, y.values2d, rcond=None)[0]
    assert_allclose(dm1 - dm2.values2d, np.zeros_like(dm2.values2d), atol=1e-7)


def test_general_unit_weighted_demean_oneway(mi_df):
    y = PanelData(mi_df)
    dm1 = y.demean("entity")
    g = PanelData(DataFrame(y.entity_ids, index=y.index))
    weights = PanelData(g).copy()
    weights.dataframe.iloc[:, :] = 1
    dm2 = y.general_demean(g, weights)
    assert_allclose(dm1.values2d, dm2.values2d, atol=1e-10)
    dm3 = y.general_demean(g)
    assert_allclose(dm3.values2d, dm2.values2d, atol=1e-10)

    dm1 = y.demean("time")
    g = PanelData(DataFrame(y.time_ids, index=y.index))
    dm2 = y.general_demean(g, weights)
    assert_allclose(dm1.values2d, dm2.values2d, atol=1e-10)
    dm3 = y.general_demean(g)
    assert_allclose(dm3.values2d, dm2.values2d, atol=1e-10)

    g = PanelData(DataFrame(np.random.randint(0, 10, g.dataframe.shape), index=y.index))
    dm2 = y.general_demean(g, weights)
    dm3 = y.general_demean(g)
    g = Categorical(g.dataframe.iloc[:, 0])
    d = get_dummies(g)
    dm1 = y.values2d - d @ lstsq(d, y.values2d, rcond=None)[0]
    assert_allclose(dm1, dm2.values2d, atol=1e-10)
    assert_allclose(dm3.values2d, dm2.values2d, atol=1e-10)


def test_general_weighted_demean_oneway(mi_df):
    y = PanelData(mi_df)
    weights = DataFrame(
        np.random.chisquare(10, (y.dataframe.shape[0], 1)) / 10, index=y.index
    )
    w = PanelData(weights)

    dm1 = y.demean("entity", weights=w)
    g = PanelData(DataFrame(y.entity_ids, index=y.index))
    dm2 = y.general_demean(g, w)
    assert_allclose(dm1.values2d, dm2.values2d, atol=1e-10)

    dm1 = y.demean("time", weights=w)
    g = PanelData(DataFrame(y.time_ids, index=y.index))
    dm2 = y.general_demean(g, w)
    assert_allclose(dm1.values2d, dm2.values2d, atol=1e-10)

    g = PanelData(DataFrame(np.random.randint(0, 10, g.dataframe.shape), index=y.index))
    dm2 = y.general_demean(g, w)
    g = Categorical(g.dataframe.iloc[:, 0])
    d = get_dummies(g)
    wd = np.sqrt(w.values2d) * d
    wy = np.sqrt(w.values2d) * y.values2d
    dm1 = wy - wd @ lstsq(wd, wy, rcond=None)[0]
    assert_allclose(dm1, dm2.values2d, atol=1e-14)


def test_general_unit_weighted_demean_twoway(mi_df):
    np.random.seed(12345)
    y = PanelData(mi_df)
    weights = DataFrame(
        np.random.chisquare(10, (y.dataframe.shape[0], 1)) / 10, index=y.index
    )
    w = PanelData(weights)

    dm1 = y.demean("both", weights=w)
    g = DataFrame(y.entity_ids, index=y.index)
    g["column2"] = Series(y.time_ids.squeeze(), index=y.index)
    dm2 = y.general_demean(g, weights=w)
    assert_allclose(dm1.values2d - dm2.values2d, np.zeros_like(dm2.values2d), atol=1e-7)

    g = DataFrame(np.random.randint(0, 10, g.shape), index=y.index)
    dm2 = y.general_demean(g, weights=w)
    g1 = Categorical(g.iloc[:, 0])
    d1 = get_dummies(g1)
    g2 = Categorical(g.iloc[:, 1])
    d2 = get_dummies(g2, drop_first=True)
    d = np.c_[d1, d2]
    wd = np.sqrt(w.values2d) * d
    wy = np.sqrt(w.values2d) * y.values2d
    dm1 = wy - wd @ lstsq(wd, wy, rcond=None)[0]
    assert_allclose(dm1 - dm2.values2d, np.zeros_like(dm2.values2d), atol=1e-7)


def test_original_unmodified(data):
    pre_y = data.y.copy()
    pre_x = data.x.copy()
    pre_w = data.w.copy()
    with warns_if_missing(data.y, data.x):
        mod = PanelOLS(data.y, data.x, weights=data.w)
    mod.fit(debiased=True)
    if isinstance(data.y, DataFrame):
        for after, before in ((data.y, pre_y), (data.x, pre_x), (data.w, pre_w)):
            assert_frame_equal(before, after)

        mi_df_y = PanelData(data.y).dataframe
        mi_df_x = PanelData(data.x).dataframe
        mi_df_y.index.names = ["firm", "period"]
        mi_df_x.index.names = ["firm", "period"]
        mi_df_w = PanelData(data.w).dataframe
        pre_y = mi_df_y.copy()
        pre_x = mi_df_x.copy()
        pre_w = mi_df_w.copy()
        with warns_if_missing(mi_df_y, mi_df_x):
            mod = PanelOLS(mi_df_y, mi_df_x, weights=mi_df_w)
        mod.fit(debiased=True)
        assert_frame_equal(mi_df_w, pre_w)
        assert_frame_equal(mi_df_y, pre_y)
        assert_frame_equal(mi_df_x, pre_x)
    elif isinstance(data.y, np.ndarray):
        assert_allclose(data.y, pre_y)
        assert_allclose(data.x, pre_x)
        assert_allclose(data.w, pre_w)
    else:
        xr.testing.assert_identical(data.y, pre_y)
        xr.testing.assert_identical(data.w, pre_w)
        xr.testing.assert_identical(data.x, pre_x)


def test_incorrect_time_axis():
    x = np.random.randn(3, 3, 1000)
    entities = [f"entity.{i}" for i in range(1000)]
    time = [f"time.{i}" for i in range(3)]
    var_names = [f"var.{i}" for i in range(3)]
    p = panel_to_frame(
        x, items=var_names, major_axis=time, minor_axis=entities, swap=True
    )
    with pytest.raises(ValueError, match=r"The index on the time"):
        PanelData(p)

    time = [1, 2, 3]
    var_names = [f"var.{i}" for i in range(3)]
    p = panel_to_frame(
        x, items=var_names, major_axis=time, minor_axis=entities, swap=True
    )
    p.index = p.index.set_levels(levels=[1, datetime(1960, 1, 1), "a"], level=1)
    with pytest.raises(ValueError, match=r"The index on the time dimension"):
        PanelData(p)


@pytest.mark.skipif(MISSING_XARRAY, reason="xarray is not installed")
def test_incorrect_time_axis_xarray():
    x = np.random.randn(3, 3, 1000)
    entities = [f"entity.{i}" for i in range(1000)]
    time = [f"time.{i}" for i in range(3)]
    variables = [f"x.{i}" for i in range(3)]
    da = xr.DataArray(
        x,
        coords={"entities": entities, "time": time, "vars": variables},
        dims=["vars", "time", "entities"],
    )
    with pytest.raises(ValueError, match=r"The index on the time dimension"):
        PanelData(da)

    da = xr.DataArray(
        x,
        coords={"entities": entities, "time": time, "vars": variables},
        dims=["vars", "time", "entities"],
    )
    with pytest.raises(ValueError, match=r"The index on the time dimension"):
        PanelData(da)


def test_named_index(data):
    pdata = PanelData(data.x)
    if isinstance(data.x, DataFrame):
        assert pdata.dataframe.index.levels[0].name == data.x.index.levels[0].name
        assert pdata.dataframe.index.levels[1].name == data.x.index.levels[1].name

        data.x.index = data.x.index.set_names([None, None])
        pdata = PanelData(data.x)

    assert pdata.dataframe.index.levels[0].name == "entity"
    assert pdata.dataframe.index.levels[1].name == "time"


def test_fake_panel_properties(mi_df):
    panel = _Panel(mi_df)
    nentity, ntime = (len(lvl) for lvl in mi_df.index.levels)
    nvar = mi_df.shape[1]
    assert panel.shape == (nvar, ntime, nentity)
    assert_index_equal(panel.items, mi_df.columns)
    try:
        assert_index_equal(panel.major_axis, mi_df.index.levels[1], check_freq=False)
    except TypeError:
        assert_index_equal(panel.major_axis, mi_df.index.levels[1])
    assert_index_equal(panel.minor_axis, mi_df.index.levels[0])
    df = panel.to_frame()
    assert_frame_equal(df, mi_df)


@pytest.mark.parametrize("drop_first", [True, False])
def test_categorical_missing_values(drop_first):
    index = MultiIndex.from_product([["a", "b"], [0, 1]])
    values = DataFrame(
        {"group": Categorical(["first", None, "second", "first"])}, index=index
    )
    data = PanelData(values, drop_first=drop_first)
    assert_equal(data.isnull.to_numpy(), [False, True, False, False])
    assert np.isnan(data.values2d[1]).all()
    assert_equal(data.dataframe["group.second"].iloc[[0, 2, 3]].to_numpy(), [0, 1, 0])
    data.drop(data.isnull)
    assert data.dataframe.index.tolist() == [("a", 0), ("b", 0), ("b", 1)]
    assert not data.isnull.any()


@pytest.mark.parametrize("drop_first", [True, False])
def test_categorical_missing_values_with_unused_category(drop_first):
    index = MultiIndex.from_product([["a", "b"], [0, 1]])
    values = DataFrame(
        {
            "group": Categorical(
                ["first", None, "second", "first"],
                categories=["first", "second", "unused"],
            )
        },
        index=index,
    )
    data = PanelData(values, drop_first=drop_first)
    assert "group.unused" not in data.dataframe
    assert_equal(data.isnull.to_numpy(), [False, True, False, False])


def test_categorical_all_missing_values():
    # No dummy column is used, so the columns are kept and every observation is
    # missing
    index = MultiIndex.from_product([["a", "b"], [0, 1]])
    values = DataFrame(
        {"group": Categorical([None] * 4, categories=["first", "second"])},
        index=index,
    )
    data = PanelData(values, drop_first=False)
    assert list(data.dataframe.columns) == ["group.first", "group.second"]
    assert data.isnull.all()


def test_categorical_missing_values_in_a_model():
    # The observations with a missing category are dropped with a warning, and the
    # estimates are those of the model without them
    rng = np.random.default_rng(858)
    index = MultiIndex.from_product([range(20), range(10)])
    nobs = len(index)
    labels = rng.choice(["a", "b", "c"], nobs).astype(object)
    labels[rng.choice(nobs, 20, replace=False)] = None
    x = rng.standard_normal(nobs)
    y = 1 + x + 0.5 * (labels == "b") - 0.7 * (labels == "c")
    y = y + rng.standard_normal(nobs)
    frame = DataFrame(
        {"y": y, "const": 1.0, "x": x, "g": Categorical(labels)}, index=index
    )
    with pytest.warns(MissingValueWarning, match="missing values"):
        res = PooledOLS(frame.y, frame[["const", "x", "g"]]).fit()

    keep = frame["g"].notna().to_numpy()
    dummies = get_dummies(
        frame["g"][keep], prefix="g", prefix_sep=".", drop_first=True, dtype=float
    )
    regressors = np.column_stack([np.ones(keep.sum()), x[keep], dummies])
    expected = lstsq(regressors, y[keep], rcond=None)[0]
    assert res.nobs == keep.sum()
    assert list(res.params.index) == ["const", "x", "g.b", "g.c"]
    assert_allclose(res.params, expected, rtol=1e-10)


@pytest.mark.parametrize("dtype", ["object", "str", "string"])
@pytest.mark.parametrize("drop_first", [True, False])
def test_strings_with_missing_values_match_categoricals(dtype, drop_first):
    index = MultiIndex.from_product([["a", "b"], [0, 1]])
    group = Series(["first", None, "second", "first"], dtype=dtype, index=index)
    values = DataFrame({"group": group})
    data = PanelData(values, drop_first=drop_first)
    expected = PanelData(values.astype("category"), drop_first=drop_first)
    assert_frame_equal(data.dataframe, expected.dataframe)
    assert_equal(data.isnull.to_numpy(), [False, True, False, False])


@pytest.mark.parametrize("dtype", ["object", "str", "string"])
def test_strings_all_missing_values(dtype):
    # Without observed strings, keep the column and its missing observations.
    index = MultiIndex.from_product([["a", "b"], [0, 1]])
    values = DataFrame({"group": Series([None] * 4, dtype=dtype, index=index)})
    data = PanelData(values)
    assert list(data.dataframe.columns) == ["group"]
    assert data.isnull.all()


def test_string_missing_values_in_a_model():
    rng = np.random.default_rng(877)
    index = MultiIndex.from_product([range(20), range(10)])
    nobs = len(index)
    labels = rng.choice(["a", "b", "c"], nobs).astype(object)
    labels[rng.choice(nobs, 20, replace=False)] = None
    x = rng.standard_normal(nobs)
    y = 1 + x + 0.5 * (labels == "b") + rng.standard_normal(nobs)
    frame = DataFrame({"y": y, "const": 1.0, "x": x, "g": labels}, index=index)
    with pytest.warns(MissingValueWarning, match="missing values"):
        res = PooledOLS(frame.y, frame[["const", "x", "g"]]).fit()
    as_categorical = frame.assign(g=Categorical(labels))
    with pytest.warns(MissingValueWarning, match="missing values"):
        expected = PooledOLS(
            as_categorical.y, as_categorical[["const", "x", "g"]]
        ).fit()
    assert res.nobs == 180
    assert_allclose(res.params, expected.params, rtol=1e-12)
