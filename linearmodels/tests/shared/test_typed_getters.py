from typing import Any

import numpy as np
import pandas as pd
import pytest

from linearmodels.panel.data import PanelData
from linearmodels.shared.typed_getters import (
    get_array_like,
    get_bool,
    get_float,
    get_panel_data_like,
    get_string,
)

ARRAY_LIKE: tuple[type, ...] = (np.ndarray, pd.Series, pd.DataFrame)
PANEL_LIKE: tuple[type, ...] = (*ARRAY_LIKE, PanelData)
ARRAYS: tuple[Any, ...] = (np.array([1.0]), pd.Series([1.0]), pd.DataFrame([[1.0]]))
PANELS: tuple[Any, ...] = (*ARRAYS, PanelData(np.array([[[1.0]]])))

try:
    import xarray as xr

    ARRAY_LIKE += (xr.DataArray,)
    PANEL_LIKE += (xr.DataArray,)
    ARRAYS += (xr.DataArray(ARRAYS[0]),)
    PANELS += (xr.DataArray(ARRAYS[0]),)
except ImportError:
    pass


@pytest.fixture(params=ARRAYS)
def arr(request):
    return request.param


@pytest.fixture(params=PANELS)
def panel(request):
    return request.param


def test_bool():
    assert get_bool({"v": True}, "v")
    assert get_bool({"v": True}, "a") is False
    with pytest.raises(TypeError, match=r".not a bool"):
        get_bool({"v": "True"}, "v")
    with pytest.raises(TypeError, match=r".not a bool"):
        get_bool({"v": 1}, "v")
    with pytest.raises(TypeError, match=r".not a bool"):
        get_bool({"v": 1.0}, "v")


def test_numpy_scalars():
    for value in (np.int32(3), np.int64(3), np.float32(3), np.float64(3)):
        out = get_float({"v": value}, "v")
        assert out == 3.0
        assert type(out) is float
    assert get_bool({"v": np.True_}, "v") is True
    assert get_bool({"v": np.False_}, "v") is False


def test_float():
    out = get_float({"v": 1}, "v")
    assert out == 1.0
    assert type(out) is float
    assert get_float({"v": 2.5}, "v") == 2.5
    assert get_float({"v": 1.0}, "a") is None
    assert get_float({"v": None}, "v") is None
    with pytest.raises(TypeError, match=r".not a float"):
        get_float({"v": "1.0"}, "v")


@pytest.mark.parametrize("value", [True, False, np.bool_(True), np.bool_(False)])
def test_float_rejects_bool(value):
    with pytest.raises(TypeError, match=r".not a float"):
        get_float({"v": value}, "v")


def test_string():
    assert get_string({"v": "1"}, "v") == "1"
    assert get_string({"v": True}, "a") is None
    with pytest.raises(TypeError, match=r".not a str"):
        get_string({"v": 1.0}, "v")
    with pytest.raises(TypeError, match=r".not a str"):
        get_string({"v": b"1"}, "v")
    assert get_string({"v": None}, "v") is None


def test_array_like(arr):
    assert isinstance(get_array_like({"v": arr}, "v"), ARRAY_LIKE)
    assert get_array_like({"v": arr}, "a") is None
    with pytest.raises(TypeError, match=r".not array-like"):
        get_array_like({"v": 1}, "v")
    with pytest.raises(TypeError, match=r".not array-like"):
        get_array_like({"v": [1]}, "v")


def test_panel_data_like(panel):
    assert isinstance(get_panel_data_like({"v": panel}, "v"), PANEL_LIKE)
    assert get_panel_data_like({"v": panel}, "a") is None
    with pytest.raises(TypeError, match=r"v found in the dictionary"):
        get_panel_data_like({"v": 1}, "v")
    with pytest.raises(TypeError, match=r"v found in the dictionary"):
        get_panel_data_like({"v": [1]}, "v")
