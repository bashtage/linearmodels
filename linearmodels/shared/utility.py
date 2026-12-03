"""
Utility classes and functions that the models share.
"""

from __future__ import annotations

from collections.abc import (
    Callable,
    ItemsView,
    Iterable,
    Iterator,
    KeysView,
    Mapping,
    MutableMapping,
    Sequence,
    ValuesView,
)
from typing import Any, Protocol, TypeVar, cast
import warnings

from formulaic import ModelMatrix, ModelSpec
from formulaic.errors import DataMismatchWarning
from formulaic.materializers.base import FormulaMaterializer
from formulaic.materializers.types import NAAction
from formulaic.parser.types.factor import Factor
from formulaic.utils.context import capture_context
import numpy as np
from pandas import DataFrame, Index, MultiIndex, Series, isna

from linearmodels.typing import AnyArray, Label

_KT = TypeVar("_KT")
_VT_co = TypeVar("_VT_co", covariant=True)


class SupportsKeysAndGetItem(Protocol[_KT, _VT_co]):
    """Protocol for objects that have ``keys`` and can be indexed by their keys."""

    def keys(self) -> Iterable[_KT]:
        """Return the keys."""
        ...

    def __getitem__(self, __k: _KT, /) -> _VT_co: ...


def _new_attr_dict_(*args: Iterable[tuple[Any, Any]]) -> AttrDict:
    attr_dict = AttrDict()
    for k, v in args:
        attr_dict[k] = v
    return attr_dict


class AttrDict(MutableMapping):
    """
    Ordered dictionary-like object that exposes keys as attributes.

    Parameters
    ----------
    *args : mapping or sequence of tuple
        A mapping, or a sequence of (key, value) pairs, with the initial items.
        The arguments are those of ``dict``.
    **kwargs
        Items to add, with the names of the keyword arguments as keys.
    """

    def update(
        self,
        *args: SupportsKeysAndGetItem[Any, Any] | Iterable[tuple[Any, Any]],
        **kwargs: Any,
    ) -> None:
        """
        Update AD from dictionary or iterable E and F.

        If E is present and has a .keys() method, then does:  for k in E: AD[k] = E[k]
        If E is present and lacks a .keys() method, then does:  for k, v in E: AD[k] = v
        In either case, this is followed by: for k in F:  AD[k] = F[k]

        Parameters
        ----------
        *args : mapping or iterable of tuple
            At most one mapping, or iterable of (key, value) pairs, which is E.
        **kwargs
            The items of F, with the names of the keyword arguments as keys.
        """
        self.__private_dict__.update(*args, **kwargs)

    def clear(self) -> None:
        """Remove all items from AD."""
        self.__private_dict__.clear()

    def copy(self) -> AttrDict:
        """
        Create a shallow copy of AD.

        Returns
        -------
        AttrDict
            A copy that has the same keys and values.
        """
        ad = AttrDict()
        for key in self.__private_dict__.keys():
            ad[key] = self.__private_dict__[key]
        return ad

    def keys(self) -> KeysView[Any]:
        """
        Return an ordered list-like object providing a view on AD's keys.

        Returns
        -------
        KeysView
            View of the keys.
        """
        return self.__private_dict__.keys()

    def items(self) -> ItemsView[Any, Any]:
        """
        Return an ordered list-like object providing a view on AD's items.

        Returns
        -------
        ItemsView
            View of the (key, value) pairs.
        """
        return self.__private_dict__.items()

    def values(self) -> ValuesView[Any]:
        """
        Return an ordered list-like object providing a view on AD's values.

        Returns
        -------
        ValuesView
            View of the values.
        """
        return self.__private_dict__.values()

    def pop(self, key: Label, default: Any = None) -> Any:
        """
        Remove specified key and return the corresponding value.

        Parameters
        ----------
        key : hashable
            The key to remove.
        default : object, optional
            The value to return if the key is not found. The default is None.

        Returns
        -------
        object
            The value of the key, or ``default`` if the key is not found.
        """

        return self.__private_dict__.pop(key, default)

    def __reduce__(
        self,
    ) -> tuple[
        Callable[[Iterable[tuple[Any, Any]]], AttrDict], tuple[tuple[Any, Any], ...]
    ]:
        return _new_attr_dict_, tuple((k, v) for k, v in self.items())

    def __len__(self) -> int:
        return self.__private_dict__.__len__()

    def __repr__(self) -> str:
        out = self.__private_dict__.__str__()
        return "AttrDict" + out

    def __str__(self) -> str:
        return self.__repr__()

    def __init__(
        self, *args: Mapping[Any, Any] | Sequence[tuple[Any, Any]], **kwargs: Any
    ) -> None:
        self.__dict__["__private_dict__"] = dict(*args, **kwargs)

    def __contains__(self, item: Label) -> bool:
        return self.__private_dict__.__contains__(item)

    def __getitem__(self, item: Label) -> Any:
        return self.__private_dict__[item]

    def __setitem__(self, key: Label, value: Any) -> None:
        if key == "__private_dict__":
            raise KeyError("__private_dict__ is reserved and cannot be set.")
        self.__private_dict__[key] = value

    def __delitem__(self, key: Label) -> None:
        del self.__private_dict__[key]

    def __getattr__(self, key: Label) -> Any:
        if key not in self.__private_dict__:
            raise AttributeError
        return self.__private_dict__[key]

    def __setattr__(self, key: Label, value: Any) -> None:
        if key == "__private_dict__":
            raise AttributeError("__private_dict__ is invalid")
        self.__private_dict__[key] = value

    def __delattr__(self, key: Label) -> None:
        del self.__private_dict__[key]

    def __dir__(self) -> Iterable[str]:
        out = [str(key) for key in self.__private_dict__.keys()]
        out += list(super().__dir__())
        filtered = [key for key in out if key.isidentifier()]
        return sorted(set(filtered))

    def __iter__(self) -> Iterator[Label]:
        return self.__private_dict__.__iter__()


def ensure_unique_column(col_name: str, df: DataFrame, addition: str = "_") -> str:
    """
    Create a column name that is not a column of a DataFrame.

    Parameters
    ----------
    col_name : str
        The preferred name.
    df : DataFrame
        The frame that must not have a column with the name.
    addition : str, optional
        The string that is added before and after the name until it is not the
        name of a column of ``df``. The default is ``"_"``.

    Returns
    -------
    str
        ``col_name`` if it is not a column of ``df``, and otherwise the name with
        ``addition`` added at both ends as often as needed.
    """
    while col_name in df:
        col_name = addition + col_name + addition
    return col_name


def model_matrix_from_formula(
    formula: str,
    data: Any,
    context: int | Mapping[str, Any] | None = None,
    ensure_full_rank: bool = True,
) -> ModelMatrix:
    """
    Build the model matrix of a formula keeping the observations with missing data.

    Observations with a missing value in a categorical variable are kept in the
    model matrix, which encodes the missing category as a row of zeros in the
    dummy columns. This function sets these entries to NaN, so that the models
    treat the observations as missing, as they do with arrays.

    Parameters
    ----------
    formula : str
        The formula that describes the model matrix.
    data : Any
        The data to build the model matrix from.
    context : Mapping of str to object or int, optional
        The variables that the formula can use, in addition to ``data``. An
        integer is the depth of the caller frame to capture the variables from.
    ensure_full_rank : bool, optional
        Whether the model matrix should have full rank. The default is True.

    Returns
    -------
    ModelMatrix
        The model matrix of ``data``, with NaN in the dummy columns of the
        observations where a categorical variable is missing.
    """
    if isinstance(context, int):
        context = capture_context(context + 1)
    spec = ModelSpec.from_spec(
        formula, ensure_full_rank=ensure_full_rank, na_action=NAAction("ignore")
    )
    materializer = spec.get_materializer(data, context=context)
    mm = materializer.get_model_matrix(spec)
    _set_missing_categorical_dummies_to_nan(mm, materializer)
    return mm


def _set_missing_categorical_dummies_to_nan(
    mm: ModelMatrix, materializer: FormulaMaterializer
) -> None:
    """
    Set the dummy columns of missing categorical variables to NaN.

    Parameters
    ----------
    mm : ModelMatrix
        The model matrix to modify.
    materializer : FormulaMaterializer
        The materializer that built ``mm``, which caches the factor values.
    """
    spec = mm.model_spec
    categorical = {
        expr
        for expr, state in spec.encoder_state.items()
        if isinstance(state, tuple) and state[0] is Factor.Kind.CATEGORICAL
    }
    if not categorical:
        return
    missing: dict[Any, np.ndarray] = {}
    for expr in categorical:
        factor = materializer.factor_cache.get(expr)
        if factor is None:
            continue
        values = getattr(factor.values, "__wrapped__", factor.values)
        if isinstance(values, dict):
            continue
        try:
            mask = np.asarray(isna(values))
        except (TypeError, ValueError):
            continue
        if mask.ndim == 1 and mask.shape[0] == len(mm):
            missing[expr] = mask
    for term, factors in spec.term_factors.items():
        mask = np.zeros(len(mm), dtype=bool)
        for factor in factors:
            if factor.expr in missing:
                mask |= missing[factor.expr]
        if not mask.any():
            continue
        columns = [mm.columns[i] for i in spec.term_indices[term]]
        for column in columns:
            mm[column] = mm[column].astype(float)
            mm.loc[mask, column] = np.nan


def model_matrix_from_spec(
    spec: ModelSpec, data: Any, context: Mapping[str, Any] | None = None
) -> ModelMatrix:
    """
    Build the model matrix of data with the specification of another model matrix.

    Parameters
    ----------
    spec : ModelSpec
        The specification of a model matrix, which sets the levels of the
        categorical variables and the state of the stateful transforms, such as
        ``center``.
    data : DataFrame
        The data to build the model matrix from.
    context : Mapping of str to object, optional
        The variables that the formula can use, in addition to ``data``.

    Returns
    -------
    ModelMatrix
        The model matrix of ``data``.

    Raises
    ------
    ValueError
        If a categorical variable has a value in ``data`` that is not one of its
        levels in ``spec``. formulaic would encode it as the base level, with a
        ``DataMismatchWarning``.
    """
    materializer = spec.get_materializer(data, context=context)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DataMismatchWarning)
        try:
            mm = materializer.get_model_matrix(spec)
        except DataMismatchWarning:
            mm = None
    if mm is None:
        levels = {f.expr: set(c.levels) for f, c in spec.factor_contrasts.items()}
        new_levels = []
        for expr in sorted(levels):
            values = Series(materializer.factor_cache[expr].values.__wrapped__)
            seen = values.dropna().drop_duplicates().tolist()
            new = [v for v in seen if v not in levels[expr]]
            if new:
                new_levels.append(f"{expr}: {', '.join(map(repr, new))}")
        if new_levels:
            raise ValueError(
                "data contains levels of categorical variables that are not in the "
                "estimation data. " + "; ".join(new_levels)
            )
        # The warning was only for missing values, which formulaic reports again
        materializer = spec.get_materializer(data, context=context)
        mm = materializer.get_model_matrix(spec)
    _set_missing_categorical_dummies_to_nan(mm, materializer)
    return mm


def panel_to_frame(
    x: AnyArray | None,
    items: Sequence[Label] | Index,
    major_axis: Sequence[Label] | Index,
    minor_axis: Sequence[Label] | Index,
    swap: bool = False,
) -> DataFrame:
    """
    Construct a multiindex DataFrame using Panel-like arguments.

    Parameters
    ----------
    x : ndarray or None
        3-d array with shape (nitem, nmajor, nminor). If None, the frame has no
        values.
    items : sequence or Index
        Labels of the items, which become the columns.
    major_axis : sequence or Index
        Labels of the major axis.
    minor_axis : sequence or Index
        Labels of the minor axis.
    swap : bool, optional
        Whether to swap the major and minor axes. The default is False.

    Returns
    -------
    DataFrame
        The frame, with a two-level index named ``"major"`` and ``"minor"``.

    Notes
    -----
    This function is equivalent to

    Panel(x, items, major_axis, minor_axis).to_frame()

    if ``swap`` is True, it is equivalent to

    Panel(x, items, major_axis, minor_axis).swapaxes(1,2).to_frame()
    """
    nmajor = np.arange(len(major_axis)).tolist()
    nminor = np.arange(len(minor_axis)).tolist()
    final_levels = [major_axis, minor_axis]
    mi = MultiIndex.from_product([nmajor, nminor])
    if x is not None:
        shape = x.shape
        x = x.reshape((shape[0], shape[1] * shape[2])).T
    df = DataFrame(x, columns=Index(items), index=mi)
    if swap:
        df.index = mi.swaplevel()
        df = df.sort_index()
        final_levels = [minor_axis, major_axis]
    mi_index = cast("MultiIndex", df.index)
    df.index = mi_index.set_levels(levels=final_levels, level=[0, 1])
    df.index.names = ["major", "minor"]
    return df


class DataFrameWrapper:
    """
    Wrapper around a pandas DataFrame deferring frame's construction.

    Parameters
    ----------
    values : ndarray
        The data to use in the DataFrame's constructor.
    columns : list of str, optional
        The column names of the frame. The default is the integers from 0.
    index : Index or list of str, optional
        The index to use. The default is the integers from 0.
    """

    def __init__(
        self,
        values: AnyArray,
        *,
        columns: list[str] | None = None,
        index: Index | list[str] | None = None,
    ) -> None:
        self._values = values
        self._columns = columns
        if isinstance(index, list):
            index = Index(index)
        self._index: Index | None = index

    def __call__(self) -> DataFrame:
        return DataFrame(self._values, columns=self._columns, index=self._index)


class SeriesWrapper:
    """
    Wrapper around a pandas Series deferring series' construction.

    Parameters
    ----------
    values : ndarray
        The data to use in the Series' constructor.
    name : str, optional
        The name of the series. The default is no name.
    index : Index or list of str, optional
        The index to use. The default is the integers from 0.
    """

    def __init__(
        self,
        values: AnyArray,
        *,
        name: str | None = None,
        index: Index | list[str] | None = None,
    ) -> None:
        self._values = values
        self._name = name
        if isinstance(index, list):
            index = Index(index)
        self._index: Index | None = index

    def __call__(self) -> Series:
        return Series(self._values, name=self._name, index=self._index)
