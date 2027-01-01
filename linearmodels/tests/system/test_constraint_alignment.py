import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
from pandas.testing import assert_frame_equal, assert_series_equal
import pytest

from linearmodels.system import IV3SLS, SUR, IVSystemGMM


@pytest.fixture
def equations():
    rng = np.random.default_rng(154)
    x1 = pd.DataFrame(rng.normal(size=(100, 2)), columns=["w", "x"])
    x2 = pd.DataFrame(rng.normal(size=(100, 2)), columns=["b_c", "z"])
    return {
        "a_b": {"dependent": x1.sum(axis=1) + rng.normal(size=100), "exog": x1},
        "a": {"dependent": x2.sum(axis=1) + rng.normal(size=100), "exog": x2},
    }


@pytest.fixture
def constraint_inputs(equations):
    rows = ["first", "second", "third"]
    columns = SUR(equations).param_names
    r = pd.DataFrame(np.eye(4)[:3], index=rows, columns=columns)
    q = pd.Series([0.5, -1.0, 2.0], index=rows, name="target")
    return r, q


@pytest.mark.parametrize("model_type", [SUR, IV3SLS, IVSystemGMM])
@pytest.mark.parametrize(
    ("permute_columns", "permute_rows"),
    [(True, False), (False, True), (True, True)],
    ids=["columns", "rows", "both"],
)
def test_constraint_alignment(
    equations, constraint_inputs, model_type, permute_columns, permute_rows
):
    r, q = constraint_inputs
    model = model_type(equations)
    model.add_constraints(r, q)
    expected = model.fit()

    shuffled_r = r.iloc[:, [2, 0, 3, 1]] if permute_columns else r.copy()
    shuffled_q = q.iloc[[1, 2, 0]] if permute_rows else q.copy()
    original_r, original_q = shuffled_r.copy(), shuffled_q.copy()
    model.add_constraints(shuffled_r, shuffled_q)
    actual = model.fit()

    assert_allclose(actual.params, expected.params)
    assert_allclose(actual.cov, expected.cov)
    assert_allclose(r @ actual.params, q)
    assert_frame_equal(model.constraints.r, r)
    assert_series_equal(model.constraints.q, q)
    assert_frame_equal(shuffled_r, original_r)
    assert_series_equal(shuffled_q, original_q)


@pytest.mark.parametrize(
    ("columns", "rows", "targets"),
    [
        (None, None, None),
        ([3, 0, 1, 2], [8, 9, 7], [9, 7, 8]),
        (["w", "x", "y", "z"], ["a", "b", "c"], ["d", "e", "f"]),
        (
            ["a_b_x", "a_b_w", "a_z", None],
            ["first", "second", "third"],
            ["second", "third", None],
        ),
        (
            ["a_b_x", "a_b_w", "a_z", "a_z"],
            ["first", "first", "third"],
            ["first", "third", "first"],
        ),
        (
            ["a_b_x", "a_b_w", "a_z", "other"],
            ["first", "second", "third"],
            ["second", "third", "other"],
        ),
    ],
    ids=["default", "integers", "unrelated", "missing", "repeated", "partial"],
)
def test_constraints_by_position(equations, constraint_inputs, columns, rows, targets):
    model = SUR(equations)
    r, q = constraint_inputs
    model.add_constraints(r, q)
    expected = model.fit()

    positional_r = pd.DataFrame(r.to_numpy(), columns=columns, index=rows)
    positional_q = pd.Series(q.to_numpy(), index=targets)
    model.add_constraints(positional_r, positional_q)
    actual = model.fit()

    assert_allclose(actual.params, expected.params)
    assert_allclose(actual.cov, expected.cov)
    assert_frame_equal(model.constraints.r, positional_r)
    assert_series_equal(model.constraints.q, positional_q.set_axis(positional_r.index))


def test_repeated_parameter_names(equations):
    # These equation and regressor names produce the same combined label.
    equations["a_b"]["exog"] = equations["a_b"]["exog"].rename(columns={"w": "c"})
    model = SUR(equations)
    assert model.param_names == ["a_b_c", "a_b_x", "a_b_c", "a_z"]
    r = pd.DataFrame([[1.0, 0.0, 0.0, 0.0]])
    q = pd.Series([0.5])
    model.add_constraints(r, q)
    expected = model.fit()

    labelled_r = r.set_axis(["a_z", "a_b_c", "a_b_x", "a_b_c"], axis=1)
    model.add_constraints(labelled_r, q)
    actual = model.fit()

    assert_allclose(actual.params, expected.params)
    assert_allclose(actual.cov, expected.cov)
    assert_frame_equal(model.constraints.r, labelled_r)
