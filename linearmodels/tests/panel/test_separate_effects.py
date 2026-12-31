import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from statsmodels.tools.tools import add_constant

from linearmodels.datasets import wage_panel
from linearmodels.panel.model import PanelOLS
from linearmodels.shared.exceptions import SingletonWarning


def _lsdv_two_way(
    y: pd.Series,
    exog: pd.DataFrame,
    g1: np.ndarray,
    g2: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit exact LSDV with two sets of effects and return observation-level effects."""
    d1 = pd.get_dummies(g1, drop_first=False, dtype=float).to_numpy()
    d2 = pd.get_dummies(g2, drop_first=True, dtype=float).to_numpy()
    x_arr = exog.to_numpy(dtype=float)
    design = np.column_stack([x_arr, d1, d2])
    y_arr = y.to_numpy(dtype=float)
    if weights is not None:
        root_w = np.sqrt(weights)
        coef = np.linalg.lstsq(design * root_w[:, None], y_arr * root_w, rcond=None)[0]
    else:
        coef = np.linalg.lstsq(design, y_arr, rcond=None)[0]
    k_x = x_arr.shape[1]
    k_1 = d1.shape[1]
    eff1 = d1 @ coef[k_x : k_x + k_1]
    eff2 = d2 @ coef[k_x + k_1 :]
    return eff1, eff2


def _assert_constant_within_group(values: pd.Series, groups: np.ndarray) -> None:
    grouped = values.groupby(groups)
    spread = grouped.max() - grouped.min()
    assert_allclose(spread.to_numpy(), 0.0, atol=1e-12)


def test_separate_effects_wage_panel():
    data = wage_panel.load().set_index(["nr", "year"])
    exog = add_constant(data[["expersq"]])
    mod = PanelOLS(data.lwage, exog, entity_effects=True, time_effects=True)
    res = mod.fit(cov_type="clustered")

    sep = res.separate_effects
    assert list(sep.columns) == ["entity", "time"]
    assert sep.index.equals(res.estimated_effects.index)
    assert sep is res.separate_effects

    assert_allclose(
        sep.sum(axis=1).to_numpy(),
        res.estimated_effects["estimated_effects"].to_numpy(),
        atol=1e-11,
    )
    entities = sep.index.get_level_values(0).to_numpy()
    times = sep.index.get_level_values(1).to_numpy()
    _assert_constant_within_group(sep["entity"], entities)
    _assert_constant_within_group(sep["time"], times)

    lsdv_e, lsdv_t = _lsdv_two_way(data.lwage, exog, entities, times)
    assert_allclose(
        sep["entity"].to_numpy() - sep["entity"].iloc[0],
        lsdv_e - lsdv_e[0],
        atol=1e-10,
    )
    assert_allclose(
        sep["time"].to_numpy() - sep["time"].iloc[0],
        lsdv_t - lsdv_t[0],
        atol=1e-10,
    )


@pytest.mark.parametrize("unbalanced", [False, True])
@pytest.mark.parametrize("has_const", [True, False])
@pytest.mark.parametrize("weighted", [False, True])
def test_separate_effects_two_way_against_lsdv(unbalanced, has_const, weighted):
    rng = np.random.default_rng(12345)
    n_entities, n_times = 15, 8
    idx = pd.MultiIndex.from_product(
        [range(n_entities), range(2000, 2000 + n_times)], names=["entity", "time"]
    )
    n = len(idx)
    true_e = rng.normal(size=n_entities)[idx.get_level_values(0)]
    true_t = rng.normal(size=n_times)[idx.get_level_values(1) - 2000]
    x = pd.DataFrame(rng.normal(size=(n, 2)), index=idx, columns=["x1", "x2"])
    if has_const:
        x = add_constant(x)
    y = pd.Series(
        1.5 * x["x1"] - 0.7 * x["x2"] + true_e + true_t + rng.normal(scale=0.5, size=n),
        index=idx,
        name="y",
    )
    weights = pd.Series(rng.uniform(0.5, 2.5, size=n), index=idx) if weighted else None

    if unbalanced:
        keep = rng.random(n) > 0.25
        y = y.loc[keep]
        x = x.loc[keep]
        if weights is not None:
            weights = weights.loc[keep]

    mod = PanelOLS(y, x, weights=weights, entity_effects=True, time_effects=True)
    res = mod.fit()

    sep = res.separate_effects
    assert list(sep.columns) == ["entity", "time"]
    assert sep.index.equals(res.estimated_effects.index)
    assert_allclose(
        sep.sum(axis=1).to_numpy(),
        res.estimated_effects["estimated_effects"].to_numpy(),
        atol=1e-11,
    )

    entities = sep.index.get_level_values(0).to_numpy()
    times = sep.index.get_level_values(1).to_numpy()
    _assert_constant_within_group(sep["entity"], entities)
    _assert_constant_within_group(sep["time"], times)

    w_arr = weights.to_numpy() if weights is not None else None
    lsdv_e, lsdv_t = _lsdv_two_way(y, x, entities, times, weights=w_arr)
    assert_allclose(
        sep["entity"].to_numpy() - sep["entity"].iloc[0],
        lsdv_e - lsdv_e[0],
        atol=1e-10,
    )
    assert_allclose(
        sep["time"].to_numpy() - sep["time"].iloc[0],
        lsdv_t - lsdv_t[0],
        atol=1e-10,
    )


def test_separate_effects_single_and_no_effects():
    rng = np.random.default_rng(42)
    idx = pd.MultiIndex.from_product([range(10), range(6)], names=["e", "t"])
    n = len(idx)
    x = add_constant(pd.DataFrame(rng.normal(size=(n, 1)), index=idx, columns=["x1"]))
    y = pd.Series(rng.normal(size=n), index=idx, name="y")
    other = pd.DataFrame(rng.integers(0, 4, size=(n, 1)), index=idx, columns=["grp"])

    res_none = PanelOLS(y, x).fit()
    assert res_none.separate_effects.empty
    assert list(res_none.separate_effects.columns) == []
    assert res_none.separate_effects.index.equals(res_none.estimated_effects.index)

    res_entity = PanelOLS(y, x, entity_effects=True).fit()
    assert list(res_entity.separate_effects.columns) == ["entity"]
    assert_allclose(
        res_entity.separate_effects["entity"].to_numpy(),
        res_entity.estimated_effects["estimated_effects"].to_numpy(),
        atol=1e-12,
    )

    res_time = PanelOLS(y, x, time_effects=True).fit()
    assert list(res_time.separate_effects.columns) == ["time"]
    assert_allclose(
        res_time.separate_effects["time"].to_numpy(),
        res_time.estimated_effects["estimated_effects"].to_numpy(),
        atol=1e-12,
    )

    res_other = PanelOLS(y, x, other_effects=other).fit()
    assert list(res_other.separate_effects.columns) == ["grp"]
    assert_allclose(
        res_other.separate_effects["grp"].to_numpy(),
        res_other.estimated_effects["estimated_effects"].to_numpy(),
        atol=1e-12,
    )


def test_separate_effects_with_other_effects():
    rng = np.random.default_rng(99)
    idx = pd.MultiIndex.from_product([range(12), range(6)], names=["e", "t"])
    n = len(idx)
    x = add_constant(pd.DataFrame(rng.normal(size=(n, 1)), index=idx, columns=["x1"]))
    y = pd.Series(rng.normal(size=n), index=idx, name="y")
    g1 = rng.integers(0, 4, size=n)
    g2 = rng.integers(0, 5, size=n)
    other1 = pd.DataFrame({"sector": g1}, index=idx)
    other2 = pd.DataFrame({"sector": g1, "region": g2}, index=idx)

    # entity + other
    res_eo = PanelOLS(y, x, entity_effects=True, other_effects=other1).fit()
    sep_eo = res_eo.separate_effects
    assert list(sep_eo.columns) == ["entity", "sector"]
    assert_allclose(
        sep_eo.sum(axis=1).to_numpy(),
        res_eo.estimated_effects["estimated_effects"].to_numpy(),
        atol=1e-11,
    )
    _assert_constant_within_group(
        sep_eo["entity"], sep_eo.index.get_level_values(0).to_numpy()
    )
    _assert_constant_within_group(sep_eo["sector"], g1)

    # time + other
    res_to = PanelOLS(y, x, time_effects=True, other_effects=other1).fit()
    sep_to = res_to.separate_effects
    assert list(sep_to.columns) == ["time", "sector"]
    assert_allclose(
        sep_to.sum(axis=1).to_numpy(),
        res_to.estimated_effects["estimated_effects"].to_numpy(),
        atol=1e-11,
    )
    _assert_constant_within_group(
        sep_to["time"], sep_to.index.get_level_values(1).to_numpy()
    )
    _assert_constant_within_group(sep_to["sector"], g1)

    # two other effects
    res_oo = PanelOLS(y, x, other_effects=other2).fit()
    sep_oo = res_oo.separate_effects
    assert list(sep_oo.columns) == ["sector", "region"]
    assert_allclose(
        sep_oo.sum(axis=1).to_numpy(),
        res_oo.estimated_effects["estimated_effects"].to_numpy(),
        atol=1e-11,
    )
    _assert_constant_within_group(sep_oo["sector"], g1)
    _assert_constant_within_group(sep_oo["region"], g2)

    # column name collision between entity_effects and other_effects column "entity"
    other_collision = pd.DataFrame({"entity": g1}, index=idx)
    res_col = PanelOLS(y, x, entity_effects=True, other_effects=other_collision).fit()
    assert list(res_col.separate_effects.columns) == ["entity", "other_entity"]
    assert_allclose(
        res_col.separate_effects.sum(axis=1).to_numpy(),
        res_col.estimated_effects["estimated_effects"].to_numpy(),
        atol=1e-11,
    )


def test_separate_effects_disconnected_components():
    rng = np.random.default_rng(7)
    # Component 1: entities 0..4 in periods 0..3
    # Component 2: entities 5..9 in periods 4..7
    idx1 = pd.MultiIndex.from_product([range(5), range(4)], names=["e", "t"])
    idx2 = pd.MultiIndex.from_product([range(5, 10), range(4, 8)], names=["e", "t"])
    idx = idx1.append(idx2)
    n = len(idx)
    x = add_constant(pd.DataFrame(rng.normal(size=(n, 1)), index=idx, columns=["x1"]))
    y = pd.Series(rng.normal(size=n), index=idx, name="y")

    res = PanelOLS(y, x, entity_effects=True, time_effects=True).fit()
    sep = res.separate_effects
    assert list(sep.columns) == ["entity", "time"]
    assert_allclose(
        sep.sum(axis=1).to_numpy(),
        res.estimated_effects["estimated_effects"].to_numpy(),
        atol=1e-11,
    )
    _assert_constant_within_group(
        sep["entity"], sep.index.get_level_values(0).to_numpy()
    )
    _assert_constant_within_group(sep["time"], sep.index.get_level_values(1).to_numpy())


def test_separate_effects_effects_only_and_singletons():
    rng = np.random.default_rng(2026)
    idx = pd.MultiIndex.from_product([range(8), range(5)], names=["e", "t"])
    n = len(idx)
    y = pd.Series(rng.normal(size=n), index=idx, name="y")

    # Effects-only model (0-column exog)
    empty_exog = pd.DataFrame(index=idx)
    res_eo = PanelOLS(y, empty_exog, entity_effects=True, time_effects=True).fit()
    sep_eo = res_eo.separate_effects
    assert list(sep_eo.columns) == ["entity", "time"]
    assert_allclose(
        sep_eo.sum(axis=1).to_numpy(),
        res_eo.estimated_effects["estimated_effects"].to_numpy(),
        atol=1e-11,
    )

    # Panel with a singleton entity (only observed in one period)
    extra_idx = pd.MultiIndex.from_tuples([(99, 0)], names=["e", "t"])
    y_sing = pd.concat([y, pd.Series([1.23], index=extra_idx, name="y")])
    x_sing = pd.DataFrame(
        rng.normal(size=(len(y_sing), 1)), index=y_sing.index, columns=["x1"]
    )
    with pytest.warns(SingletonWarning):
        mod = PanelOLS(
            y_sing, x_sing, entity_effects=True, time_effects=True, singletons=False
        )
    res_sing = mod.fit()
    sep_sing = res_sing.separate_effects
    assert sep_sing.index.equals(res_sing.estimated_effects.index)
    assert len(sep_sing) == n
    assert_allclose(
        sep_sing.sum(axis=1).to_numpy(),
        res_sing.estimated_effects["estimated_effects"].to_numpy(),
        atol=1e-11,
    )
