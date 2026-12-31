"""Degrees of freedom of two effects with more than one connected component."""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from scipy import stats

from linearmodels.panel import PanelOLS
from linearmodels.panel.utility import AbsorbingEffectWarning
from linearmodels.shared.exceptions import MissingValueWarning, SingletonWarning
from linearmodels.shared.hypotheses import InvalidTestStatistic


def make_panel():
    rng = np.random.default_rng(371)
    entity = np.repeat(np.arange(9), 3)
    time = np.concatenate([np.tile(np.arange(3) + 3 * c, 3) for c in range(3)])
    index = pd.MultiIndex.from_arrays([entity, time], names=["entity", "time"])
    x = rng.standard_normal((len(index), 2))
    y = x @ [0.6, -0.4] + rng.standard_normal(9)[entity]
    y += rng.standard_normal(9)[time] + rng.standard_normal(len(index))
    data = pd.DataFrame(
        {
            "y": y,
            "x": x[:, 0],
            "z": x[:, 1],
            "const": 1.0,
            "weight": rng.uniform(0.4, 2.5, len(index)),
            "entity": entity,
            "time": time,
            "component": entity // 3,
            "a": entity * 17 + 5,
            "b": time * 17 + 5,
        },
        index=index,
    )
    return data.loc[(entity % 3 != 2) | (time % 3 != 2)]


def dummies(data, effects):
    return np.column_stack(
        [np.eye(data[name].nunique())[pd.factorize(data[name])[0]] for name in effects]
    )


def build(data, effects, *, constant=False, weighted=False):
    names = ["const", "x", "z"] if constant else ["x", "z"]
    other = [name for name in effects if name not in ("entity", "time")]
    return PanelOLS(
        data.y,
        data[names],
        weights=data.weight if weighted else None,
        entity_effects="entity" in effects,
        time_effects="time" in effects,
        other_effects=data[other] if other else None,
    )


@pytest.mark.parametrize(
    ("effects", "fit_options", "constant", "weighted"),
    [
        (("entity", "time"), {}, False, False),
        (("entity", "time"), {"low_memory": False}, True, False),
        (("entity", "time"), {"low_memory": True}, True, True),
        (("entity", "time"), {"use_lsdv": True}, True, True),
        (("entity", "time"), {"use_lsmr": True}, False, True),
        (("entity", "b"), {}, True, True),
        (("time", "a"), {}, False, True),
        (("a", "b"), {"cov_type": "robust"}, False, True),
        (("b", "a"), {"use_lsdv": True}, False, False),
    ],
)
def test_rank_and_inference(effects, fit_options, constant, weighted):
    data = make_panel()
    d = dummies(data, effects)
    x = data[["x", "z"]].to_numpy()
    y = data.y.to_numpy()
    w = data.weight.to_numpy() if weighted else np.ones(len(data))
    root = np.sqrt(w / w.mean())
    wd, wx, wy = root[:, None] * d, root[:, None] * x, root * y
    full = np.column_stack([wd, wx])
    coef, _, rank, _ = np.linalg.lstsq(full, wy, rcond=None)
    df = len(y) - rank
    assert np.linalg.matrix_rank(wd) == 15
    residual = wy - full @ coef
    rss = residual @ residual
    s2 = rss / df
    xd = wx - wd @ np.linalg.lstsq(wd, wx, rcond=None)[0]
    bread = np.linalg.inv(xd.T @ xd)
    covariance = s2 * bread
    if fit_options.get("cov_type") == "robust":
        score = xd * residual[:, None]
        covariance = (len(y) / df) * bread @ (score.T @ score) @ bread
    se = np.sqrt(np.diag(covariance))
    pooled = np.column_stack([root, wx])
    pooled_resid = wy - pooled @ np.linalg.lstsq(pooled, wy, rcond=None)[0]
    pooled_df = rank - np.linalg.matrix_rank(pooled)
    pooled_f = ((pooled_resid @ pooled_resid - rss) / pooled_df) / s2
    effects_resid = wy - wd @ np.linalg.lstsq(wd, wy, rcond=None)[0]
    model_f = ((effects_resid @ effects_resid - rss) / 2) / s2
    robust_f = coef[-2:] @ np.linalg.solve(covariance, coef[-2:]) / 2

    result = build(data, effects, constant=constant, weighted=weighted).fit(
        **fit_options
    )
    assert result.df_model == rank
    assert result.df_resid == df
    assert_allclose(result.params[["x", "z"]], coef[-2:], rtol=1e-6)
    assert_allclose(result.wresids, residual, rtol=1e-6, atol=1e-6)
    assert_allclose(result.resid_ss, rss, rtol=1e-6)
    assert_allclose(result.s2, s2, rtol=1e-6)
    assert_allclose(result.cov.loc[["x", "z"], ["x", "z"]], covariance, rtol=1e-6)
    assert_allclose(
        result.pvalues[["x", "z"]], 2 * stats.t.sf(abs(coef[-2:] / se), df), rtol=1e-6
    )
    ci = coef[-2:, None] + se[:, None] * stats.t.ppf([0.025, 0.975], df)
    assert_allclose(result.conf_int().loc[["x", "z"]], ci, rtol=1e-6, atol=1e-7)
    for test, expected, numerator in (
        (result.f_pooled, pooled_f, pooled_df),
        (result.f_statistic, model_f, 2),
        (result.f_statistic_robust, robust_f, 2),
    ):
        assert test.df == numerator
        assert test.df_denom == df
        assert_allclose(test.stat, expected, rtol=1e-6)
        assert_allclose(test.pval, stats.f.sf(expected, numerator, df), rtol=1e-6)


def small_panel():
    entity = np.repeat(np.arange(4), 2)
    time = np.r_[np.tile(np.arange(2), 2), np.tile(np.arange(2, 4), 2)]
    index = pd.MultiIndex.from_arrays([entity, time], names=["entity", "time"])
    x = np.tile([-1.0, 1.0, 1.0, -1.0], 2)
    eps = x * np.repeat([1.0, -1.0], 4)
    y = 2 * x + eps + entity - time
    return pd.DataFrame(
        {"y": y, "x": x, "first": x * (entity < 2), "second": x * (entity >= 2)},
        index=index,
    )


def test_identified_model_is_not_saturated():
    data = small_panel()
    result = PanelOLS(data.y, data[["x"]], entity_effects=True, time_effects=True).fit()
    assert result.df_model == 7
    assert result.df_resid == 1
    assert_allclose(result.params, [2.0])
    assert_allclose(result.resid_ss, 8.0)
    assert_allclose(result.s2, 8.0)
    assert_allclose(result.std_errors, [1.0])


def test_truly_saturated_model():
    data = small_panel()
    model = PanelOLS(
        data.y, data[["first", "second"]], entity_effects=True, time_effects=True
    )
    with pytest.raises(ValueError, match="no residual degrees of freedom"):
        model.fit()
    result = model.fit(debiased=False)
    assert result.df_model == 8
    assert result.df_resid == 0
    assert isinstance(result.f_statistic, InvalidTestStatistic)


@pytest.mark.parametrize(
    ("options", "extra_df"),
    [
        ({"debiased": False}, 15),
        ({"auto_df": False, "count_effects": True}, 15),
        ({"auto_df": False, "count_effects": False}, 0),
        ({"cov_type": "robust"}, 15),
        ({"cov_type": "clustered", "cluster_entity": True}, 8),
        ({"cov_type": "clustered", "cluster_time": True}, 8),
        (
            {
                "cov_type": "clustered",
                "cluster_entity": True,
                "cluster_time": True,
                "fix_psd": True,
            },
            15,
        ),
        (
            {
                "cov_type": "clustered",
                "cluster_entity": True,
                "auto_df": False,
                "count_effects": True,
            },
            15,
        ),
        (
            {
                "cov_type": "clustered",
                "cluster_entity": True,
                "auto_df": False,
                "count_effects": False,
            },
            0,
        ),
    ],
)
def test_covariance_correction_and_model_rank(options, extra_df):
    data = make_panel()
    result = build(data, ("entity", "time")).fit(**options)
    assert result.df_model == 17
    assert result.df_resid == len(data) - 17
    denom = len(data) - extra_df - 2 * options.get("debiased", True)
    assert_allclose(result.s2, result.resid_ss / denom)


def test_both_effects_nested_in_clusters():
    data = make_panel()
    result = build(data, ("entity", "time")).fit(
        cov_type="clustered", clusters=data[["component"]]
    )
    assert result.df_model == 17
    assert result.df_resid == len(data) - 17
    assert_allclose(result.s2, result.resid_ss / (len(data) - 2))


def test_bridge_permutation_and_unobserved_levels():
    data = make_panel()
    base = data[["y"]].copy()
    # Add one edge joining the first two components, keeping every level.
    edge = pd.DataFrame(
        {"y": [1.5]}, index=pd.MultiIndex.from_tuples([(0, 3)], names=base.index.names)
    )
    bridged = pd.concat([base, edge])
    for frame, expected in ((base, 15), (bridged, 16)):
        result = PanelOLS(
            frame.y, frame.iloc[:, :0], entity_effects=True, time_effects=True
        ).fit()
        assert result.df_model == expected
        assert result.df_resid == len(frame) - expected
        changed = frame.sample(frac=1, random_state=74)
        changed.index = pd.MultiIndex.from_arrays(
            [
                changed.index.get_level_values(0).map(lambda x: f"e-{13 * x}"),
                changed.index.get_level_values(1) * 57 + 2000,
            ],
            names=base.index.names,
        )
        changed.index = changed.index.set_levels(
            [
                list(changed.index.levels[0]) + ["absent"],
                list(changed.index.levels[1]) + [9000],
            ]
        )
        permuted = PanelOLS(
            changed.y, changed.iloc[:, :0], entity_effects=True, time_effects=True
        ).fit()
        assert permuted.df_model == result.df_model
        assert permuted.df_resid == result.df_resid
        assert_allclose(permuted.resid_ss, result.resid_ss)


def test_rank_uses_effective_sample():
    data = make_panel()
    extras = pd.DataFrame(
        {
            "entity": [0, 40, 41],
            "time": [3, 40, 0],
            "y": [np.nan, 1.1, 2.2],
            "x": [1.1, 0.3, 0.5],
        },
        index=pd.MultiIndex.from_tuples(
            [(0, 3), (40, 40), (41, 0)], names=data.index.names
        ),
    )
    data = pd.concat([data, extras])
    other = pd.DataFrame(
        {"a": pd.Categorical(data.entity * 19), "b": pd.Categorical(data.time * 19)},
        index=data.index,
    )
    with pytest.warns((MissingValueWarning, SingletonWarning)) as seen:
        result = PanelOLS(
            data.y, data[["x"]], other_effects=other, singletons=False
        ).fit()
    assert {item.category for item in seen} >= {MissingValueWarning, SingletonWarning}
    assert result.nobs == 24
    assert result.df_model == 16
    assert result.df_resid == 8


def test_implicit_constant_and_absorbed_column():
    data = make_panel()
    data["g"] = (data.entity % 2 == 0).astype(float)
    data["gbar"] = 1.0 - data.g
    with pytest.warns(AbsorbingEffectWarning):
        result = PanelOLS(
            data.y,
            data[["g", "gbar", "x"]],
            entity_effects=True,
            time_effects=True,
            drop_absorbed=True,
        ).fit()
    rank = np.linalg.matrix_rank(
        np.column_stack([dummies(data, ("entity", "time")), data.x])
    )
    assert result.df_model == rank
    assert result.df_resid == len(data) - rank
    explicit = PanelOLS(
        data.y, data[["const", "x"]], entity_effects=True, time_effects=True
    ).fit()
    assert_allclose(result.params["x"], explicit.params["x"])
    for test, expected in (
        (result.f_statistic, explicit.f_statistic),
        (result.f_statistic_robust, explicit.f_statistic_robust),
    ):
        assert test.df == expected.df == 1
        assert test.df_denom == expected.df_denom == result.df_resid
        assert_allclose(test.stat, expected.stat, rtol=1e-8)
