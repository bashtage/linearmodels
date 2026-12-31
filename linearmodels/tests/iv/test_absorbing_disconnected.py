"""Degrees of freedom of AbsorbingLS when the graph of two effects is not connected."""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from linearmodels.iv.absorbing import AbsorbingLS
from linearmodels.panel import PanelOLS


@pytest.fixture(scope="module")
def data():
    # Three blocks of entities that do not share a time period
    rng = np.random.default_rng(980)
    entity = np.repeat(np.arange(9), 4)
    time = np.concatenate([np.tile(np.arange(4) + 4 * c, 3) for c in range(3)])
    index = pd.MultiIndex.from_arrays([entity, time], names=["entity", "time"])
    n = len(index)
    df = pd.DataFrame(
        {
            "x": rng.standard_normal(n),
            "z": rng.standard_normal(n),
            "const": 1.0,
            "weight": rng.uniform(0.5, 2, n),
            "e": pd.Categorical(entity),
            "t": pd.Categorical(time),
            "g": pd.Categorical(rng.integers(0, 3, n)),
        },
        index=index,
    )
    df["y"] = df.x - df.z + rng.standard_normal(9)[entity] + rng.standard_normal(n)
    # Unbalanced
    return df.drop(index=[(0, 0), (5, 6)])


def dummies(cats):
    return np.column_stack([pd.get_dummies(cats[col]).to_numpy(float) for col in cats])


@pytest.mark.parametrize("constant", [True, False])
@pytest.mark.parametrize(
    ("method", "weighted"), [("hdfe", False), ("lsmr", False), ("lsmr", True)]
)
def test_disconnected_matches_dummy_regression(data, method, weighted, constant):
    names = ["x", "z", "const"] if constant else ["x", "z"]
    weights = data.weight if weighted else None
    mod = AbsorbingLS(data.y, data[names], absorb=data[["e", "t"]], weights=weights)
    res = mod.fit(cov_type="unadjusted", debiased=True, method=method)

    root = np.sqrt(data.weight / data.weight.mean()) if weighted else 1 + 0 * data.x
    full = np.column_stack([data[["x", "z"]], dummies(data[["e", "t"]])])
    full = root.to_numpy()[:, None] * full
    y = root.to_numpy() * data.y.to_numpy()
    beta, _, rank, _ = np.linalg.lstsq(full, y, rcond=None)
    resid = y - full @ beta
    cov = np.linalg.pinv(full.T @ full) * (resid @ resid) / (len(y) - rank)
    # 9 entities and 12 periods in 3 components
    assert rank == 2 + 9 + 12 - 3
    assert res.df_model == rank
    assert res.df_resid == len(y) - rank
    assert res.df_absorbed == rank - len(names)
    assert_allclose(res.params.iloc[:2], beta[:2], rtol=1e-6)
    assert_allclose(res.std_errors.iloc[:2], np.sqrt(np.diag(cov))[:2], rtol=1e-6)


@pytest.mark.parametrize("cluster", [None, "e", "t", "g", "block"])
def test_disconnected_matches_panel_ols(data, cluster):
    # The effects that are nested in the clusters are not counted. The blocks
    # nest both effects
    if cluster is None:
        config = panel_config = {"cov_type": "robust"}
    else:
        clusters = data.e.astype(int) // 3 if cluster == "block" else data[cluster]
        clusters = clusters.astype(int)
        config = {"cov_type": "clustered", "clusters": clusters}
        panel_config = {**config, "group_debias": True}
    res = AbsorbingLS(data.y, data[["x", "z"]], absorb=data[["e", "t"]]).fit(
        debiased=True, **config
    )
    panel = PanelOLS(
        data.y, data[["x", "z"]], entity_effects=True, time_effects=True
    ).fit(debiased=True, **panel_config)
    assert res.df_resid == panel.df_resid
    assert_allclose(res.std_errors, panel.std_errors, rtol=1e-6)


def test_one_residual_degree_of_freedom():
    # 2 blocks of 2 entities and 2 periods. The count that assumes a connected graph
    # leaves no degrees of freedom
    absorb = pd.DataFrame(
        {
            "e": pd.Categorical([0, 0, 1, 1, 2, 2, 3, 3]),
            "t": pd.Categorical([0, 1, 0, 1, 2, 3, 2, 3]),
        }
    )
    rng = np.random.default_rng(0)
    y, x = rng.standard_normal((2, 8))
    res = AbsorbingLS(y, x, absorb=absorb).fit(debiased=True)
    assert res.df_resid == 1
    assert np.isfinite(res.std_errors).all()


def test_refit_and_other_terms(data):
    # The count does not accumulate when the variables are absorbed again, and other
    # absorbed terms add their number of columns
    absorb = data[["e", "t"]].assign(z=data.z)
    mod = AbsorbingLS(data.y, data[["x"]], absorb=absorb)
    first = mod.fit(method="lsmr")
    second = mod.fit(method="auto", use_cache=False)
    assert first.df_absorbed == second.df_absorbed == 9 + 12 - 3 + 1


def test_three_effects_are_an_upper_bound(data):
    cats = data[["e", "t", "g"]]
    res = AbsorbingLS(data.y, data[["x"]], absorb=cats).fit()
    assert res.df_absorbed == 9 + 12 + 3 - 2
    assert res.df_absorbed > np.linalg.matrix_rank(dummies(cats))
