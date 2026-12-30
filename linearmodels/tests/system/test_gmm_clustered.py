"""
Clustered weights and covariance of IVSystemGMM.

The moment conditions of an observation in all of the equations belong to the same
cluster, so they are summed over the equations as well as over the observations.
"""

import warnings

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from linearmodels.datasets import wage_panel
from linearmodels.iv import IVGMM
from linearmodels.shared.exceptions import MissingValueWarning, NegativeVarianceWarning
from linearmodels.system import IVSystemGMM
from linearmodels.system.covariance import GMMClusteredCovariance
from linearmodels.system.gmm import OneWayClusteredWeightMatrix

NGROUPS = 40
NOBS = 6 * NGROUPS


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(20261229)
    clusters = np.repeat(np.arange(NGROUPS), NOBS // NGROUPS)
    common = rng.standard_normal((NGROUPS, 6))[clusters]
    z = rng.standard_normal((NOBS, 4)) + 0.5 * common[:, :4]
    e = rng.standard_normal((NOBS, 2)) @ np.array([[1, 0.5], [0, 1]]) + common[:, 4:]
    df = pd.DataFrame(z, columns=["z1", "z2", "z3", "z4"])
    df["const"] = 1.0
    df["w1"], df["w2"] = rng.standard_normal((2, NOBS))
    df["x1"] = df.z1 + 0.6 * df.z2 + 0.5 * e[:, 0] + rng.standard_normal(NOBS)
    df["x2"] = df.z3 - 0.7 * df.z4 + 0.5 * e[:, 1] + rng.standard_normal(NOBS)
    df["y1"] = 1 + 0.5 * df.w1 + 1.5 * df.x1 + e[:, 0]
    df["y2"] = -1 + 0.2 * df.w2 - 0.7 * df.x2 + e[:, 1]
    df["v1"], df["v2"] = rng.uniform(0.5, 2, (2, NOBS))
    df["clusters"] = clusters
    df["other"] = rng.integers(0, 10, NOBS)
    # The clusters do not have to be sorted
    return df.sample(frac=1, random_state=0).reset_index(drop=True)


def equations(df, weights=False):
    out = {
        "a": {
            "dependent": df.y1,
            "exog": df[["const", "w1"]],
            "endog": df.x1,
            "instruments": df[["z1", "z2"]],
        },
        "b": {
            "dependent": df.y2,
            "exog": df[["const", "w2"]],
            "endog": df.x2,
            "instruments": df[["z3", "z4"]],
        },
    }
    if weights:
        out["a"]["weights"] = df.v1
        out["b"]["weights"] = df.v2
    return out


def cluster_sums_cov(moments, clusters):
    """Clustered covariance of the moments, from its definition"""
    sums = [moments[clusters == c].sum(0) for c in np.unique(clusters)]
    return sum(np.outer(s, s) for s in sums) / moments.shape[0]


def moment_conditions(mod, params):
    loc, out = 0, []
    for y, x, z in zip(mod._wy, mod._wx, mod._wz, strict=True):
        beta = params[loc : loc + x.shape[1], None]
        out.append(z * (y - x @ beta))
        loc += x.shape[1]
    return np.concatenate(out, 1)


@pytest.mark.parametrize("weights", [False, True])
@pytest.mark.parametrize("center", [False, True])
@pytest.mark.parametrize("debiased", [False, True])
def test_direct(data, weights, center, debiased):
    clusters = data.clusters.to_numpy()
    options = {"center": center, "debiased": debiased}
    mod = IVSystemGMM(
        equations(data, weights), weight_type="clustered", clusters=clusters, **options
    )
    one_step = mod.fit(iter_limit=1).params.to_numpy()
    res = mod.fit(cov_type="clustered", clusters=clusters, debiased=debiased)

    ze = moment_conditions(mod, one_step)
    if center:
        ze = ze - ze.mean(0)
    w = cluster_sums_cov(ze, clusters)
    group_scale = NGROUPS / (NGROUPS - 1) * (NOBS - 1) / NOBS
    if debiased:
        # All equations have 3 regressors
        w *= NOBS / (NOBS - 3) * group_scale
    assert_allclose(res.w, w)

    x = np.zeros((NOBS, 2, 6))
    x[:, 0, :3], x[:, 1, 3:] = mod._wx
    z = np.zeros((NOBS, 2, 8))
    z[:, 0, :4], z[:, 1, 4:] = mod._wz
    y = np.stack([a[:, 0] for a in mod._wy], 1)
    xz = np.einsum("tek,tel->kl", x, z) / NOBS
    zy = np.einsum("tel,te->l", z, y) / NOBS
    wi = np.linalg.inv(w)
    bread = np.linalg.inv(xz @ wi @ xz.T)
    params = bread @ xz @ wi @ zy
    assert_allclose(res.params, params)

    omega = cluster_sums_cov(moment_conditions(mod, params), clusters)
    cov = bread @ xz @ wi @ omega @ wi @ xz.T @ bread / NOBS
    if debiased:
        cov *= NOBS / (NOBS - 3)
    assert_allclose(res.cov, cov)
    group_debiased = mod.fit(
        cov_type="clustered", clusters=clusters, debiased=debiased, group_debias=True
    )
    assert_allclose(group_debiased.cov, cov * group_scale)


@pytest.mark.parametrize("center", [False, True])
@pytest.mark.parametrize("debiased", [False, True])
def test_one_equation_is_ivgmm(data, center, debiased):
    weight = {"clusters": data.clusters, "center": center, "debiased": debiased}
    cov = {"clusters": data.clusters, "debiased": debiased}
    eqn = equations(data)["a"]
    res = IVSystemGMM({"a": eqn}, weight_type="clustered", **weight).fit(
        cov_type="clustered", group_debias=debiased, **cov
    )
    expected = IVGMM(**eqn, weight_type="clustered", **weight).fit(
        cov_type="clustered", **cov
    )
    assert_allclose(res.params, expected.params)
    assert_allclose(res.cov, expected.cov)
    assert_allclose(res.j_stat.stat, expected.j_stat.stat)
    assert res.j_stat.df == expected.j_stat.df


@pytest.mark.parametrize("iter_limit", [1, 2, 100])
def test_system_is_ivgmm_of_the_stacked_equations(data, iter_limit):
    def stack(a, b):
        a, b = data[a].to_numpy(), data[b].to_numpy()
        return np.block(
            [[a, np.zeros((NOBS, b.shape[1]))], [np.zeros((NOBS, a.shape[1])), b]]
        )

    stacked = IVGMM(
        np.r_[data.y1, data.y2],
        stack(["const", "w1"], ["const", "w2"]),
        stack(["x1"], ["x2"]),
        stack(["z1", "z2"], ["z3", "z4"]),
        weight_type="clustered",
        clusters=np.r_[data.clusters, data.clusters],
    ).fit(
        cov_type="clustered",
        clusters=np.r_[data.clusters, data.clusters],
        iter_limit=iter_limit,
        tol=1e-10,
    )
    res = IVSystemGMM(
        equations(data), weight_type="clustered", clusters=data.clusters
    ).fit(
        cov_type="clustered", clusters=data.clusters, iter_limit=iter_limit, tol=1e-10
    )
    # IVGMM puts the exogenous regressors of both equations first
    order = [0, 1, 4, 2, 3, 5]
    assert_allclose(res.params, stacked.params.iloc[order], rtol=1e-6)
    assert_allclose(res.cov, stacked.cov.iloc[order, order], rtol=1e-6)
    assert_allclose(res.j_stat.stat, stacked.j_stat.stat, rtol=1e-6)


def test_against_r():
    # The covariance of the moment conditions is from meatCL in sandwich 3.1.3, with
    # type="HC0", and the estimates and their covariance from the formulas of GMM in R.
    # cadjust=False with one-way clusters. cadjust=True with two-way clusters, whose
    # covariance is multiplied by (n - 1) / n, which meatCL does not do with HC0
    df = wage_panel.load()
    df["hours"] /= 1000
    formula = {
        "wage": "lwage ~ 1 + expersq + union + [hours ~ married + black]",
        "hours": "hours ~ 1 + union + [lwage ~ educ + exper]",
    }
    mod = IVSystemGMM.from_formula(
        formula, df, weight_type="clustered", clusters=df["nr"]
    )
    res = mod.fit(cov_type="clustered", clusters=df["nr"])
    params = [
        -0.57523560501188,
        0.00103390325758,
        0.26914653672948,
        0.95378739721642,
        1.23142738894081,
        -0.20173256034344,
        0.62209292896553,
    ]
    std_errors = [
        0.386241189834521,
        0.000461869744563,
        0.040645548172899,
        0.184113718691725,
        0.115265429032762,
        0.035209844637293,
        0.071229368419142,
    ]
    assert_allclose(res.params, params, rtol=1e-7)
    assert_allclose(res.std_errors, std_errors, rtol=1e-7)
    assert_allclose(res.j_stat.stat, 28.3898945097, rtol=1e-7)
    assert res.j_stat.df == 2

    res = mod.fit(cov_type="clustered", clusters=df[["nr", "year"]], group_debias=True)
    std_errors = [
        0.406133673525483,
        0.000655733103826,
        0.038899860089593,
        0.199147378241307,
        0.184282558400290,
        0.034359855979443,
        0.107444608514014,
    ]
    assert_allclose(res.std_errors, std_errors, rtol=1e-7)


def test_one_observation_in_each_cluster_is_robust(data):
    clusters = np.arange(NOBS)[::-1]
    robust = IVSystemGMM(equations(data)).fit()
    res = IVSystemGMM(equations(data), weight_type="clustered", clusters=clusters).fit(
        cov_type="clustered", clusters=clusters
    )
    assert_allclose(res.params, robust.params)
    assert_allclose(res.cov, robust.cov)
    no_clusters = IVSystemGMM(equations(data)).fit(cov_type="clustered")
    assert_allclose(no_clusters.cov, robust.cov)


def test_constraints(data):
    mod = IVSystemGMM(equations(data), weight_type="clustered", clusters=data.clusters)
    r = pd.DataFrame([[0, 0, 1, 0, 0, 1]], columns=mod.param_names)
    mod.add_constraints(r)
    res = mod.fit(cov_type="clustered", clusters=data.clusters)
    assert_allclose(res.params["a_x1"], -res.params["b_x2"])
    assert_allclose(res.std_errors["a_x1"], res.std_errors["b_x2"])
    assert res.j_stat.df == 3


def test_results(data):
    mod = IVSystemGMM(equations(data), weight_type="clustered", clusters=data.clusters)
    res = mod.fit(cov_type="clustered", clusters=data.clusters)
    assert res.weight_type == "clustered"
    assert_allclose(res.weight_config["clusters"], data.clusters)
    assert not res.weight_config["center"]
    assert_allclose(res.cov_config["clusters"][:, 0], data.clusters)
    assert not res.cov_config["group_debias"]
    assert "clustered" in str(res.summary)
    assert "Clustered" in str(res.equations["a"].summary)


@pytest.mark.parametrize("kind", ["list", "strings", "categorical", "frame"])
def test_cluster_containers(data, kind):
    labels = "c" + data.clusters.astype(str)
    clusters = {
        "list": data.clusters.tolist(),
        "strings": labels,
        "categorical": labels.astype("category"),
        "frame": data[["clusters"]],
    }[kind]

    def fit(value):
        mod = IVSystemGMM(equations(data), weight_type="clustered", clusters=value)
        return mod.fit(cov_type="clustered", clusters=value)

    assert_allclose(fit(clusters).cov, fit(data.clusters).cov)


def two_way_data(seed):
    rng = np.random.default_rng(seed)
    cols = ["y1", "y2", "w1", "w2", "x1", "x2", "z1", "z2", "z3", "z4"]
    df = pd.DataFrame(rng.standard_normal((40, len(cols))), columns=cols)
    df["const"] = 1.0
    df[["x1", "x2"]] += df[["z1", "z3"]].to_numpy()
    return df, rng.integers(0, 4, (40, 2))


def test_two_way_not_psd():
    df, clusters = two_way_data(0)
    mod = IVSystemGMM(equations(df))
    with pytest.warns(NegativeVarianceWarning, match="fix_psd=True") as record:
        res = mod.fit(cov_type="clustered", clusters=clusters)
    assert len(record) == 1
    # The warning refers to the call to fit
    assert record[0].filename == __file__
    eigenvalues, vectors = np.linalg.eigh(res.cov)
    assert eigenvalues.min() < 0

    with pytest.warns(NegativeVarianceWarning, match="were set to zero"):
        fixed = mod.fit(cov_type="clustered", clusters=clusters, fix_psd=True)
    expected = (vectors * np.maximum(eigenvalues, 0)) @ vectors.T
    assert_allclose(fixed.cov, expected, atol=1e-12)
    with pytest.raises(TypeError, match="fix_psd must be a bool"):
        mod.fit(cov_type="clustered", clusters=clusters, fix_psd="yes")


@pytest.mark.parametrize("center", [False, True])
def test_too_few_clusters(data, center):
    # There are 8 moment conditions
    clusters = np.arange(NOBS) % 7
    mod = IVSystemGMM(
        equations(data), weight_type="clustered", clusters=clusters, center=center
    )
    with pytest.raises(ValueError, match="number of clusters, which is 7"):
        mod.fit()
    # The first step does not use the clusters
    mod.fit(iter_limit=1)
    # The covariance is not inverted
    res = IVSystemGMM(equations(data)).fit(cov_type="clustered", clusters=clusters)
    assert np.all(np.isfinite(res.std_errors))


def test_centered_weights_need_one_more_cluster(data):
    clusters = np.arange(NOBS) % 8
    options = {"weight_type": "clustered", "clusters": clusters}
    IVSystemGMM(equations(data), **options).fit()
    with pytest.raises(ValueError, match="number of clusters, which is 8"):
        IVSystemGMM(equations(data), center=True, **options).fit()


def test_missing_values_are_dropped_first(data):
    df = data.copy()
    df.loc[[3, 50], "x2"] = np.nan
    kept = df.x2.notnull()
    with pytest.warns(MissingValueWarning):
        mod = IVSystemGMM(
            equations(df), weight_type="clustered", clusters=df.clusters[kept]
        )
    res = mod.fit(cov_type="clustered", clusters=df.clusters[kept])
    complete = df[kept].reset_index(drop=True)
    expected = IVSystemGMM(
        equations(complete), weight_type="clustered", clusters=complete.clusters
    ).fit(cov_type="clustered", clusters=complete.clusters)
    assert_allclose(res.cov, expected.cov)


def test_labels_must_match(data):
    df = data.set_index(pd.Index([f"obs{i}" for i in range(NOBS)]))
    eqns = equations(df)
    wrong = df.clusters.iloc[::-1]
    with pytest.raises(ValueError, match="row index of clusters does not match"):
        IVSystemGMM(eqns, weight_type="clustered", clusters=wrong)
    mod = IVSystemGMM(eqns, weight_type="clustered", clusters=df.clusters)
    with pytest.raises(ValueError, match="row index of clusters does not match"):
        mod.fit(cov_type="clustered", clusters=wrong)


def test_invalid_clusters(data):
    eqns = equations(data)
    with pytest.raises(ValueError, match="clusters must be a 1-d array"):
        IVSystemGMM(eqns, weight_type="clustered", clusters=data[["clusters", "other"]])
    mod = IVSystemGMM(
        eqns, weight_type="clustered", clusters=data.clusters.to_numpy()[1:]
    )
    with pytest.raises(ValueError, match="clusters has the wrong nobs"):
        mod.fit()
    mod = IVSystemGMM(eqns)
    with pytest.raises(ValueError, match="clusters must be an ndarray"):
        mod.fit(cov_type="clustered", clusters=data.clusters.to_numpy()[1:])
    with pytest.raises(ValueError, match="'clusters' is not accepted"):
        mod.fit(cov_type="robust", clusters=data.clusters)


def test_estimators(data):
    mod = IVSystemGMM(equations(data))
    x, z = mod._wx, mod._wz
    eps = np.asarray(mod.fit().resids)
    weight = OneWayClusteredWeightMatrix(data.clusters)
    assert "Clustered (One-way) Weighting" in str(weight)
    w = weight.weight_matrix(x, z, eps)
    cov = GMMClusteredCovariance(x, z, eps, w, clusters=data.clusters)
    assert "GMM Clustered Covariance" in str(cov)
    # The sandwich simplifies if the weights use the same residuals and clusters
    q = np.block(
        [
            [z[0].T @ x[0], np.zeros((4, 3))],
            [np.zeros((4, 3)), z[1].T @ x[1]],
        ]
    )
    expected = np.linalg.inv(q.T @ np.linalg.inv(w) @ q) * NOBS
    assert_allclose(cov.cov, expected)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        two_way = GMMClusteredCovariance(
            x, z, eps, w, clusters=data[["clusters", "other"]]
        )
        assert np.all(np.isfinite(two_way.cov))
