"""
The degrees of freedom of the clustered covariance of PanelOLS with one effect, and
with several effects (at the end)

The covariance does not count the degrees of freedom of an effect that is nested in
the clusters, since an effect with the same groups as a cluster (e.g., entity effects
and clustering by entity) is purged from the scores of the cluster. With several
cluster variables, e.g., two-way clustering, the effect has to be nested in all of them,
as in AbsorbingLS. It was nested if it was in the last cluster variable only, so that
the standard errors changed with the order of the cluster variables.

The reference is the covariance of the regression on the data from which the effect is
removed, written out in NumPy.
"""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from linearmodels.panel import PanelOLS


def make_data(unbalanced, seed=3, nentity=30, nperiod=8):
    """A panel with entities that are nested in industries"""
    rg = np.random.default_rng(seed)
    index = pd.MultiIndex.from_product(
        [np.arange(nentity), np.arange(nperiod)], names=["id", "year"]
    )
    entity, period = index.codes
    x = rg.standard_normal((index.shape[0], 2))
    effect = rg.standard_normal(nentity)[entity]
    shock = (1 + np.abs(x[:, 0])) * rg.standard_normal(index.shape[0])
    data = pd.DataFrame(
        {
            "y": x @ [0.5, -0.3] + effect + shock,
            "x1": x[:, 0],
            "x2": x[:, 1],
            "entity": entity,
            "time": period,
            "industry": entity // 5,
            "group": (entity + period) % 4,
        },
        index=index,
    )
    if unbalanced:
        keep = rg.random((nentity, nperiod)) > 0.3
        for i in range(nentity):
            keep[i, rg.choice(nperiod, 3, replace=False)] = True
        data = data.loc[keep.ravel()]
    return data


@pytest.fixture(params=[False, True], ids=["balanced", "unbalanced"], scope="module")
def data(request):
    return make_data(request.param)


EFFECTS = {
    "entity": {"entity_effects": True},
    "time": {"time_effects": True},
    "group": {"other_effects": ("group",)},
}
PAIRS = [
    ("entity", "time"),
    ("industry", "time"),
    ("industry", "entity"),
    ("group", "time"),
    ("entity", "group"),
]


def build(data, effect):
    options = dict(EFFECTS[effect])
    if "other_effects" in options:
        options["other_effects"] = data[list(options["other_effects"])]
    return PanelOLS(data["y"], data[["x1", "x2"]], **options)


def sum_of_scores(scores, groups):
    total = 0.0
    for key in np.unique(groups):
        score = scores[groups == key].sum(0)
        total = total + np.outer(score, score)
    return total


def clustered_covariance(data, effect, clusters, count_effects):
    """Debiased covariance of the regression on the data without the effect"""
    groups = data[effect].to_numpy()
    x = data[["x1", "x2"]] - data[["x1", "x2"]].groupby(groups).transform("mean")
    y = data["y"] - data["y"].groupby(groups).transform("mean")
    x, y = x.to_numpy(), y.to_numpy()
    resid = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    scores = x * resid[:, None]
    labels = [data[c].to_numpy() for c in clusters]
    meat = sum_of_scores(scores, labels[0])
    if len(labels) == 2:
        pairs = pd.factorize(pd.Series(list(zip(*labels, strict=True))))[0]
        meat = meat + sum_of_scores(scores, labels[1]) - sum_of_scores(scores, pairs)
    nobs, nvar = x.shape
    neffects = np.unique(groups).shape[0] if count_effects else 0
    bread = np.linalg.inv(x.T @ x)
    return bread @ meat @ bread * nobs / (nobs - neffects - nvar)


def is_nested(data, effect, clusters):
    """The groups of the effect are in a single group of every cluster variable"""
    by_effect = data.groupby(effect)
    return all(by_effect[c].nunique().max() == 1 for c in clusters)


# The two-way clustered covariance is not positive semi-definite in some samples
@pytest.mark.filterwarnings(
    "ignore::linearmodels.shared.exceptions.NegativeVarianceWarning"
)
@pytest.mark.parametrize("pair", PAIRS)
@pytest.mark.parametrize("effect", list(EFFECTS))
def test_clustered_covariance_against_hand_computation(data, effect, pair):
    mod = build(data, effect)
    expected = {}
    for clusters in (list(pair), list(reversed(pair))):
        res = mod.fit(cov_type="clustered", clusters=data[clusters])
        expected = clustered_covariance(
            data, effect, clusters, count_effects=not is_nested(data, effect, clusters)
        )
        assert_allclose(res.cov.to_numpy(), expected, rtol=1e-8)


# The two-way clustered covariance is not positive semi-definite in some samples
@pytest.mark.filterwarnings(
    "ignore::linearmodels.shared.exceptions.NegativeVarianceWarning"
)
@pytest.mark.parametrize("pair", PAIRS)
@pytest.mark.parametrize("effect", list(EFFECTS))
def test_order_of_the_clusters_does_not_matter(data, effect, pair):
    mod = build(data, effect)
    forward = mod.fit(cov_type="clustered", clusters=data[list(pair)])
    backward = mod.fit(cov_type="clustered", clusters=data[list(reversed(pair))])
    assert_allclose(forward.cov, backward.cov)


@pytest.mark.parametrize("effect", ["entity", "time"])
def test_cluster_entity_and_cluster_time(data, effect):
    # An effect that is nested in the clusters by entity or by time only is counted
    mod = build(data, effect)
    res = mod.fit(cov_type="clustered", cluster_entity=True, cluster_time=True)
    expected = clustered_covariance(
        data, effect, ["entity", "time"], count_effects=True
    )
    assert_allclose(res.cov.to_numpy(), expected, rtol=1e-8)
    one_way = mod.fit(
        cov_type="clustered",
        cluster_entity=effect == "entity",
        cluster_time=effect == "time",
    )
    expected = clustered_covariance(data, effect, [effect], count_effects=False)
    assert_allclose(one_way.cov.to_numpy(), expected, rtol=1e-8)


def test_nested_in_all_clusters_does_not_count_the_effects(data):
    # Entities are nested in industries: both cluster variables nest the entity effects
    mod = build(data, "entity")
    res = mod.fit(cov_type="clustered", clusters=data[["industry", "entity"]])
    counted = mod.fit(
        cov_type="clustered",
        clusters=data[["industry", "entity"]],
        auto_df=False,
        count_effects=True,
    )
    not_counted = mod.fit(
        cov_type="clustered",
        clusters=data[["industry", "entity"]],
        auto_df=False,
        count_effects=False,
    )
    assert_allclose(res.cov, not_counted.cov)
    assert not np.allclose(res.cov, counted.cov)


# Several effects. The effects that are nested in the clusters are not counted, nor is
# the constant, which is in their span, and each of the other effects counts its number
# of groups less one. If none is nested, all are counted.

SEVERAL = [
    # effects, clusters, the effects that are nested in the clusters
    (("entity", "time"), ["entity"], {"entity"}),
    (("entity", "time"), ["time"], {"time"}),
    (("entity", "time"), ["entity", "time"], set()),
    (("entity", "time"), ["industry", "entity"], {"entity"}),
    (("entity", "group"), ["entity"], {"entity"}),
    (("time", "group"), ["entity"], set()),
    (("time", "group"), ["time"], {"time"}),
    (("industry", "group"), ["industry"], {"industry"}),
    (("group", "industry"), ["industry"], {"industry"}),
]


def build_several(data, effects):
    options = {
        "entity_effects": "entity" in effects,
        "time_effects": "time" in effects,
    }
    other = [e for e in effects if e not in ("entity", "time")]
    if other:
        options["other_effects"] = data[other]
    return PanelOLS(data["y"], data[["x1", "x2"]], **options)


def dummy_covariance(data, effects, clusters, extra_df):
    """Debiased covariance of the regression on x and the dummies of the effects"""
    dummies = np.column_stack(
        [pd.get_dummies(data[e].astype("category")).to_numpy(float) for e in effects]
    )
    xy = data[["x1", "x2", "y"]].to_numpy()
    xy = xy - dummies @ np.linalg.lstsq(dummies, xy, rcond=None)[0]
    x, y = xy[:, :2], xy[:, 2]
    resid = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    scores = x * resid[:, None]
    labels = [data[c].to_numpy() for c in clusters]
    meat = sum_of_scores(scores, labels[0])
    if len(labels) == 2:
        pairs = pd.factorize(pd.Series(list(zip(*labels, strict=True))))[0]
        meat = meat + sum_of_scores(scores, labels[1]) - sum_of_scores(scores, pairs)
    nobs, nvar = x.shape
    bread = np.linalg.inv(x.T @ x)
    return bread @ meat @ bread * nobs / (nobs - extra_df - nvar)


@pytest.mark.parametrize(("effects", "clusters", "nested"), SEVERAL)
def test_several_effects_against_hand_computation(data, effects, clusters, nested):
    assert {e for e in effects if is_nested(data, e, clusters)} == nested
    groups = {e: data[e].nunique() for e in effects}
    if nested:
        extra_df = sum(groups[e] - 1 for e in effects if e not in nested)
    else:
        extra_df = sum(groups.values()) - (len(effects) - 1)
    mod = build_several(data, effects)
    res = mod.fit(cov_type="clustered", clusters=data[clusters])
    expected = dummy_covariance(data, effects, clusters, extra_df)
    assert_allclose(res.cov.to_numpy(), expected, rtol=1e-8)
    # auto_df=False counts every effect, as earlier versions did with several effects
    every = mod.fit(
        cov_type="clustered",
        clusters=data[clusters],
        auto_df=False,
        count_effects=True,
    )
    all_df = sum(groups.values()) - (len(effects) - 1)
    expected = dummy_covariance(data, effects, clusters, all_df)
    assert_allclose(every.cov.to_numpy(), expected, rtol=1e-8)


def test_several_effects_with_cluster_entity(data):
    # The entity effects are nested in the entity clusters, the time effects count
    mod = build_several(data, ("entity", "time"))
    res = mod.fit(cov_type="clustered", cluster_entity=True)
    extra_df = data["time"].nunique() - 1
    expected = dummy_covariance(data, ("entity", "time"), ["entity"], extra_df)
    assert_allclose(res.cov.to_numpy(), expected, rtol=1e-8)


def test_several_effects_do_not_depend_on_their_order(data):
    # The constant is in the span of the nested effect, whichever is first
    forward = build_several(data, ("industry", "group"))
    backward = build_several(data, ("group", "industry"))
    clusters = data[["industry"]]
    assert_allclose(
        forward.fit(cov_type="clustered", clusters=clusters).cov,
        backward.fit(cov_type="clustered", clusters=clusters).cov,
    )


def test_several_effects_with_a_constant(data):
    # The constant of exog is counted as a regressor, as with one effect
    exog = data[["x1", "x2"]].assign(const=1.0)
    mod = PanelOLS(data["y"], exog, entity_effects=True, time_effects=True)
    res = mod.fit(cov_type="clustered", cluster_entity=True, debiased=False)
    plain = mod.fit(
        cov_type="clustered",
        cluster_entity=True,
        debiased=False,
        auto_df=False,
        count_effects=False,
    )
    nobs = data.shape[0]
    extra_df = data["time"].nunique() - 1
    assert_allclose(res.cov, plain.cov * nobs / (nobs - extra_df), rtol=1e-10)
