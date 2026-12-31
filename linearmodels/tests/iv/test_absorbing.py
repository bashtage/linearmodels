from linearmodels.compat.scipy import csc_array, diags_array
from linearmodels.compat.statsmodels import Summary

from itertools import product
import struct

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pandas as pd
from pandas.testing import assert_frame_equal, assert_series_equal
import pytest
import scipy.sparse as sp

from linearmodels.iv._utility import annihilate
from linearmodels.iv.absorbing import (
    _VARIABLE_CACHE,
    AbsorbingLS,
    AbsorbingRegressor,
    Interaction,
    category_continuous_interaction,
    category_interaction,
    category_product,
    clear_cache,
    lsmr_annihilate,
)
from linearmodels.iv.model import _OLS
from linearmodels.iv.results import AbsorbingLSResults, OLSResults
from linearmodels.panel.utility import (
    AbsorbingEffectError,
    AbsorbingEffectWarning,
    dummy_matrix,
)
from linearmodels.shared.exceptions import MissingValueWarning
from linearmodels.shared.utility import AttrDict

NOBS = 100


class Hasher:
    @property
    def hash_func(self):
        try:
            import xxhash  # noqa: PLC0415

            return xxhash.xxh64()
        except ImportError:
            import hashlib  # noqa: PLC0415

            return hashlib.sha256()

    def single(self, value):
        h = self.hash_func
        h.update(np.ascontiguousarray(value))
        return h.hexdigest()


hasher = Hasher()


@pytest.fixture
def random_gen(request):
    return np.random.RandomState(12345678)


def random_cat(ncat, size, frame=False, rs=None):
    if rs is None:
        rs = np.random.RandomState()
    series = pd.Series(pd.Categorical(rs.randint(0, ncat, size, dtype=np.int8)))
    if frame:
        return pd.DataFrame(series)
    return series


def random_cont(size, rs=None):
    if rs is None:
        rs = np.random.RandomState()
    series = pd.Series(rs.standard_normal(size))
    return pd.DataFrame(series)


@pytest.fixture(scope="module", params=[1, 2, 3])
def cat(request):
    rs = np.random.RandomState(0)
    return pd.DataFrame(
        {str(i): random_cat(4, NOBS, rs=rs) for i in range(request.param)}
    )


@pytest.fixture(scope="module", params=[1, 2])
def cont(request):
    rs = np.random.RandomState(0)
    return pd.DataFrame(
        {
            "cont" + str(i): pd.Series(rs.standard_normal(NOBS))
            for i in range(request.param)
        }
    )


@pytest.fixture(scope="module", params=[True, False])
def weights(request):
    if not request.param:
        return None
    rs = np.random.RandomState(0)
    return rs.chisquare(10, NOBS) / 10.0


@pytest.fixture(scope="module", params=[0, 1, 2])
def interact(request):
    if not request.param:
        return None
    rs = np.random.RandomState(0)
    interactions = []
    for _ in range(request.param):
        cat = random_cat(4, 100, frame=True, rs=rs)
        cont = random_cont(100, rs=rs)
        interactions.append(Interaction(cat, cont))
    return interactions


def generate_data(
    k=3,
    const=True,
    nfactors=1,
    factor_density=10,
    nobs=2000,
    cont_interactions=1,
    factor_format="interaction",
    singleton_interaction=False,
    weighted=False,
    ncont=0,
):
    rs = np.random.RandomState(1234567890)
    density = [factor_density] * max(nfactors, cont_interactions)
    x = rs.standard_normal((nobs, k))
    if const:
        x = np.column_stack([np.ones(nobs), x])
    e = rs.standard_normal(nobs)
    y = x.sum(1) + e

    factors = []
    for i in range(nfactors):
        ncat = nobs // density[min(i, len(density) - 1)]
        fact = rs.randint(ncat, size=nobs)
        effects = rs.standard_normal(ncat)
        y += effects[fact]
        factors.append(pd.Series(pd.Categorical(fact)))
    conts = [pd.Series(rs.standard_normal(size=nobs)) for _ in range(ncont)]
    factors.extend(conts)

    if factors:
        factors = pd.concat(factors, axis=1)
        if factor_format == "interaction":
            if nfactors and ncont:
                factors = Interaction(
                    factors.iloc[:, :nfactors], factors.iloc[:, nfactors:]
                )
            elif nfactors:
                factors = Interaction(factors, None)
            else:
                factors = Interaction(None, factors)
    else:
        factors = None

    interactions = []
    for i in range(cont_interactions):
        ncat = nobs // density[min(i, len(density) - 1)]
        fact = rs.randint(ncat, size=nobs)
        effects = rs.standard_normal(nobs)
        y += effects
        df = pd.DataFrame(pd.Series(pd.Categorical(fact)), columns=[f"fact{i}"])
        df_eff = pd.DataFrame(effects[:, None], columns=[f"effect_{i}"])
        interactions.append(Interaction(df, df_eff))
    if factor_format == "pandas":
        for i, interact in enumerate(interactions):
            interactions[i] = pd.concat([interact.cat, interact.cont], axis=1)
    interactions = interactions if interactions else None
    if interactions and singleton_interaction:
        interactions = interactions[0]
    if weighted:
        weights = pd.DataFrame(rs.chisquare(10, size=(nobs, 1)) / 10)
    else:
        weights = None

    return AttrDict(
        y=y, x=x, absorb=factors, interactions=interactions, weights=weights
    )


# Permutations:
# k in (0,3), const in (True,False), factors=(0,1,2), interactions in (0,1)


# k=3, const=True, nfactors=1, factor_density=10, nobs=2000, cont_interactions=1,
#                   format='interaction', singleton_interaction=False
configs = product(
    [0, 3],  # k
    [False, True],  # constant
    [1, 2, 0],  # factors
    [10],  # density
    [2000],  # nobs
    [0, 1],  # cont interactions
    ["interaction", "pandas"],  # format
    [False, True],  # singleton
    [False, True],  # weighted
    [0, 1],  # ncont
)

data_configs = [c for c in configs if (c[2] or c[5] or c[9])]
id_str = (
    "k: {0}, const: {1}, nfactors: {2}, density: {3}, nobs: {4}, "
    "cont_interacts: {5}, format:{6}, singleton:{7}, weighted: {8}, ncont: {9}"
)
data_ids = [id_str.format(*config) for config in configs]


@pytest.fixture(scope="module", params=data_configs, ids=data_ids)
def data(request):
    return generate_data(*request.param)


configs_ols = product(
    [0, 3],  # k
    [False, True],  # constant
    [1, 2, 0],  # factors
    [50],  # density
    [500],  # nobs
    [0, 1],  # cont interactions
    ["interaction"],  # format
    [False],  # singleton
    [False, True],  # weighted
    [0, 1],  # ncont
)

configs_ols_data = [c for c in configs_ols if (c[0] or c[1])]
id_str = (
    "k: {0}, const: {1}, nfactors: {2}, density: {3}, nobs: {4}, "
    "cont_interacts: {5}, format:{6}, singleton:{7}, weighted: {8}, ncont: {9}"
)
ids_ols_data = [id_str.format(*config) for config in configs_ols]


@pytest.fixture(scope="module", params=configs_ols_data, ids=ids_ols_data)
def ols_data(request):
    return generate_data(*request.param)


@pytest.mark.smoke
def test_smoke(data):
    mod = AbsorbingLS(
        data.y,
        data.x,
        absorb=data.absorb,
        interactions=data.interactions,
        weights=data.weights,
    )
    res = mod.fit()
    assert isinstance(res.summary, Summary)
    assert isinstance(str(res.summary), str)


def test_refit_does_not_change_df_model():
    data = generate_data()
    mod = AbsorbingLS(
        data.y, data.x, absorb=data.absorb, interactions=data.interactions
    )
    res = mod.fit(debiased=True)
    res2 = mod.fit(debiased=True)
    assert res2.df_model == res.df_model
    assert res2.df_resid == res.df_resid
    assert_allclose(res2.f_statistic.pval, res.f_statistic.pval)


def test_absorbing_exceptions(random_gen):
    absorbed = random_gen.standard_normal((NOBS, 2))
    assert isinstance(absorbed, np.ndarray)
    with pytest.raises(TypeError, match=r"absorb must ba a DataFrame"):
        AbsorbingLS(
            random_gen.standard_normal(NOBS),
            random_gen.standard_normal((NOBS, 2)),
            absorb=absorbed,
        )
    with pytest.raises(ValueError, match=r"Array required to have"):
        AbsorbingLS(
            random_gen.standard_normal(NOBS), random_gen.standard_normal((NOBS - 1, 2))
        )
    with pytest.raises(ValueError, match=r"absorb and dependent have different number"):
        AbsorbingLS(
            random_gen.standard_normal(NOBS),
            random_gen.standard_normal((NOBS, 2)),
            absorb=pd.DataFrame(random_gen.standard_normal((NOBS - 1, 1))),
        )
    with pytest.raises(ValueError, match=r"interactions"):
        AbsorbingLS(
            random_gen.standard_normal(NOBS),
            random_gen.standard_normal((NOBS, 2)),
            interactions=random_cat(10, NOBS - 1, frame=True, rs=random_gen),
        )
    mod = AbsorbingLS(
        random_gen.standard_normal(NOBS),
        random_gen.standard_normal((NOBS, 2)),
        interactions=random_cat(10, NOBS, frame=True, rs=random_gen),
    )
    with pytest.raises(RuntimeError, match="fit must be called once before"):
        assert isinstance(mod.absorbed_dependent, pd.DataFrame)
    with pytest.raises(RuntimeError, match="fit must be called once before"):
        assert isinstance(mod.absorbed_exog, pd.DataFrame)
    interactions = random_gen.randint(0, 10, size=(NOBS, 2))
    assert isinstance(interactions, np.ndarray)
    with pytest.raises(TypeError, match=r"interactions must contain DataFrames"):
        AbsorbingLS(
            random_gen.standard_normal(NOBS),
            random_gen.standard_normal((NOBS, 2)),
            interactions=interactions,
        )


def test_clear_cache():
    _VARIABLE_CACHE["key"] = {"a": np.empty(100)}
    clear_cache()
    assert len(_VARIABLE_CACHE) == 0


def test_category_product(cat):
    prod = category_product(cat)
    if cat.shape[1] == 1:
        assert_series_equal(prod, cat.iloc[:, 0], check_names=False)
    else:
        alt = cat.iloc[:, 0].astype("int64")
        for i in range(1, cat.shape[1]):
            alt += 10 ** (4 * i) * cat.iloc[:, i].astype("int64")
        alt = pd.Categorical(alt)
        alt = pd.Series(alt)
        df = pd.DataFrame([prod.cat.codes, alt.cat.codes], index=["cat_prod", "alt"]).T
        g = df.groupby("cat_prod").alt
        assert (g.nunique() == 1).all()
        g = df.groupby("alt").cat_prod
        assert (g.nunique() == 1).all()


@pytest.mark.parametrize("ncat", [5, 10])
def test_category_product_large(random_gen, ncat):
    dfc = {}
    for i in range(ncat):
        dfc[str(i)] = random_cat(10, 1000)
    cat = pd.DataFrame(dfc)
    out = category_product(cat)
    bits = 64 if np.log2(10**ncat) > 32 else 32
    max_size = 64 if np.log2(out.cat.categories.max()) > 32 else 32
    assert bits == max_size


def test_category_product_too_large(random_gen):
    dfc = {}
    for i in range(20):
        dfc[str(i)] = random_cat(10, 1000)
    cat = pd.DataFrame(dfc)
    with pytest.raises(ValueError, match=r"There are too many cats"):
        category_product(cat)


def test_category_product_not_cat(random_gen):
    cat = pd.DataFrame(
        {str(i): pd.Series(random_gen.randint(0, 10, 1000)) for i in range(3)}
    )
    with pytest.raises(TypeError, match=r"cats must contain only"):
        category_product(cat)


def test_category_product_missing():
    index = pd.Index([f"r{i}" for i in range(6)])
    df = pd.DataFrame(
        {
            "a": pd.Categorical([2, 0, 2, 0, np.nan, 0], categories=[0, 1, 2]),
            "b": pd.Categorical([np.nan, 0, 1, np.nan, 1, 0], categories=[0, 1]),
        },
        index=index,
    )
    prod = category_product(df)
    expected_missing = df.isna().any(axis=1)
    assert prod.index.equals(index)
    assert_series_equal(prod.isna(), expected_missing)
    assert_array_equal(prod.cat.codes == -1, expected_missing.to_numpy())
    assert (prod.cat.categories >= 0).all()
    # Rows 1 and 5 share valid pair (0, 0); row 2 has distinct valid pair (2, 1)
    assert prod.iloc[1] == prod.iloc[5]
    assert prod.iloc[1] != prod.iloc[2]

    # Previously (a=0, b=NaN, c=1) bit-packed to 0 + (-1 << 1) + (1 << 2) == 2,
    # colliding with valid (a=0, b=1, c=0) == 2
    collide = pd.DataFrame(
        {
            "a": pd.Categorical([0, 0, 1, 1]),
            "b": pd.Categorical([np.nan, 1, 0, 1]),
            "c": pd.Categorical([1, 0, 0, 1]),
        }
    )
    prod_collide = category_product(collide)
    assert prod_collide.isna().tolist() == [True, False, False, False]
    assert prod_collide.cat.codes.iloc[0] == -1
    assert prod_collide.iloc[1:].nunique() == 3


def test_category_product_single_col_and_all_missing():
    single = pd.DataFrame({"a": pd.Categorical(["x", np.nan, "y", "x"])})
    prod_single = category_product(single)
    assert prod_single.isna().tolist() == [False, True, False, False]
    assert prod_single.cat.codes.iloc[1] == -1
    assert prod_single.iloc[0] == prod_single.iloc[3]
    assert prod_single.iloc[0] != prod_single.iloc[2]

    staggered = pd.DataFrame(
        {
            "a": pd.Categorical([np.nan, 0, np.nan]),
            "b": pd.Categorical([0, np.nan, np.nan]),
        },
        index=pd.Index(["i0", "i1", "i2"]),
    )
    prod_all_na = category_product(staggered)
    assert prod_all_na.index.equals(staggered.index)
    assert prod_all_na.isna().all()
    assert (prod_all_na.cat.codes == -1).all()
    assert len(prod_all_na.cat.categories) == 0


def test_category_interaction():
    c = pd.Series(pd.Categorical([0, 0, 0, 1, 1, 1]))
    actual = category_interaction(c, precondition=False).toarray()
    expected = np.zeros((6, 2))
    expected[:3, 0] = 1.0
    expected[3:, 1] = 1.0
    assert_allclose(actual, expected)

    actual = category_interaction(c, precondition=True).toarray()
    cond = np.sqrt((expected**2).sum(0))
    expected /= cond
    assert_allclose(actual, expected)


def test_category_continuous_interaction():
    c = pd.Series(pd.Categorical([0, 0, 0, 1, 1, 1]))
    v = pd.Series(np.arange(6.0))
    actual = category_continuous_interaction(c, v, precondition=False)
    expected = np.zeros((6, 2))
    expected[:3, 0] = v[:3]
    expected[3:, 1] = v[3:]

    assert_allclose(actual.toarray(), expected)

    actual = category_continuous_interaction(c, v, precondition=True)
    cond = np.sqrt((expected**2).sum(0))
    expected /= cond
    assert_allclose(actual.toarray(), expected)


def test_category_continuous_interaction_interwoven():
    c = pd.Series(pd.Categorical([0, 1, 0, 1, 0, 1]))
    v = pd.Series(np.arange(6.0))
    actual = category_continuous_interaction(c, v, precondition=False)
    expected = np.zeros((6, 2))
    expected[::2, 0] = v[::2]
    expected[1::2, 1] = v[1::2]
    assert_allclose(actual.toarray(), expected)


@pytest.mark.parametrize("precondition", [False, True])
def test_category_continuous_interaction_dataframe(precondition):
    c_series = pd.Series(pd.Categorical([0, 1, 0, 1, 0, 1]))
    c_frame = pd.DataFrame(
        {
            "g0": pd.Categorical([0, 0, 1, 1, 0, 1]),
            "g1": pd.Categorical(["a", "b", "a", "b", "a", "b"]),
        }
    )
    cont_df = pd.DataFrame(
        {
            "x0": np.arange(1.0, 7.0),
            "x1": np.arange(10.0, 70.0, 10.0),
            "x2": np.array([2.0, -1.0, 3.0, -2.0, 4.0, -3.0]),
        }
    )

    for cat_input in (c_series, c_frame):
        actual = category_continuous_interaction(
            cat_input, cont_df, precondition=precondition
        )
        expected_blocks = [
            category_continuous_interaction(
                cat_input, cont_df[col], precondition=precondition
            )
            for col in cont_df
        ]
        expected = sp.hstack(expected_blocks, format="csc")
        assert isinstance(actual, csc_array)
        assert actual.shape == expected.shape
        assert_allclose(actual.toarray(), expected.toarray())
        if precondition:
            col_norms = np.sqrt((actual.toarray() ** 2).sum(0))
            assert_allclose(col_norms, np.ones(actual.shape[1]))

    # Single-column DataFrame matches Series input
    single_df = cont_df[["x0"]]
    assert_allclose(
        category_continuous_interaction(
            c_series, single_df, precondition=precondition
        ).toarray(),
        category_continuous_interaction(
            c_series, cont_df["x0"], precondition=precondition
        ).toarray(),
    )


def test_category_continuous_interaction_multicol_int8_codes():
    # 100 categories fit in int8 codes, but 2 * 100 = 200 exceeds int8 max (127)
    n = 100
    c = pd.Series(pd.Categorical(np.arange(n)))
    assert c.cat.codes.dtype == np.int8
    cont_df = pd.DataFrame(
        {"x0": np.arange(1.0, n + 1.0), "x1": np.arange(101.0, 101.0 + n)}
    )
    actual = category_continuous_interaction(c, cont_df, precondition=False)
    assert actual.shape == (n, 2 * n)
    dense = actual.toarray()
    assert_allclose(dense[:, :n], np.diag(cont_df["x0"].to_numpy()))
    assert_allclose(dense[:, n:], np.diag(cont_df["x1"].to_numpy()))


def test_category_continuous_interaction_edge_cases():
    c = pd.Series(pd.Categorical([0, 1, 0, 1]))
    empty_cont = pd.DataFrame(index=c.index)
    for precondition in (False, True):
        out = category_continuous_interaction(c, empty_cont, precondition=precondition)
        assert isinstance(out, csc_array)
        assert out.shape == (4, 0)

    empty_c = pd.Series(pd.Categorical([]))
    empty_df = pd.DataFrame(
        {"x0": pd.Series(dtype=float), "x1": pd.Series(dtype=float)}
    )
    for precondition in (False, True):
        out = category_continuous_interaction(
            empty_c, empty_df, precondition=precondition
        )
        assert isinstance(out, csc_array)
        assert out.shape == (0, 0)

    with pytest.raises(ValueError, match="same number of rows"):
        category_continuous_interaction(c, pd.DataFrame({"x0": [1.0, 2.0]}))

    c_na = pd.DataFrame(
        {
            "a": pd.Categorical([0, 1, 0, 1]),
            "b": pd.Categorical([0, np.nan, 1, 0]),
        }
    )
    v_df = pd.DataFrame({"x0": [1.0, 2.0, 3.0, 4.0], "x1": [5.0, 6.0, 7.0, 8.0]})
    with pytest.raises(ValueError, match="missing values"):
        category_continuous_interaction(c_na, v_df, precondition=False)


def test_interaction_cat_only(cat):
    interact = Interaction(cat=cat)
    assert interact.nobs == cat.shape[0]
    assert_frame_equal(cat, interact.cat)
    expected = category_interaction(category_product(cat), precondition=False)
    actual = interact.sparse
    assert isinstance(actual, csc_array)
    assert_allclose(expected.toarray(), actual.toarray())


def test_interaction_cont_only(cont):
    interact = Interaction(cont=cont)
    assert interact.nobs == cont.shape[0]
    assert_frame_equal(cont, interact.cont)
    expected = cont.to_numpy()
    actual = interact.sparse
    assert isinstance(actual, csc_array)
    assert_allclose(expected, actual.toarray())


def test_interaction_cat_cont(cat, cont):
    interact = Interaction(cat=cat, cont=cont)
    assert interact.nobs == cat.shape[0]
    assert_frame_equal(cat, interact.cat)
    assert_frame_equal(cont, interact.cont)
    base = category_interaction(category_product(cat), precondition=False).toarray()
    expected = []
    for i in range(cont.shape[1]):
        element = base.copy()
        element[np.where(element)] = cont.iloc[:, i].to_numpy()
        expected.append(element)
    expected = np.column_stack(expected)
    actual = interact.sparse
    assert isinstance(actual, csc_array)
    assert_allclose(expected, interact.sparse.toarray())


def test_interaction_from_frame(cat, cont):
    base = Interaction(cat=cat, cont=cont)
    interact = Interaction.from_frame(pd.concat([cat, cont], axis=1))
    assert_allclose(base.sparse.toarray(), interact.sparse.toarray())


def test_interaction_cat_bad_nobs():
    with pytest.raises(ValueError, match=r"nobs must be provided when cat"):
        Interaction()
    with pytest.raises(ValueError, match=r"Both cat and cont are empty"):
        Interaction(cat=np.empty((100, 0)), cont=np.empty((100, 0)))


def test_empty_interaction():
    interact = Interaction(nobs=100)
    assert isinstance(interact.sparse, csc_array)
    assert interact.sparse.shape == (100, 0)


def test_interaction_cat_cont_convert(cat, cont):
    base = Interaction(cat, cont)
    interact = Interaction(cat.to_numpy(), cont)
    assert_allclose(base.sparse.toarray(), interact.sparse.toarray())


def test_absorbing_regressors(cat, cont, interact, weights):
    areg = AbsorbingRegressor(
        cat=cat, cont=cont, interactions=interact, weights=weights
    )
    rank = areg.approx_rank
    expected_rank = 0

    expected = []
    for i, col in enumerate(cat):
        expected_rank += pd.Series(cat[col].cat.codes).nunique() - (i > 0)
    expected.append(dummy_matrix(cat, precondition=False)[0])
    expected_rank += cont.shape[1]
    expected.append(csc_array(cont))
    if interact is not None:
        for inter in interact:
            interact_mat = inter.sparse
            expected_rank += interact_mat.shape[1]
            expected.append(interact_mat)
    expected = sp.hstack(expected, format="csc")
    if weights is not None:
        expected = (diags_array(np.sqrt(weights)).dot(expected)).asformat("csc")
    actual = areg.regressors
    assert expected.shape == actual.shape
    assert_array_equal(expected.indptr, actual.indptr)
    assert_array_equal(expected.indices, actual.indices)
    assert_allclose(expected.toarray(), actual.toarray())
    assert expected_rank == rank


def test_absorbing_regressors_hash(cat, cont, interact, weights):
    areg = AbsorbingRegressor(
        cat=cat, cont=cont, interactions=interact, weights=weights
    )
    # Build hash
    hashes = [("cat", hasher.single(cat[col].cat.codes.to_numpy().data)) for col in cat]
    for col in cont:
        values = cont[col].to_numpy()
        hashes.append(("cont", values.dtype.str, hasher.single(values.data)))
    if interact is not None:
        for inter in interact:
            hashes.extend(inter.hash)
    if weights is not None:
        hashes.append(("weights", hasher.single(weights.data)))
    hashes = tuple(sorted(hashes))
    assert hashes == areg.hash


def test_empty_absorbing_regressor():
    areg = AbsorbingRegressor()
    assert areg.regressors.shape == (0, 0)
    assert areg.hash == ()


def test_against_ols(ols_data):
    mod = AbsorbingLS(
        ols_data.y,
        ols_data.x,
        absorb=ols_data.absorb,
        interactions=ols_data.interactions,
        weights=ols_data.weights,
    )
    res = mod.fit()
    absorb = []
    has_dummy = False
    if ols_data.absorb is not None:
        absorb.append(ols_data.absorb.cont.to_numpy())
        if ols_data.absorb.cat.shape[1] > 0:
            dummies = dummy_matrix(ols_data.absorb.cat, precondition=False)[0]
            assert isinstance(dummies, csc_array)
            absorb.append(dummies.toarray())
        has_dummy = ols_data.absorb.cat.shape[1] > 0
    if ols_data.interactions is not None:
        absorb.extend([interact.sparse.toarray() for interact in ols_data.interactions])

    _x = ols_data.x
    if absorb:
        absorb = np.column_stack(absorb)
        if np.any(np.ptp(_x, 0) == 0) and has_dummy:
            if ols_data.weights is None:
                absorb = annihilate(absorb, np.ones((absorb.shape[0], 1)))
            else:
                root_w = np.sqrt(mod.weights.ndarray)
                wabsorb = annihilate(root_w * absorb, root_w)
                absorb = (1.0 / root_w) * wabsorb
        rank = np.linalg.matrix_rank(absorb)
        if rank < absorb.shape[1]:
            # The matrix is symmetric: eigh has real eigenvectors, eig may not
            a, b = np.linalg.eigh(absorb.T @ absorb)
            order = np.argsort(a)[::-1]
            a, b = a[order], b[:, order]
            z = absorb @ b
            absorb = z[:, :rank]
        _x = np.column_stack([_x, absorb])
    ols_mod = _OLS(ols_data.y, _x, weights=ols_data.weights)
    ols_res = ols_mod.fit()

    assert_results_equal(ols_res, res)


def test_cache():
    # Clear the cache to avoid side effects and order dependency
    _VARIABLE_CACHE.clear()
    gen = generate_data(
        2, True, 2, factor_format="pandas", ncont=0, cont_interactions=1
    )
    first = len(_VARIABLE_CACHE)
    mod = AbsorbingLS(
        gen.y, gen.x, absorb=gen.absorb.iloc[:, :1], interactions=gen.interactions
    )
    mod.fit()
    second = len(_VARIABLE_CACHE)
    mod = AbsorbingLS(gen.y, gen.x, absorb=gen.absorb, interactions=gen.interactions)
    mod.fit()
    third = len(_VARIABLE_CACHE)
    assert third - second == 1
    assert second - first == 1
    mod = AbsorbingLS(gen.y, gen.x, absorb=gen.absorb, interactions=gen.interactions)
    mod.fit()
    fourth = len(_VARIABLE_CACHE)
    assert fourth - third == 0
    # Clear the cache to avoid side effects and order dependency
    _VARIABLE_CACHE.clear()


def test_instrments():
    gen = generate_data(
        2, True, 2, factor_format="pandas", ncont=0, cont_interactions=1
    )
    mod = AbsorbingLS(
        gen.y, gen.x, absorb=gen.absorb.iloc[:, :1], interactions=gen.interactions
    )
    assert mod.instruments.shape[1] == 0


def assert_results_equal(
    o_res: OLSResults, a_res: AbsorbingLSResults, k: int | None = None
) -> None:
    if k is None:
        k = a_res.params.shape[0]
    attrs = [v for v in dir(o_res) if not v.startswith("_")]
    callables = ["conf_int"]
    skip = [
        "summary",
        "test_linear_constraint",
        "predict",
        "model",
        "f_statistic",
        "wald_test",
        "method",
        "kappa",
        "fit_method",
    ]
    for attr in attrs:
        if attr in skip:
            continue
        left = getattr(o_res, attr)
        right = getattr(a_res, attr)
        if attr in callables:
            left = left()
            right = right()
        if isinstance(left, np.ndarray):
            raise NotImplementedError
        elif isinstance(left, pd.DataFrame):
            if attr == "conf_int":
                left = left.iloc[:k]
            elif attr == "cov":
                left = left.iloc[:k, :k]
            assert_allclose(left, right, rtol=2e-4, atol=1e-6)
        elif isinstance(left, pd.Series):
            assert_allclose(left.iloc[:k], right.iloc[:k], rtol=1e-5)
        elif isinstance(left, float):
            assert_allclose(left, right, atol=1e-10)
        else:
            assert left == right
    assert isinstance(a_res.summary, Summary)
    assert isinstance(str(a_res.summary), str)
    assert isinstance(a_res.absorbed_effects, pd.DataFrame)
    tol = 1e-4 if (8 * struct.calcsize("P")) < 64 else 1e-8
    assert a_res.absorbed_rsquared <= (a_res.rsquared + tol)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("constant", [False, True])
def test_categorical_interaction_rsquared(weighted, constant):
    rng = np.random.default_rng(220)
    a, b, c = np.indices((3, 4, 5)).reshape(3, -1)
    x = rng.standard_normal(a.size) + b
    y = 10 + 2 * x + 3 * b - 2 * c + rng.standard_normal(a.size)
    cells = pd.DataFrame({"a": a, "c": c}).astype("category")
    exog = np.column_stack([np.ones_like(x), x]) if constant else x[:, None]
    weights = np.linspace(1, 3, a.size) if weighted else None
    res = AbsorbingLS(y, exog, interactions=cells, weights=weights).fit(use_cache=False)

    # All cell dummies together include the intercept, even without one in exog.
    z = np.column_stack([x, np.eye(15)[5 * a + c]])
    w = weights / weights.mean() if weighted else np.ones_like(x)
    root_w = np.sqrt(w)
    params = np.linalg.lstsq(root_w[:, None] * z, root_w * y, rcond=None)[0]
    rss = w @ (y - z @ params) ** 2
    tss = w @ (y - np.average(y, weights=w)) ** 2
    assert res.has_constant
    assert res.df_model == z.shape[1]
    assert_allclose(res.params.iloc[-1], params[0], rtol=1e-12)
    assert_allclose(res.resid_ss, rss, rtol=1e-12)
    assert_allclose(res.total_ss, tss, rtol=1e-12)
    assert_allclose(res.rsquared, 1 - rss / tss, rtol=1e-12)
    adj = 1 - (rss / (y.size - z.shape[1])) / (tss / (y.size - 1))
    assert_allclose(res.rsquared_adj, adj, rtol=1e-12)


@pytest.mark.parametrize("add_effect", [False, True])
def test_interaction_slopes_and_intercept(add_effect):
    rng = np.random.default_rng(1)
    x, slope, error = rng.standard_normal((3, 60))
    y = 5 + x + slope + error
    groups = pd.DataFrame({"g": pd.Categorical(np.arange(y.size) % 3)})
    interactions = [Interaction(cat=groups, cont=slope)]
    if add_effect:
        interactions.append(Interaction(cat=groups))
    res = AbsorbingLS(y, x[:, None], interactions=interactions).fit(use_cache=False)
    # Group-specific slopes alone do not imply an intercept.
    assert res.has_constant == add_effect
    centered = y - y.mean() if add_effect else y
    assert_allclose(res.total_ss, centered @ centered, rtol=1e-12)


def test_categorical_interaction_constant_dependent():
    x = np.arange(20.0)
    groups = pd.DataFrame({"g": pd.Categorical(x % 4)})
    res = AbsorbingLS(np.ones_like(x), x[:, None], interactions=groups).fit(
        use_cache=False
    )
    assert np.isnan(res.rsquared)
    assert np.isnan(res.rsquared_adj)


def test_center_cov_arg():
    gen = generate_data(
        2, True, 2, factor_format="pandas", ncont=0, cont_interactions=1
    )
    mod = AbsorbingLS(gen.y, gen.x, absorb=gen.absorb, interactions=gen.interactions)
    res = mod.fit(center=True)
    assert "center" not in res.cov_config


def test_drop_missing():
    gen = generate_data(
        2, True, 2, factor_format="pandas", ncont=0, cont_interactions=1
    )
    gen.y[::53] = np.nan
    gen.x[::79] = np.nan
    with pytest.warns(MissingValueWarning):
        AbsorbingLS(gen.y, gen.x, absorb=gen.absorb, interactions=gen.interactions)

    gen = generate_data(
        2, True, 2, factor_format="pandas", ncont=0, cont_interactions=1
    )
    for col in gen.absorb:
        gen.absorb[col] = gen.absorb[col].astype("int64").astype("object")
        col_iloc = gen.absorb.columns.get_loc(col)
        gen.absorb.iloc[::91, col_iloc] = np.nan
        gen.absorb[col] = pd.Categorical(gen.absorb[col].to_numpy())
    with pytest.warns(MissingValueWarning):
        AbsorbingLS(gen.y, gen.x, absorb=gen.absorb, interactions=gen.interactions)


def test_drop_absorb(random_gen):
    absorb = random_gen.randint(0, 10, size=1000)
    x = random_gen.standard_normal((1000, 3))
    y = random_gen.standard_normal(1000)
    dfd = {f"x{i}": pd.Series(x[:, i]) for i in range(3)}
    dfd.update({"c": pd.Series(absorb, dtype="category"), "y": pd.Series(y)})
    df = pd.DataFrame(dfd)

    y = df.y
    x = df.iloc[:, :3]
    x = pd.concat([x, pd.get_dummies(df.c).iloc[:, :2]], axis=1)
    mod = AbsorbingLS(y, x, absorb=df[["c"]], drop_absorbed=True)
    with pytest.warns(AbsorbingEffectWarning):
        res = mod.fit()
    assert len(res.params) == 3
    assert all(f"x{i}" in res.params for i in range(3))
    assert isinstance(str(res.summary), str)
    mod = AbsorbingLS(y, x, absorb=df[["c"]])
    with pytest.raises(AbsorbingEffectError):
        mod.fit()
    mod = AbsorbingLS(y, x.iloc[:, -2:], absorb=df[["c"]])
    with pytest.raises(AbsorbingEffectError):
        mod.fit()


def test_fully_absorb(random_gen):
    absorb = random_gen.randint(0, 10, size=1000)
    x = random_gen.standard_normal((1000, 3))
    y = random_gen.standard_normal(1000)
    dfd = {f"x{i}": pd.Series(x[:, i]) for i in range(3)}
    dfd.update({"c": pd.Series(absorb, dtype="category"), "y": pd.Series(y)})
    df = pd.DataFrame(dfd)

    y = df.y
    x = pd.get_dummies(df.c, drop_first=False)
    mod = AbsorbingLS(y, x, absorb=df[["c"]], drop_absorbed=True)
    with pytest.raises(ValueError, match=r"All columns in exog"):
        mod.fit()


@pytest.mark.parametrize("method", ["hdfe", "lsmr"])
@pytest.mark.parametrize("exog_kind", ["none", "empty_df"])
def test_effects_only_drop_absorbed(method, exog_kind):
    rng = np.random.default_rng(0)
    nobs = 100
    y = pd.Series(rng.standard_normal(nobs), name="y")
    absorb = pd.DataFrame({"c": pd.Categorical(rng.integers(0, 5, size=nobs))})
    exog = None if exog_kind == "none" else pd.DataFrame(index=y.index)

    mod_false = AbsorbingLS(y, exog, absorb=absorb, drop_absorbed=False)
    mod_true = AbsorbingLS(y, exog, absorb=absorb, drop_absorbed=True)
    res_false = mod_false.fit(method=method)
    res_true = mod_true.fit(method=method)

    assert_series_equal(res_true.params, res_false.params)
    assert_series_equal(res_true.resids, res_false.resids)
    assert_frame_equal(res_true.fitted_values, res_false.fitted_values)
    assert_frame_equal(res_true.absorbed_effects, res_false.absorbed_effects)
    assert_frame_equal(mod_true.absorbed_exog, mod_false.absorbed_exog)
    assert_frame_equal(mod_true.absorbed_dependent, mod_false.absorbed_dependent)
    assert_allclose(res_true.rsquared, res_false.rsquared)
    assert_allclose(res_true.rsquared_adj, res_false.rsquared_adj)
    assert res_true.df_model == res_false.df_model
    assert res_true.df_resid == res_false.df_resid


def test_effects_only_drop_absorbed_formula_and_no_absorb():
    rng = np.random.default_rng(1)
    nobs = 80
    df = pd.DataFrame(
        {
            "y": rng.standard_normal(nobs),
            "c": pd.Categorical(rng.integers(0, 4, size=nobs)),
        }
    )

    res_formula_false = AbsorbingLS.from_formula(
        "y ~ 0", df, absorb=df[["c"]], drop_absorbed=False
    ).fit()
    res_formula_true = AbsorbingLS.from_formula(
        "y ~ 0", df, absorb=df[["c"]], drop_absorbed=True
    ).fit()
    assert_series_equal(res_formula_true.params, res_formula_false.params)
    assert_series_equal(res_formula_true.resids, res_formula_false.resids)
    assert_allclose(res_formula_true.rsquared, res_formula_false.rsquared)

    res_empty_false = AbsorbingLS(df["y"], None, drop_absorbed=False).fit()
    res_empty_true = AbsorbingLS(df["y"], None, drop_absorbed=True).fit()
    assert_series_equal(res_empty_true.params, res_empty_false.params)
    assert_series_equal(res_empty_true.resids, res_empty_false.resids)
    assert_allclose(res_empty_true.rsquared, res_empty_false.rsquared)


def test_lsmr_options(random_gen):
    absorb = random_gen.randint(0, 10, size=1000)
    x = random_gen.standard_normal((1000, 3))
    y = random_gen.standard_normal(1000)
    dfd = {f"x{i}": pd.Series(x[:, i]) for i in range(3)}
    dfd.update({"c": pd.Series(absorb, dtype="category"), "y": pd.Series(y)})
    df = pd.DataFrame(dfd)

    y = df.y
    x = df.iloc[:, :3]
    mod = AbsorbingLS(y, x, absorb=df[["c"]], drop_absorbed=True)
    with pytest.warns(FutureWarning, match=r"lsmr_options"):
        mod.fit(lsmr_options={})
    with pytest.raises(ValueError, match=r"absorb_options cannot"):
        mod.fit(lsmr_options={}, absorb_options={})


def test_options(random_gen):
    absorb = random_gen.randint(0, 10, size=1000)
    x = random_gen.standard_normal((1000, 3))
    y = random_gen.standard_normal(1000)
    dfd = {f"x{i}": pd.Series(x[:, i]) for i in range(3)}
    dfd.update({"c": pd.Series(absorb, dtype="category"), "y": pd.Series(y)})
    df = pd.DataFrame(dfd)

    y = df.y
    x = df.iloc[:, :3]
    mod = AbsorbingLS(y, x, absorb=df[["c"]], drop_absorbed=True)
    mod.fit(absorb_options={"drop_singletons": False})
    mod.fit(absorb_options={"atol": 1e-7, "btol": 1e-7}, method="lsmr")

    mod = AbsorbingLS(y, x[["x0", "x1"]], absorb=df[["x2", "c"]], drop_absorbed=True)
    with pytest.raises(RuntimeError, match=r"HDFE has been"):
        mod.fit(absorb_options={"atol": 1e-7, "btol": 1e-7}, method="hdfe")


def test_absorb_options_are_not_modified(random_gen):
    absorb = random_gen.randint(0, 10, size=1000)
    x = random_gen.standard_normal((1000, 3))
    y = random_gen.standard_normal(1000)
    dfd = {f"x{i}": pd.Series(x[:, i]) for i in range(3)}
    dfd.update({"c": pd.Series(absorb, dtype="category"), "y": pd.Series(y)})
    df = pd.DataFrame(dfd)

    y = df.y
    x = df.iloc[:, :3]
    # HDFE sets drop_singletons for pyhdfe, which must not change the caller's dict
    options = {"compute_degrees": False}
    AbsorbingLS(y, x, absorb=df[["c"]]).fit(absorb_options=options)
    assert options == {"compute_degrees": False}

    # Otherwise these options could not be used by LSMR, which rejects drop_singletons
    options = {}
    AbsorbingLS(y, x, absorb=df[["c"]]).fit(absorb_options=options)
    mod = AbsorbingLS(y, x, absorb=df[["c"]])
    mod.fit(absorb_options=options, method="lsmr", use_cache=False)
    assert options == {}


def test_lsmr_annihilate_empty():
    gen = np.random.default_rng(0)
    x = csc_array(gen.standard_normal((1000, 2)))
    y = np.empty((1000, 0))
    y_out = lsmr_annihilate(x, y)
    assert y_out.shape == y.shape


@pytest.mark.parametrize(
    "labels", ["both", "cat", "cont", "neither", "cat-only", "cont-only"]
)
def test_interaction_without_labels_pairs_by_position(labels):
    # Only cat or cont is labelled, or one is missing. Missing flags are paired
    # by position and do not depend on the labels
    rng = np.random.default_rng(0)
    nobs = 30
    index = pd.Index([f"r{i}" for i in range(nobs)])
    cat = pd.DataFrame({"g": pd.Categorical(rng.integers(0, 4, nobs))}, index=index)
    cont = pd.DataFrame({"c": rng.standard_normal(nobs)}, index=index)
    cat.iloc[5, 0] = np.nan
    cont.iloc[11, 0] = np.nan
    cats = {"both": cat, "cat": cat, "cont": cat.to_numpy(), "neither": cat.to_numpy()}
    conts = {
        "both": cont,
        "cat": cont.to_numpy(),
        "cont": cont,
        "neither": cont.to_numpy(),
    }
    if labels == "cat-only":
        interaction = Interaction(cat=cat)
        expected = np.zeros(nobs, dtype=bool)
        expected[5] = True
    elif labels == "cont-only":
        interaction = Interaction(cont=cont)
        expected = np.zeros(nobs, dtype=bool)
        expected[11] = True
    else:
        interaction = Interaction(cat=cats[labels], cont=conts[labels])
        expected = np.zeros(nobs, dtype=bool)
        expected[[5, 11]] = True
    isnull = interaction.isnull
    assert isnull.shape == (nobs,)
    assert_array_equal(isnull.to_numpy(), expected)
    interaction.drop(expected)
    assert interaction.cat.shape[0] == interaction.cont.shape[0]


@pytest.mark.parametrize("labels", ["cat", "cont", "cat-only", "cont-only"])
def test_interactions_without_labels(labels):
    # AbsorbingLS pairs a labelled dependent variable with interactions that
    # only partly have labels by position
    rng = np.random.default_rng(1)
    nobs = 60
    index = pd.Index([f"r{i}" for i in range(nobs)])
    y = pd.Series(rng.standard_normal(nobs), index=index)
    x = pd.DataFrame({"x": rng.standard_normal(nobs)}, index=index)
    cat = pd.DataFrame({"g": pd.Categorical(rng.integers(0, 4, nobs))}, index=index)
    cont = pd.DataFrame({"c": rng.standard_normal(nobs)}, index=index)
    interactions = {
        "cat": Interaction(cat=cat.to_numpy(), cont=cont),
        "cont": Interaction(cat=cat, cont=cont.to_numpy()),
        "cat-only": Interaction(cat=cat),
        "cont-only": Interaction(cont=cont),
    }
    mod = AbsorbingLS(y, x, interactions=interactions[labels])
    res = mod.fit()
    raw = AbsorbingLS(
        y.to_numpy(),
        x.to_numpy(),
        interactions=Interaction(
            cat=None if labels == "cont-only" else cat.to_numpy(),
            cont=None if labels == "cat-only" else cont.to_numpy(),
        ),
    ).fit()
    assert_allclose(res.params, raw.params)


@pytest.mark.parametrize("method", ["hdfe", "lsmr"])
def test_zero_column_not_treated_as_constant_with_absorb(method):
    rng = np.random.default_rng(12345)
    nobs = 100
    y = pd.Series(rng.standard_normal(nobs), name="y")
    x1 = rng.standard_normal(nobs)
    x = pd.DataFrame({"zero": np.zeros(nobs), "x1": x1})
    absorb = pd.DataFrame({"c": pd.Categorical(rng.integers(0, 5, size=nobs))})

    mod = AbsorbingLS(y, x, absorb=absorb, drop_absorbed=True)
    with pytest.warns(AbsorbingEffectWarning, match="zero"):
        res = mod.fit(method=method)

    ref = AbsorbingLS(y, x[["x1"]], absorb=absorb).fit(method=method)
    assert list(res.params.index) == ["x1"]
    assert res.df_model == ref.df_model
    assert res.df_resid == ref.df_resid
    assert_series_equal(res.params, ref.params)
    assert_series_equal(res.std_errors, ref.std_errors)
    assert_allclose(res.rsquared, ref.rsquared)
    assert_allclose(res.absorbed_rsquared, ref.absorbed_rsquared)
    assert_allclose(res.f_statistic.stat, ref.f_statistic.stat)


@pytest.mark.parametrize("with_absorb", [True, False])
@pytest.mark.parametrize("const_val", [1.0, 2.5])
def test_zero_column_before_constant(with_absorb, const_val):
    rng = np.random.default_rng(12346)
    nobs = 100
    y = pd.Series(rng.standard_normal(nobs), name="y")
    x = pd.DataFrame(
        {
            "zero": np.zeros(nobs),
            "const": np.full(nobs, const_val),
            "x1": rng.standard_normal(nobs),
        }
    )
    absorb = (
        pd.DataFrame({"c": pd.Categorical(rng.integers(0, 5, size=nobs))})
        if with_absorb
        else None
    )

    mod = AbsorbingLS(y, x, absorb=absorb, drop_absorbed=True)
    with pytest.warns(AbsorbingEffectWarning, match="zero"):
        res = mod.fit()

    ref = AbsorbingLS(y, x[["const", "x1"]], absorb=absorb).fit()
    assert mod.has_constant
    assert list(res.params.index) == ["const", "x1"]
    assert res.df_model == ref.df_model
    assert res.df_resid == ref.df_resid
    assert_series_equal(res.params, ref.params)
    assert_series_equal(res.std_errors, ref.std_errors)
    assert_allclose(res.rsquared, ref.rsquared)
    assert_allclose(res.absorbed_rsquared, ref.absorbed_rsquared)
    assert_allclose(res.f_statistic.stat, ref.f_statistic.stat)


def test_zero_column_without_absorb_has_no_constant():
    rng = np.random.default_rng(12347)
    nobs = 100
    y = pd.Series(rng.standard_normal(nobs) + 2.0, name="y")
    x = pd.DataFrame({"zero": np.zeros(nobs), "x1": rng.standard_normal(nobs)})

    mod = AbsorbingLS(y, x, drop_absorbed=True)
    with pytest.warns(AbsorbingEffectWarning, match="zero"):
        res = mod.fit()

    ref = AbsorbingLS(y, x[["x1"]]).fit()
    assert not mod.has_constant
    assert list(res.params.index) == ["x1"]
    assert_series_equal(res.params, ref.params)
    assert_allclose(res.rsquared, ref.rsquared)
    assert_allclose(res.f_statistic.stat, ref.f_statistic.stat)


@pytest.mark.parametrize("with_absorb", [True, False])
def test_only_zero_column_exog(with_absorb):
    rng = np.random.default_rng(12348)
    nobs = 100
    y = pd.Series(rng.standard_normal(nobs), name="y")
    x = pd.DataFrame({"zero": np.zeros(nobs)})
    absorb = (
        pd.DataFrame({"c": pd.Categorical(rng.integers(0, 5, size=nobs))})
        if with_absorb
        else None
    )

    mod_drop = AbsorbingLS(y, x, absorb=absorb, drop_absorbed=True)
    with pytest.raises(ValueError, match=r"All columns in exog"):
        mod_drop.fit()

    mod_nodrop = AbsorbingLS(y, x, absorb=absorb, drop_absorbed=False)
    with pytest.raises(AbsorbingEffectError):
        mod_nodrop.fit()
