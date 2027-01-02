"""
Tests for the optional ``within`` (within-py) demeaning backend of AbsorbingLS.
"""

import sys
import warnings

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
from pandas.testing import assert_frame_equal, assert_series_equal
import pytest
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from linearmodels.iv.absorbing import AbsorbingLS, Interaction
from linearmodels.panel.utility import AbsorbingEffectError, AbsorbingEffectWarning

try:
    import within

    HAVE_WITHIN = True
except ImportError:
    HAVE_WITHIN = False

requires_within = pytest.mark.skipif(
    not HAVE_WITHIN, reason="within-py is not installed"
)


def _make_panel_data(nobs=300, nfactors=2, weighted=False, seed=0):
    rng = np.random.default_rng(seed)
    x = pd.DataFrame(
        rng.standard_normal((nobs, 3)),
        columns=["x0", "x1", "x2"],
    )
    cats = {}
    y = x["x0"].to_numpy() - 2.0 * x["x1"].to_numpy() + 0.5 * x["x2"].to_numpy()
    for i in range(nfactors):
        ncat = 12 + 5 * i
        codes = rng.integers(0, ncat, size=nobs)
        effects = rng.standard_normal(ncat)
        y = y + effects[codes]
        cats[f"fe{i}"] = pd.Categorical(codes)
    y = pd.Series(y + rng.standard_normal(nobs), name="y")
    absorb = pd.DataFrame(cats)
    weights = pd.Series(rng.chisquare(5, size=nobs) / 5.0) if weighted else None
    return y, x, absorb, weights


def test_within_missing_package_raises_import_error(monkeypatch):
    y, x, absorb, _ = _make_panel_data(nobs=60, nfactors=2)
    monkeypatch.setitem(sys.modules, "within", None)
    mod = AbsorbingLS(y, x, absorb=absorb)
    with pytest.raises(ImportError, match="within-py"):
        mod.fit(method="within")


def test_within_rejects_continuous_absorb():
    y, x, absorb, _ = _make_panel_data(nobs=60, nfactors=1)
    absorb = pd.concat([absorb, x[["x2"]].rename(columns={"x2": "z"})], axis=1)
    mod = AbsorbingLS(y, x[["x0", "x1"]], absorb=absorb)
    with pytest.raises(RuntimeError, match="within has been set"):
        mod.fit(method="within")


def test_within_rejects_interactions():
    y, x, absorb, _ = _make_panel_data(nobs=60, nfactors=1)
    inter = Interaction(absorb[["fe0"]], x[["x2"]])
    mod = AbsorbingLS(y, x[["x0", "x1"]], absorb=absorb, interactions=inter)
    with pytest.raises(RuntimeError, match="within has been set"):
        mod.fit(method="within")


def test_within_rejects_lsmr_options():
    y, x, absorb, _ = _make_panel_data(nobs=60, nfactors=1)
    mod = AbsorbingLS(y, x, absorb=absorb)
    with pytest.raises(ValueError, match='method="within"'):
        mod.fit(method="within", lsmr_options={"atol": 1e-8})


@requires_within
@pytest.mark.parametrize("nfactors", [1, 2, 3])
@pytest.mark.parametrize("const", [False, True])
def test_within_matches_hdfe_unweighted(nfactors, const):
    y, x, absorb, _ = _make_panel_data(nobs=300, nfactors=nfactors, seed=nfactors)
    if const:
        x = x.assign(const=1.0)
    res_within = AbsorbingLS(y, x, absorb=absorb).fit(method="within")
    res_hdfe = AbsorbingLS(y, x, absorb=absorb).fit(method="hdfe")

    assert_allclose(res_within.params, res_hdfe.params, rtol=1e-6, atol=1e-6)
    assert_allclose(res_within.std_errors, res_hdfe.std_errors, rtol=1e-6, atol=1e-6)
    assert_allclose(res_within.resids, res_hdfe.resids, rtol=1e-6, atol=1e-6)
    assert_allclose(res_within.rsquared, res_hdfe.rsquared, rtol=1e-6, atol=1e-6)
    assert_allclose(
        res_within.absorbed_rsquared, res_hdfe.absorbed_rsquared, rtol=1e-6, atol=1e-6
    )
    assert res_within.df_model == res_hdfe.df_model
    assert res_within.df_resid == res_hdfe.df_resid


@requires_within
@pytest.mark.parametrize("nfactors", [1, 2])
@pytest.mark.parametrize("const", [False, True])
def test_within_matches_lsmr_weighted(nfactors, const):
    y, x, absorb, weights = _make_panel_data(
        nobs=300, nfactors=nfactors, weighted=True, seed=10 + nfactors
    )
    if const:
        x = x.assign(const=1.0)
    res_within = AbsorbingLS(y, x, absorb=absorb, weights=weights).fit(method="within")
    res_lsmr = AbsorbingLS(y, x, absorb=absorb, weights=weights).fit(
        method="lsmr", absorb_options={"atol": 1e-12, "btol": 1e-12}
    )

    assert_allclose(res_within.params, res_lsmr.params, rtol=1e-6, atol=1e-6)
    assert_allclose(res_within.std_errors, res_lsmr.std_errors, rtol=1e-6, atol=1e-6)
    assert_allclose(res_within.resids, res_lsmr.resids, rtol=1e-6, atol=1e-6)
    assert_allclose(res_within.rsquared, res_lsmr.rsquared, rtol=1e-6, atol=1e-6)


@requires_within
@pytest.mark.parametrize("method", ["within", "WITHIN", "Within"])
def test_within_case_insensitive_and_refit_cache(method, monkeypatch):
    y, x, absorb, _ = _make_panel_data(nobs=150, nfactors=2, seed=20)
    mod = AbsorbingLS(y, x, absorb=absorb)
    calls = []
    original = AbsorbingLS._first_time_fit

    def spy(self, *args, **kwargs):
        calls.append(args)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(AbsorbingLS, "_first_time_fit", spy)
    r1 = mod.fit(method=method)
    r2 = mod.fit(method="within", cov_type="unadjusted")
    assert len(calls) == 1
    assert_series_equal(r1.params, r2.params)


@requires_within
def test_within_absorb_options():
    y, x, absorb, _ = _make_panel_data(nobs=200, nfactors=2, seed=30)
    ref = AbsorbingLS(y, x, absorb=absorb).fit(method="hdfe")
    res = AbsorbingLS(y, x, absorb=absorb).fit(
        method="within",
        absorb_options={
            "options": within.LsmrOptions(tol=1e-10, maxiter=500),
            "preconditioner": within.PreconditionerConfig.Additive(),
            "threads": 1,
        },
    )
    assert_allclose(res.params, ref.params, rtol=1e-6, atol=1e-6)


@requires_within
@pytest.mark.parametrize(
    "bad_options",
    [
        {"atol": 1e-8},
        {"maxiter": 10},
        {"residualize_method": "map"},
        {"drop_singletons": False},
    ],
)
def test_within_rejects_other_backend_options(bad_options):
    y, x, absorb, _ = _make_panel_data(nobs=100, nfactors=2, seed=31)
    mod = AbsorbingLS(y, x, absorb=absorb)
    with pytest.raises(ValueError, match=r"within\.solve_batch"):
        mod.fit(method="within", absorb_options=bad_options)


@requires_within
def test_within_effects_only_and_drop_absorbed():
    y, x, absorb, _ = _make_panel_data(nobs=120, nfactors=2, seed=40)

    # Effects-only model (exog=None)
    res_within = AbsorbingLS(y, None, absorb=absorb).fit(method="within")
    res_hdfe = AbsorbingLS(y, None, absorb=absorb).fit(method="hdfe")
    assert_series_equal(res_within.params, res_hdfe.params)
    assert_allclose(res_within.resids, res_hdfe.resids, rtol=1e-6, atol=1e-6)
    assert_allclose(res_within.rsquared, res_hdfe.rsquared, rtol=1e-6, atol=1e-6)

    # Absorbed exog column
    collinear = pd.get_dummies(absorb["fe0"], dtype=float).iloc[:, :1]
    x_with_fe = pd.concat([x, collinear], axis=1)
    with pytest.raises(AbsorbingEffectError):
        AbsorbingLS(y, x_with_fe, absorb=absorb).fit(method="within")
    with pytest.warns(AbsorbingEffectWarning):
        res_drop = AbsorbingLS(y, x_with_fe, absorb=absorb, drop_absorbed=True).fit(
            method="within"
        )
    assert list(res_drop.params.index) == ["x0", "x1", "x2"]


@requires_within
def test_within_no_absorb():
    y, x, _, _ = _make_panel_data(nobs=80, nfactors=1, seed=50)
    res_within = AbsorbingLS(y, x).fit(method="within")
    res_hdfe = AbsorbingLS(y, x).fit(method="hdfe")
    assert_series_equal(res_within.params, res_hdfe.params)
    assert_frame_equal(res_within.fitted_values, res_hdfe.fitted_values)


@requires_within
def test_within_poorly_connected_panel():
    # Worker-firm panel with low mobility (chain-like bipartite graph)
    rng = np.random.default_rng(714)
    n_firms = 40
    n_workers = 200
    rows = []
    for w in range(n_workers):
        firm0 = w % n_firms
        # Most workers stay at one firm; a small fraction move to an adjacent firm
        firm1 = (firm0 + 1) % n_firms if w % 10 == 0 else firm0
        rows.append((w, firm0))
        rows.append((w, firm1))
        rows.append((w, firm1))
    fe_arr = np.array(rows)
    nobs = len(fe_arr)
    absorb = pd.DataFrame(
        {
            "worker": pd.Categorical(fe_arr[:, 0]),
            "firm": pd.Categorical(fe_arr[:, 1]),
        }
    )
    x = pd.DataFrame(rng.standard_normal((nobs, 2)), columns=["x0", "x1"])
    worker_eff = rng.standard_normal(n_workers)
    firm_eff = rng.standard_normal(n_firms)
    y = pd.Series(
        1.5 * x["x0"]
        - 0.75 * x["x1"]
        + worker_eff[fe_arr[:, 0]]
        + firm_eff[fe_arr[:, 1]]
        + rng.standard_normal(nobs),
        name="y",
    )

    res_within = AbsorbingLS(y, x, absorb=absorb).fit(method="within")
    res_hdfe = AbsorbingLS(y, x, absorb=absorb).fit(method="hdfe")
    assert_allclose(res_within.params, res_hdfe.params, rtol=1e-6, atol=1e-6)
    assert_allclose(res_within.std_errors, res_hdfe.std_errors, rtol=1e-6, atol=1e-6)


class _Result:
    def __init__(self, demeaned, converged):
        self.demeaned = demeaned
        self.converged = converged


def _group_demean(design, y, weights):
    """Exact within transformation of a single factor, as within demeans"""
    codes = np.asarray(design)[:, 0]
    w = np.ones(y.shape[0]) if weights is None else np.asarray(weights)
    y = np.asarray(y, dtype=float)
    out = np.empty_like(y)
    for code in np.unique(codes):
        sel = codes == code
        out[sel] = y[sel] - (w[sel] @ y[sel]) / w[sel].sum()
    return out


def _fake_within(api, converged=None):
    """A module with the API of within-py before 0.6 ("batch") or from 0.6"""
    module = type(sys)("within")
    module.calls = []

    def _converged(ncol):
        flags = [True] * ncol if converged is None else list(converged)
        return flags if api == "batch" else np.array(flags)

    if api == "batch":

        def solve_batch(
            design, Y, weights=None, options=None, preconditioner=None, threads=None
        ):
            module.calls.append(("solve_batch", Y.shape))
            return _Result(_group_demean(design, Y, weights), _converged(Y.shape[1]))

        def solve(
            design, y, weights=None, options=None, preconditioner=None, threads=None
        ):
            raise AssertionError("solve takes one column before within-py 0.6")

        module.solve_batch = solve_batch
    else:

        def solve(
            design,
            y,
            weights=None,
            options=None,
            preconditioner=None,
            threads=None,
            *,
            start=None,
            control=None,
        ):
            module.calls.append(("solve", y.shape))
            return _Result(_group_demean(design, y, weights), _converged(y.shape[1]))

    module.solve = solve
    return module


@pytest.mark.parametrize("api", ["batch", "solve"])
@pytest.mark.parametrize("weighted", [False, True])
def test_within_supports_both_apis(monkeypatch, api, weighted):
    y, x, absorb, weights = _make_panel_data(
        nobs=200, nfactors=1, weighted=weighted, seed=60
    )
    fake = _fake_within(api)
    monkeypatch.setitem(sys.modules, "within", fake)
    res = AbsorbingLS(y, x, absorb=absorb, weights=weights).fit(method="within")
    name = "solve_batch" if api == "batch" else "solve"
    assert fake.calls == [(name, (200, 4))]
    expected = AbsorbingLS(y, x, absorb=absorb, weights=weights).fit(
        method="lsmr", absorb_options={"atol": 1e-12, "btol": 1e-12}
    )
    assert_allclose(res.params, expected.params, rtol=1e-8, atol=1e-10)
    assert_allclose(res.std_errors, expected.std_errors, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("api", ["batch", "solve"])
def test_within_checks_the_options_of_the_function_used(monkeypatch, api):
    y, x, absorb, _ = _make_panel_data(nobs=100, nfactors=1, seed=61)
    monkeypatch.setitem(sys.modules, "within", _fake_within(api))
    name = "within.solve_batch" if api == "batch" else "within.solve"
    with pytest.raises(ValueError, match=rf"that {name} does not have"):
        AbsorbingLS(y, x, absorb=absorb).fit(
            method="within", absorb_options={"atol": 1e-8}
        )
    # threads is an option of both
    AbsorbingLS(y, x, absorb=absorb).fit(method="within", absorb_options={"threads": 1})


@pytest.mark.parametrize("api", ["batch", "solve"])
def test_within_warns_if_not_converged(monkeypatch, api):
    y, x, absorb, _ = _make_panel_data(nobs=100, nfactors=1, seed=62)
    fake = _fake_within(api, converged=[True, False, True, False])
    monkeypatch.setitem(sys.modules, "within", fake)
    name = "within.solve_batch" if api == "batch" else "within.solve"
    match = rf'method="within", and {name} did not converge for x0, x2\.'
    with pytest.warns(ConvergenceWarning, match=match):
        AbsorbingLS(y, x, absorb=absorb).fit(method="within")


def test_within_does_not_warn_if_converged(monkeypatch):
    y, x, absorb, _ = _make_panel_data(nobs=100, nfactors=1, seed=63)
    monkeypatch.setitem(sys.modules, "within", _fake_within("solve"))
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        AbsorbingLS(y, x, absorb=absorb).fit(method="within")


@requires_within
def test_within_warns_if_not_converged_installed():
    y, x, absorb, _ = _make_panel_data(nobs=600, nfactors=3, seed=64)
    options = {"options": within.LsmrOptions(tol=1e-14, maxiter=1)}
    with pytest.warns(ConvergenceWarning, match="did not converge for y"):
        AbsorbingLS(y, x, absorb=absorb).fit(method="within", absorb_options=options)
