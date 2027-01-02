import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from scipy.linalg import block_diag, hadamard, null_space

from linearmodels.system import IV3SLS, SUR, IVSystemGMM


def _problem(method, *, rank_deficient=False):
    rng = np.random.default_rng(20270101)
    n = 64
    iv = method in ("3sls", "gmm")
    u = rng.standard_normal((n, 2))
    eqs, xs, zs, ys = {}, [], [], []
    for i, k in enumerate((2, 5)):
        controls = rng.standard_normal((n, k - 2))
        e = u[:, i] + 0.35 * u[:, 0] if i else u[:, 0]
        exog = np.column_stack((np.ones(n), controls))
        inst = rng.standard_normal((n, 2))
        x = 1.2 * inst[:, 0] + 0.8 * inst[:, 1] + 0.4 * e
        if rank_deficient and i == 0:
            h = hadamard(n).astype(float)
            x, inst = h[:, 1], h[:, 2:4]
        if not iv:
            x = inst[:, 0]
        X = np.column_stack((exog, x))
        Z = np.column_stack((exog, inst)) if iv else X
        beta = np.r_[1 - 1.5 * i, np.full(k - 2, 0.2), 0.3]
        y = X @ beta + e
        cols = ["const", *[f"c{j}" for j in range(k - 2)]]
        label = ("a", "b")[i]
        if iv:
            eqs[label] = {
                "dependent": y,
                "exog": pd.DataFrame(exog, columns=cols),
                "endog": pd.DataFrame({"x": x}),
                "instruments": pd.DataFrame(inst, columns=["z0", "z1"]),
            }
        else:
            eqs[label] = {
                "dependent": y,
                "exog": pd.DataFrame(X, columns=[*cols, "x"]),
            }
        xs.append(X)
        zs.append(Z)
        ys.append(y)

    sigma = np.array([[1.0, 0.4], [0.4, 1.2]])
    if method == "gmm":
        model = IVSystemGMM(eqs)
        n_moments = sum(z.shape[1] for z in zs)
        weight = np.eye(n_moments) + 0.15 * np.ones((n_moments, n_moments))
        options = {"iter_limit": 1, "initial_weight": weight}
    else:
        cls = IV3SLS if iv else SUR
        model = cls(eqs, sigma=sigma)
        weight = sigma
        options = {"method": "ols" if method == "ols" else "gls"}
    return model, xs, zs, ys, weight, options


def _score_covariance(scores, cov_type):
    n = len(scores)
    if cov_type == "kernel":
        distance = abs(np.arange(n)[:, None] - np.arange(n))
        kernel = np.maximum(1 - distance / 3, 0)
        return scores.T @ kernel @ scores
    if cov_type == "clustered":
        groups = np.arange(n) // 4
        indicator = groups[:, None] == np.unique(groups)
        sums = indicator.T @ scores
        return sums.T @ sums
    return scores.T @ scores


def _reference(xs, zs, ys, weight, method, cov_type, params, r, debiased):
    n = len(ys[0])
    X = block_diag(*xs)
    eps = np.concatenate(ys) - X @ params
    if method == "gmm":
        Z = block_diag(*zs)
        G = Z.T @ X / n
        wg = np.linalg.solve(weight, G)
        a = G.T @ wg
        if cov_type == "unadjusted":
            e = eps.reshape(len(xs), n).T
            centered = e - e.mean(0)
            s = centered.T @ centered / n
            omega = Z.T @ np.kron(s, np.eye(n)) @ Z / n
        else:
            scores = (Z * eps[:, None]).reshape(len(xs), n, -1).sum(0)
            omega = _score_covariance(scores, cov_type) / n
        b = wg.T @ omega @ wg / n
    else:
        h = (
            block_diag(
                *[
                    z @ np.linalg.lstsq(z, x, rcond=None)[0]
                    for x, z in zip(xs, zs, strict=True)
                ]
            )
            if method == "3sls"
            else X
        )
        w = (
            np.eye(len(eps))
            if method == "ols"
            else np.kron(np.linalg.inv(weight), np.eye(n))
        )
        a = h.T @ w @ h
        scores = ((w @ h) * eps[:, None]).reshape(len(xs), n, -1).sum(0)
        b = _score_covariance(scores, cov_type)
    ai = np.linalg.solve(a, np.eye(len(a)))
    unrestricted = ai @ b @ ai.T
    if debiased:
        ks = [x.shape[1] for x in xs]
        d = np.diag(np.repeat(np.sqrt(n / (n - np.array(ks))), ks))
        unrestricted = d @ unrestricted @ d
    # The derivative of the constrained quadratic minimizer with respect to its
    # unrestricted value, obtained here from the Lagrange multiplier formula.
    ar = np.linalg.solve(a, r.T)
    projection = np.eye(len(a)) - ar @ np.linalg.solve(r @ ar, r)
    return projection @ unrestricted @ projection.T


@pytest.mark.parametrize("method", ["ols", "gls", "3sls", "gmm"])
@pytest.mark.parametrize("cov_type", ["robust", "kernel", "clustered"])
@pytest.mark.parametrize("debiased", [False, True])
@pytest.mark.parametrize("affine", [False, True])
def test_restricted_debiased_covariance(method, cov_type, debiased, affine):
    model, xs, zs, ys, weight, options = _problem(method)
    r = np.zeros((1, len(model.param_names)))
    r[0, model.param_names.index("a_x")] = 1
    r[0, model.param_names.index("b_x")] = -0.7 if affine else -1
    q = np.zeros(1)
    if affine:
        r[0, model.param_names.index("b_const")] = 0.25
        q[0] = 0.3 - 0.7 * 0.3 + 0.25 * (-0.5)
    index = ["restriction"]
    model.add_constraints(
        pd.DataFrame(r, columns=model.param_names, index=index),
        pd.Series(q, index=index),
    )
    if cov_type == "kernel":
        options.update(kernel="bartlett", bandwidth=2)
    if cov_type == "clustered":
        options["clusters"] = np.arange(len(ys[0])) // 4
    res = model.fit(cov_type=cov_type, debiased=debiased, **options)
    cov = res.cov.to_numpy()
    expected = _reference(
        xs, zs, ys, weight, method, cov_type, res.params.to_numpy(), r, debiased
    )
    tol = 1e-11 * np.linalg.norm(expected)
    assert_allclose(r @ res.params, q, atol=1e-12, rtol=1e-10)
    assert_allclose(r @ cov, 0, atol=tol, rtol=0)
    assert_allclose(cov @ r.T, 0, atol=tol, rtol=0)
    assert_allclose(r @ cov @ r.T, 0, atol=tol, rtol=0)
    assert_allclose(cov, expected, atol=tol, rtol=1e-9)
    assert_allclose(cov, cov.T, atol=tol, rtol=0)
    assert np.linalg.eigvalsh(cov).min() >= -tol
    if not affine:
        assert_allclose(res.std_errors["a_x"], res.std_errors["b_x"], rtol=1e-10)


@pytest.mark.parametrize("debiased", [False, True])
def test_gmm_unadjusted_restricted_covariance(debiased):
    model, xs, zs, ys, weight, options = _problem("gmm")
    r = np.zeros((1, len(model.param_names)))
    r[0, model.param_names.index("a_x")] = 1
    r[0, model.param_names.index("b_x")] = -1
    model.add_constraints(pd.DataFrame(r, columns=model.param_names))
    res = model.fit(cov_type="unadjusted", debiased=debiased, **options)
    expected = _reference(
        xs, zs, ys, weight, "gmm", "unadjusted", res.params.to_numpy(), r, debiased
    )
    tol = 1e-11 * np.linalg.norm(expected)
    assert_allclose(r @ res.cov, 0, atol=tol, rtol=0)
    assert_allclose(res.cov, expected, atol=tol, rtol=1e-9)


@pytest.mark.parametrize("method", ["ols", "gls", "3sls"])
def test_homoskedastic_restricted_covariance(method):
    model, _, _, _, _, options = _problem(method)
    r = np.zeros((1, len(model.param_names)))
    r[0, model.param_names.index("a_x")] = 1
    r[0, model.param_names.index("b_x")] = -1
    model.add_constraints(pd.DataFrame(r, columns=model.param_names))
    res = model.fit(cov_type="unadjusted", debiased=True, **options)
    assert_allclose(r @ res.cov, 0, atol=1e-11 * np.linalg.norm(res.cov), rtol=0)
    assert_allclose(res.std_errors["a_x"], res.std_errors["b_x"], rtol=1e-10)


@pytest.mark.parametrize("method", ["3sls", "gmm"])
def test_restriction_identifies_unidentified_equation(method):
    model, xs, zs, ys, weight, options = _problem(method, rank_deficient=True)
    # Equation a's endogenous variable is orthogonal to all its instruments.
    # The common-coefficient constraint identifies it through equation b.
    assert_allclose(zs[0].T @ xs[0][:, -1], 0, atol=0, rtol=0)
    r = np.zeros((1, len(model.param_names)))
    r[0, model.param_names.index("a_x")] = 1
    r[0, model.param_names.index("b_x")] = -1
    model.add_constraints(pd.DataFrame(r, columns=model.param_names))
    res = model.fit(cov_type="robust", debiased=True, **options)
    assert np.isfinite(res.cov).all().all()
    assert_allclose(r @ res.cov, 0, atol=1e-11 * np.linalg.norm(res.cov), rtol=0)
    assert_allclose(res.std_errors["a_x"], res.std_errors["b_x"], rtol=1e-10)
    if method == "gmm":
        # Exact rank deficiency in the sample cross product. A generalized
        # inverse is sufficient because the restriction identifies the model.
        X, Z = block_diag(*xs), block_diag(*zs)
        n = len(ys[0])
        G = Z.T @ X / n
        wg = np.linalg.solve(weight, G)
        a = G.T @ wg
        T = null_space(r)
        assert np.linalg.matrix_rank(a) == len(a) - 1
        assert np.linalg.matrix_rank(T.T @ a @ T) == T.shape[1]
        eps = np.concatenate(ys) - X @ res.params.to_numpy()
        moments = (Z * eps[:, None]).reshape(len(xs), n, -1).sum(0)
        b = wg.T @ (moments.T @ moments) @ wg / n**2
        ai = np.linalg.pinv(a, hermitian=True)
        d = np.diag(
            np.repeat(
                np.sqrt(n / (n - np.array([x.shape[1] for x in xs]))),
                [x.shape[1] for x in xs],
            )
        )
        P = T @ np.linalg.solve(T.T @ a @ T, T.T @ a)
        expected = P @ d @ ai @ b @ ai.T @ d @ P.T
        assert_allclose(
            res.cov, expected, atol=1e-11 * np.linalg.norm(expected), rtol=1e-9
        )
