import numpy as np
from numpy.linalg import lstsq
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from scipy import stats

from linearmodels.asset_pricing.covariance import ShankenCovariance
from linearmodels.asset_pricing.model import (
    LinearFactorModel,
    LinearFactorModelGMM,
    TradedFactorModel,
)
from linearmodels.shared.exceptions import UnknownOptionError
from linearmodels.tests.asset_pricing._utility import (
    generate_data,
    get_all,
    textbook_j_stat,
)


@pytest.fixture(params=["numpy", "pandas"])
def data(request):
    return generate_data(nportfolio=10, output=request.param)


def _reference_shanken(mod: LinearFactorModel, debiased: bool):
    f = mod.factors.ndarray
    p = mod.portfolios.ndarray
    nobs, nf = f.shape
    nport = p.shape[1]
    nrf = int(mod._risk_free)
    fc = np.c_[np.ones((nobs, 1)), f]
    b = lstsq(fc, p, rcond=None)[0]
    eps = p - fc @ b
    beta = b[1:].T
    bc = np.c_[np.ones((nport, 1)), beta] if mod._risk_free else beta
    w = mod._sigma_inv
    lam = lstsq(mod._sigma_m12 @ bc, mod._sigma_m12 @ p.mean(0)[:, None], rcond=None)[0]
    alphas = p.mean(0)[:, None] - bc @ lam
    lam_f = lam[1:] if mod._risk_free else lam

    sigma_eps = eps.T @ eps / nobs
    fe = f - f.mean(0)
    sigma_f = fe.T @ fe / nobs
    sigma_f_inv = np.linalg.inv(sigma_f)
    c = float((lam_f.T @ sigma_f_inv @ lam_f).squeeze())

    a = np.linalg.solve(bc.T @ w @ bc, bc.T @ w)
    m = np.eye(nport) - bc @ a
    sigma_f_pad = np.zeros((nf + nrf, nf + nrf))
    sigma_f_pad[nrf:, nrf:] = sigma_f

    scale = 1.0 / (nobs - int(debiased) * (nf + 1))
    rp_cov = scale * ((1.0 + c) * (a @ sigma_eps @ a.T) + sigma_f_pad)
    alpha_cov = scale * (1.0 + c) * (m @ sigma_eps @ m.T)
    beta_cov = scale * np.kron(sigma_eps, sigma_f_inv)
    return {
        "betas": beta,
        "bc": bc,
        "lam": lam,
        "alphas": alphas,
        "c": c,
        "rp_cov": rp_cov,
        "alpha_cov": alpha_cov,
        "beta_cov": beta_cov,
        "w": w,
        "scale": scale,
        "sigma_eps": sigma_eps,
        "sigma_f": sigma_f,
        "fc": fc,
    }


@pytest.mark.parametrize("risk_free", [False, True])
@pytest.mark.parametrize("use_gls", [False, True])
@pytest.mark.parametrize("debiased", [False, True])
def test_shanken_covariance_exact(data, risk_free, use_gls, debiased):
    p_arr = np.asarray(data.portfolios)
    sigma = np.cov(p_arr.T) if use_gls else None
    mod = LinearFactorModel(
        data.portfolios, data.factors, risk_free=risk_free, sigma=sigma
    )
    res = mod.fit(cov_type="shanken", debiased=debiased)
    ref = _reference_shanken(mod, debiased=debiased)

    nport = p_arr.shape[1]
    nf = mod.factors.shape[1]
    nrf = int(risk_free)
    nload = nport * (nf + 1)

    assert res.cov_estimator == "ShankenCovariance"
    assert isinstance(res._cov_est, ShankenCovariance)
    assert_allclose(res._cov_est.shanken_factor, 1.0 + ref["c"])

    # Point estimates are identical to robust
    res_robust = mod.fit(cov_type="robust", debiased=debiased)
    assert_allclose(res.betas, res_robust.betas)
    assert_allclose(res.risk_premia, res_robust.risk_premia)
    assert_allclose(res.alphas, res_robust.alphas)

    # Risk premia covariance matches Shanken (1992) Theorem 1
    cov = res.cov.values
    assert_allclose(cov, cov.T, atol=1e-16)
    assert_allclose(cov[nload:, nload:], ref["rp_cov"])
    assert_allclose(res.risk_premia_se.values**2, np.diag(ref["rp_cov"]))

    # Alpha covariance matches Shanken (1992) Theorem 1
    alpha_idx = np.arange(0, nload, nf + 1)
    beta_idx = np.setdiff1d(np.arange(nload), alpha_idx)
    assert_allclose(cov[np.ix_(alpha_idx, alpha_idx)], ref["alpha_cov"])
    assert_allclose(res.std_errors["alpha"].values ** 2, np.diag(ref["alpha_cov"]))

    # Beta covariance matches homoskedastic SUR covariance
    assert_allclose(cov[np.ix_(beta_idx, beta_idx)], ref["beta_cov"])

    # Full covariance matches 3-step homoskedastic GMM sandwich under H0 (alpha = 0)
    g0 = mod._jacobian(ref["bc"], ref["lam"], np.zeros((nport, 1)))
    fpf = ref["fc"].T @ ref["fc"] / mod.factors.shape[0]
    fbar_c = ref["fc"].mean(0)[:, None]
    s11 = np.kron(ref["sigma_eps"], fpf)
    s13 = np.kron(ref["sigma_eps"], fbar_c)
    s12 = s13 @ ref["w"] @ ref["bc"]
    s33 = ref["betas"] @ ref["sigma_f"] @ ref["betas"].T + ref["sigma_eps"]
    s23 = ref["bc"].T @ ref["w"] @ s33
    s22 = s23 @ ref["w"] @ ref["bc"]
    s_homosk = np.block([[s11, s12, s13], [s12.T, s22, s23], [s13.T, s23.T, s33]])
    g0_inv = np.linalg.inv(g0)
    vcv_gmm = ref["scale"] * (g0_inv @ s_homosk @ g0_inv.T)
    _, _, _, _, s1, s2, s3 = mod._boundaries()
    order = np.reshape(np.arange(s1), (nport, nf + 1))
    order[:, 0] = np.arange(s2, s3)
    order = np.r_[order.ravel(), s1:s2]
    vcv_gmm = vcv_gmm[order][:, order]
    vcv_gmm = (vcv_gmm + vcv_gmm.T) / 2
    assert_allclose(cov, vcv_gmm, atol=1e-13)

    # J-statistic uses Shanken-corrected alpha covariance
    jstat = textbook_j_stat(ref["alphas"], ref["alpha_cov"], ref["w"] @ ref["bc"])
    assert_allclose(res.j_statistic.stat, jstat)
    assert_allclose(res.j_statistic.pval, stats.chi2(nport - nf - nrf).sf(jstat))

    # Positive semi-definite
    eigs = np.linalg.eigvalsh(cov)
    assert eigs.min() >= -1e-12 * eigs.max()

    get_all(res)


def test_shanken_case_insensitive_and_cov_config(data):
    mod = LinearFactorModel(data.portfolios, data.factors)
    res_lower = mod.fit(cov_type="shanken")
    res_mixed = mod.fit(cov_type="Shanken")
    assert_allclose(res_lower.cov, res_mixed.cov)

    with pytest.raises(ValueError, match=r"bandwidth"):
        mod.fit(cov_type="shanken", bandwidth=5)


def test_shanken_factor_scale_invariance():
    rng = np.random.default_rng(2026)
    nobs, nport, nf = 300, 8, 3
    f = rng.standard_normal((nobs, nf)) + np.array([0.04, -0.02, 0.03])
    beta = rng.standard_normal((nport, nf))
    p = f @ beta.T + rng.standard_normal((nobs, nport)) * 0.2

    scales = np.array([1e-5, 1.0, 1e5])
    res_unit = LinearFactorModel(p, f, risk_free=True).fit(cov_type="shanken")
    res_scaled = LinearFactorModel(p, f * scales, risk_free=True).fit(
        cov_type="shanken"
    )

    assert_allclose(res_scaled.alphas, res_unit.alphas, rtol=1e-10, atol=1e-12)
    assert_allclose(
        res_scaled.std_errors["alpha"],
        res_unit.std_errors["alpha"],
        rtol=1e-10,
        atol=1e-12,
    )
    assert_allclose(res_scaled.j_statistic.stat, res_unit.j_statistic.stat, rtol=1e-10)
    assert_allclose(
        res_scaled._cov_est.shanken_factor,
        res_unit._cov_est.shanken_factor,
        rtol=1e-10,
    )
    assert_allclose(
        res_scaled.risk_premia_tstats,
        res_unit.risk_premia_tstats,
        rtol=1e-10,
    )


def test_shanken_saturated_model():
    rng = np.random.default_rng(7)
    nobs, nf = 100, 3
    f = rng.standard_normal((nobs, nf))
    p = f @ rng.standard_normal((nf, nf)) + rng.standard_normal((nobs, nf)) * 0.2
    res = LinearFactorModel(p, f).fit(cov_type="shanken")
    assert_allclose(res.alphas, 0.0, atol=1e-14)
    assert_allclose(res.std_errors["alpha"], 0.0, atol=1e-14)
    assert res.tstats["alpha"].isna().all()
    assert res.j_statistic.stat == 0.0
    assert res.j_statistic.df == 0


def test_shanken_rejected_by_other_models(data):
    with pytest.raises(UnknownOptionError):
        TradedFactorModel(data.portfolios, data.factors).fit(cov_type="shanken")
    with pytest.raises(UnknownOptionError):
        LinearFactorModelGMM(data.portfolios, data.factors).fit(cov_type="shanken")


def test_shanken_matches_robust_asymptotically():
    rng = np.random.default_rng(999)
    nobs, nport, nf = 20000, 6, 2
    f = rng.standard_normal((nobs, nf)) + np.array([0.3, -0.2])
    true_beta = rng.standard_normal((nport, nf))
    true_lam = np.array([0.35, -0.25])
    eps = rng.standard_normal((nobs, nport)) * 0.5
    p = (f - f.mean(0)) @ true_beta.T + (true_beta @ true_lam)[None, :] + eps

    mod = LinearFactorModel(pd.DataFrame(p), pd.DataFrame(f))
    res_shanken = mod.fit(cov_type="shanken", debiased=False)
    res_robust = mod.fit(cov_type="robust", debiased=False)
    assert_allclose(res_shanken.risk_premia_se, res_robust.risk_premia_se, rtol=0.05)
    assert_allclose(res_shanken.std_errors, res_robust.std_errors, rtol=0.05)
