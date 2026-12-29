import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from pandas import DataFrame, Series
from pandas.testing import assert_frame_equal, assert_series_equal
import pytest
from scipy.special import ndtri

from linearmodels.iv import IV2SLS, IVJIVE, IVLIML
from linearmodels.iv._tf import _LEVELS, _tf_critical_value
from linearmodels.shared.exceptions import MissingValueWarning


@pytest.fixture
def data():
    rng = np.random.default_rng(98765)
    n = 200
    raw = np.column_stack([np.ones(n), rng.standard_normal((n, 4))])
    q, _ = np.linalg.qr(raw)
    w, z, v, e = q[:, :2], q[:, 2], q[:, 3], q[:, 4]
    z, v, e = (a * np.sqrt(n) for a in (z, v, e))
    x = np.sqrt(10 / n) * z + v
    u = 0.4 * np.sqrt(10) * (0.8 * v + 0.6 * e)
    y = x + w @ np.array([0.5, 2.0]) + u
    return y, w, x, z


@pytest.mark.parametrize(
    ("f_stat", "printed"),
    [(4, 18.656), (4.008, 18.236), (9.835, 3.463), (10.253, 3.385), (24.605, 2.461)],
)
def test_published_rounding_bounds(f_stat, printed):
    # Table 3a rounds both F and the critical value upward to three decimals.
    assert _tf_critical_value(f_stat) <= printed + 0.0001
    assert _tf_critical_value(f_stat - 0.001) >= printed - 0.0011


@pytest.mark.parametrize(
    ("f_stat", "printed"),
    [(6.92, 31.454), (7.757, 15.481), (11.235, 7.619), (37.56, 3.75), (252.342, 2.726)],
)
def test_published_rounding_bounds_99(f_stat, printed):
    # Table 3b uses the same upward rounding as Table 3a.
    assert _tf_critical_value(f_stat, 0.99) <= printed + 0.0001
    assert _tf_critical_value(f_stat - 0.001, 0.99) >= printed - 0.0011


@pytest.mark.parametrize("level", [level for level in _LEVELS if level <= 0.95])
def test_plateau_is_normal_critical_value(level):
    alpha, plateau = _LEVELS[level]
    normal = -ndtri(alpha / 2)
    assert_allclose(_tf_critical_value(plateau, level), normal, rtol=1e-9)
    assert_allclose(_tf_critical_value(1e9, level), normal, rtol=1e-9)
    assert _tf_critical_value(0.99 * plateau, level) > normal * (1 + 1e-6)


@pytest.mark.parametrize(
    ("level", "critical"),
    [
        (0.96, 2.062242),  # Numerical cutoff at F = 134.2838673
        # Independent Appendix B.3 values at the Property (C) cutoff.
        (0.97, 2.203487),
        (0.975, 2.296241),
        (0.98, 2.406117),
        (0.99, 2.725486),
        (0.995, 3.017772),
        (0.998, 3.371976),
        (0.999, 3.620432),
        (0.9995, 3.855092),
        (0.9999, 4.357099),
    ],
)
def test_plateau_critical_values(level, critical):
    assert_allclose(_tf_critical_value(1e9, level), critical, rtol=1e-6)


@pytest.mark.parametrize(
    ("f_stat", "level", "expected"),
    [
        # Values from the tables of tf-inference 0.1.0 (Appendix B.3 with the
        # same plateau), which agree with this construction to about 3e-8.
        (3.9, 0.95, 30.92820746),
        (10, 0.95, 3.43035370),
        (1e12, 0.95, 1.95996398),
        (10, 0.9, 2.15574943),
        (20, 0.9, 1.79630886),
        (1e12, 0.9, 1.64485363),
        (10, 0.99, 8.85766022),
        (50, 0.99, 3.46696197),
        (1e12, 0.99, 2.72548606),
    ],
)
def test_numerical_values(f_stat, level, expected):
    assert_allclose(_tf_critical_value(f_stat, level), expected, rtol=1e-7)


@pytest.mark.parametrize("level", [0.75, 0.9, 0.95, 0.99, 0.9999])
def test_exact_boundary(level):
    alpha, _ = _LEVELS[level]
    q = float(ndtri(alpha / 2) ** 2)
    for f_stat in [0, np.nextafter(q, 0), q]:
        assert _tf_critical_value(f_stat, level) == np.inf
    f_stat = np.nextafter(q, np.inf)
    critical = _tf_critical_value(f_stat, level)
    assert np.isfinite(critical)
    assert_allclose(critical**2 * (f_stat - q), q**3, rtol=1e-12)


@pytest.mark.parametrize("f_stat", [-1, -np.inf, np.inf, np.nan])
def test_invalid_f(f_stat):
    with pytest.raises(ValueError, match="finite and nonnegative"):
        _tf_critical_value(f_stat)


def test_monotonicity_and_plateau():
    q = float(ndtri(0.025) ** 2)
    f = q + np.geomspace(1e-12, 1e6, 1001)
    critical = np.array([_tf_critical_value(x) for x in f])
    assert np.all(np.diff(critical) <= 0)
    assert np.all(critical >= -ndtri(0.025) - 1e-14)


@pytest.mark.parametrize(
    ("level", "critical"), [(0.95, 3.43035370), (0.99, 8.85766022)]
)
def test_hand_calculated_interval(data, level, critical):
    y, w, x, z = data
    res = IV2SLS(y, w, x, z).fit(cov_type="unadjusted")
    # Orthogonal construction: first-stage F=10, beta=1, and IV SE=0.4.
    assert_allclose(res.params.iloc[-1], 1, atol=1e-13)
    assert_allclose(res.std_errors.iloc[-1], 0.4, rtol=1e-13)
    assert_allclose(
        res.tf_conf_int(level).iloc[0], [1 - 0.4 * critical, 1 + 0.4 * critical]
    )
    assert res.conf_int().iloc[-1, 0] > 0
    assert res.tf_conf_int().iloc[0, 0] < 0


@pytest.mark.parametrize("level", list(_LEVELS))
def test_supported_levels(data, level):
    y, w, x, z = data
    result = IV2SLS(y, w, x, z).fit(cov_type="unadjusted")
    critical = _tf_critical_value(10, level)
    assert_allclose(
        result.tf_conf_int(level).iloc[0],
        [1 - 0.4 * critical, 1 + 0.4 * critical],
        rtol=1e-12,
    )
    assert np.isfinite(_tf_critical_value(20, level))


def test_fit_below_old_cutoff_is_finite(data):
    y, w, x, z = data
    x = x + (np.sqrt(3.9 / len(y)) - np.sqrt(10 / len(y))) * z
    result = IV2SLS(y, w, x, z).fit(cov_type="unadjusted")
    first_t = result.first_stage.individual["endog"].tstats.iloc[-1]
    assert_allclose(first_t**2, 3.9)
    interval = result.tf_conf_int().iloc[0]
    assert np.isfinite(interval).all()
    width = (interval.iloc[1] - interval.iloc[0]) / 2
    assert_allclose(width / result.std_errors.iloc[-1], 30.92820746, rtol=1e-9)


@pytest.mark.parametrize("level", [0, 1, -1, 0.74999, 0.963, np.nan, np.inf])
def test_invalid_level(data, level):
    y, w, x, z = data
    with pytest.raises(ValueError, match="level must be one of"):
        IV2SLS(y, w, x, z).fit().tf_conf_int(level)


@pytest.mark.parametrize(
    "cov_type",
    [
        "unadjusted",
        "robust",
        "homoskedastic",
        "heteroskedastic",
    ],
)
@pytest.mark.parametrize("controls", [True, False])
def test_independent_covariance_calculation(data, cov_type, controls):
    y, w, x, z = data
    if not controls:
        w = np.empty((len(y), 0))
    res = IV2SLS(y, w, x, z).fit(cov_type=cov_type)
    design = np.column_stack([w, z])
    inverse = np.linalg.inv(design.T @ design)
    first = inverse @ design.T @ x
    v = x - design @ first
    z_resid = z - w @ np.linalg.lstsq(w, z, rcond=None)[0]
    beta = z_resid @ y / (z_resid @ x)
    u0 = y - beta * x
    u = u0 - w @ np.linalg.lstsq(w, u0, rcond=None)[0]
    if cov_type in ("unadjusted", "homoskedastic"):
        first_var = (v @ v / len(v)) * inverse[-1, -1]
        variance = (u @ u / len(u)) * (z_resid @ z_resid) / (z_resid @ x) ** 2
    else:
        scores = design * v[:, None]
        first_var = (inverse @ scores.T @ scores @ inverse)[-1, -1]
        variance = ((z_resid * u) @ (z_resid * u)) / (z_resid @ x) ** 2
    f_stat = first[-1] ** 2 / first_var
    expected = beta + np.array([-1, 1]) * np.sqrt(variance) * _tf_critical_value(f_stat)
    assert_allclose(res.tf_conf_int().iloc[0], expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("cov_type", ["clustered", "two-way", "kernel"])
def test_dependent_errors(data, cov_type):
    y, w, x, z = data
    n = len(y)
    if cov_type == "clustered":
        clusters = np.arange(n) % 20
        weights = (clusters[:, None] == clusters[None, :]).astype(float)
        config = {"clusters": clusters}
    elif cov_type == "two-way":
        cov_type = "clustered"
        clusters = np.column_stack([np.arange(n) % 20, np.arange(n) // 8])
        same = clusters[:, None] == clusters[None, :]
        # A pair of observations counts once if it shares either cluster
        weights = same.any(axis=2).astype(float)
        config = {"clusters": clusters}
    else:
        # Bartlett with bandwidth 2 weights lag one by 2/3 and lag two by 1/3.
        lag = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
        weights = np.maximum(1 - lag / 3, 0)
        config = {"kernel": "bartlett", "bandwidth": 2}
    res = IV2SLS(y, w, x, z).fit(cov_type=cov_type, **config)

    # Partial out controls and directly weight every pair of score contributions.
    residualize = np.eye(n) - w @ np.linalg.pinv(w)
    yr, xr, zr = (residualize @ np.column_stack([y, x, z])).T
    first = zr @ xr / (zr @ zr)
    first_scores = zr * (xr - first * zr)
    first_var = (first_scores @ weights @ first_scores) / (zr @ zr) ** 2
    f_stat = first**2 / first_var
    beta = zr @ yr / (zr @ xr)
    scores = zr * (yr - beta * xr)
    variance = (scores @ weights @ scores) / (zr @ xr) ** 2
    critical = _tf_critical_value(f_stat)
    assert np.isfinite(critical)
    expected = beta + np.array([-1, 1]) * np.sqrt(variance) * critical
    assert_allclose(res.tf_conf_int().iloc[0], expected, rtol=1e-12, atol=1e-12)


def test_negative_two_way_variance():
    # Two-way clustered variances can be negative in small samples
    def interval(seed, **config):
        rng = np.random.default_rng(seed)
        clusters = np.column_stack([np.arange(48) // 6, np.arange(48) % 6])
        z, w, v, e = rng.standard_normal((4, 48))
        x = 0.8 * z + v
        y = x + 0.5 * v + e
        res = IV2SLS(y, np.column_stack([np.ones(48), w]), x, z).fit(
            cov_type="clustered", clusters=clusters, **config
        )
        return res.tf_conf_int()

    # The variance of the coefficient is negative, as in conf_int
    with pytest.warns(RuntimeWarning):
        assert np.isnan(interval(5).to_numpy()).all()
    # The first-stage variance of the instrument is negative
    match = "first-stage variance"
    with pytest.warns(RuntimeWarning), pytest.raises(ValueError, match=match):
        interval(8)
    with pytest.warns(RuntimeWarning), pytest.raises(ValueError, match=match):
        interval(8, fix_psd=True)
    # The first-stage variance of w is negative, but not that of the instrument
    with pytest.warns(RuntimeWarning):
        assert np.isfinite(interval(54).to_numpy()).all()
    with pytest.warns(RuntimeWarning):
        assert np.isfinite(interval(54, fix_psd=True).to_numpy()).all()


def test_formula_labels_and_retained_sample(data):
    y, w, x, z = data
    frame = DataFrame({"y": y, "w": w[:, 1], "x": x, "z": z})
    frame.index = np.arange(len(frame)) * 3
    frame = frame.iloc[::2]
    res = IV2SLS.from_formula("y ~ 1 + w + [x ~ z]", frame).fit()
    array_res = IV2SLS(
        frame.y, np.column_stack([np.ones(len(frame)), frame.w]), frame.x, frame.z
    ).fit()
    assert_frame_equal(res.tf_conf_int(), array_res.tf_conf_int())
    assert list(res.tf_conf_int().index) == ["x"]
    assert list(res.tf_conf_int().columns) == ["lower", "upper"]


def test_duplicate_control_and_endogenous_labels(data):
    y, w, x, z = data
    expected = IV2SLS(y, w, DataFrame({"x": x}), z).fit().tf_conf_int()
    controls = DataFrame(w, columns=["x", "w"])
    res = IV2SLS(y, controls, DataFrame({"x": x}), z).fit()
    assert_frame_equal(res.tf_conf_int(), expected)


@pytest.mark.parametrize("label", [7, ("endogenous", "x")])
def test_nonstring_endogenous_label(data, label):
    y, w, x, z = data
    expected = IV2SLS(y, w, x, z).fit().tf_conf_int()
    actual = IV2SLS(y, w, Series(x, name=label), z).fit().tf_conf_int()
    assert_allclose(actual, expected)
    assert list(actual.index) == [label]


@pytest.mark.parametrize("instrument_scale", [-1000, -1, 1e-6, 1e6])
def test_instrument_scale_and_sign(data, instrument_scale):
    y, w, x, z = data
    expected = IV2SLS(y, w, x, z).fit().tf_conf_int()
    actual = IV2SLS(y, w, x, z * instrument_scale).fit().tf_conf_int()
    assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize(
    ("outcome_scale", "endog_scale"), [(2, 1), (-2, 1), (1, -3), (1e-4, 1e4)]
)
def test_coefficient_scale(data, outcome_scale, endog_scale):
    y, w, x, z = data
    expected = IV2SLS(y, w, x, z).fit().tf_conf_int().to_numpy()
    expected = np.sort(expected * outcome_scale / endog_scale, axis=1)
    actual = IV2SLS(y * outcome_scale, w, x * endog_scale, z).fit().tf_conf_int()
    assert_allclose(actual, expected, rtol=1e-8, atol=1e-12)


def test_row_permutation_and_no_mutation(data):
    y, w, x, z = data
    res = IV2SLS(y, w, x, z).fit()
    params, se, pvalues, conventional = (
        res.params.copy(),
        res.std_errors.copy(),
        res.pvalues.copy(),
        res.conf_int().copy(),
    )
    expected = res.tf_conf_int()
    actual = IV2SLS(y[::-1], w[::-1], x[::-1], z[::-1]).fit().tf_conf_int()
    assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    assert_series_equal(res.params, params)
    assert_series_equal(res.std_errors, se)
    assert_series_equal(res.pvalues, pvalues)
    assert_frame_equal(res.conf_int(), conventional)


def test_weak_first_stage(data):
    y, w, x, z = data
    weak_x = x - (np.sqrt(10 / len(y)) - 0.01) * z
    res = IV2SLS(y, w, weak_x, z).fit(cov_type="unadjusted")
    assert_array_equal(res.tf_conf_int(), [[-np.inf, np.inf]])


@pytest.mark.parametrize(
    ("model", "config"),
    [(IVLIML, {}), (IVLIML, {"kappa": 1}), (IVLIML, {"fuller": 1}), (IVJIVE, {})],
)
def test_unsupported_estimator(data, model, config):
    y, w, x, z = data
    with pytest.raises(ValueError, match="requires IV2SLS"):
        model(y, w, x, z, **config).fit().tf_conf_int()


def test_iv2sls_subclass(data):
    class CustomIV2SLS(IV2SLS):
        pass

    y, w, x, z = data
    expected = IV2SLS(y, w, x, z).fit().tf_conf_int()
    actual = CustomIV2SLS(y, w, x, z).fit().tf_conf_int()
    assert_frame_equal(actual, expected)


@pytest.mark.parametrize("two_endog", [True, False])
def test_unsupported_dimensions(data, two_endog):
    y, w, x, z = data
    instruments = np.column_stack([z, z**2])
    endog = np.column_stack([x, x**2]) if two_endog else x
    with pytest.raises(ValueError, match="one endogenous regressor"):
        IV2SLS(y, w, endog, instruments).fit().tf_conf_int()


@pytest.mark.parametrize(
    ("cov_type", "config"),
    [
        ("robust", {"debiased": True}),
        ("unadjusted", {"debiased": True}),
        ("clustered", {"debiased": True}),
        ("kernel", {"debiased": True, "bandwidth": 2}),
    ],
)
def test_unsupported_covariance(data, cov_type, config):
    y, w, x, z = data
    with pytest.raises(ValueError, match="debiased=False"):
        IV2SLS(y, w, x, z).fit(cov_type=cov_type, **config).tf_conf_int()


def test_weights(data):
    y, w, x, z = data
    expected = IV2SLS(y, w, x, z).fit().tf_conf_int()
    actual = IV2SLS(y, w, x, z, weights=np.full(len(y), 7)).fit().tf_conf_int()
    assert_frame_equal(actual, expected)
    with pytest.raises(ValueError, match="nonconstant weights"):
        IV2SLS(y, w, x, z, weights=np.linspace(1, 2, len(y))).fit().tf_conf_int()


def test_missing_observations(data):
    y, w, x, z = data
    y, x = y.copy(), x.copy()
    y[0], x[1] = np.nan, np.nan
    with pytest.warns(MissingValueWarning):
        res = IV2SLS(y, w, x, z).fit()
    complete = IV2SLS(y[2:], w[2:], x[2:], z[2:]).fit()
    assert_frame_equal(res.tf_conf_int(), complete.tf_conf_int())
