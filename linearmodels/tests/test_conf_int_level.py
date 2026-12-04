from itertools import product

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from scipy import stats

from linearmodels import IV2SLS, SUR, PanelOLS

RESULT_NAMES = ("iv", "ols", "panel", "sur")
INVALID_LEVELS = (0.0, 1.0, -0.5, 1.5, 95, float("nan"))


@pytest.fixture(scope="module")
def results():
    rng = np.random.default_rng(0)
    nobs = 40
    exog = rng.standard_normal((nobs, 2))
    instruments = rng.standard_normal(nobs)
    endog = 0.7 * instruments + rng.standard_normal(nobs)
    dependent = (
        1.0 + exog @ np.array([0.5, -0.2]) + 0.8 * endog + rng.standard_normal(nobs)
    )
    iv = IV2SLS(dependent, exog, endog, instruments).fit(debiased=False, method="pinv")
    ols = IV2SLS(dependent, exog, None, None).fit(debiased=False, method="pinv")
    iv_debiased = IV2SLS(dependent, exog, endog, instruments).fit(
        debiased=True, method="pinv"
    )

    panel_index = pd.MultiIndex.from_product(
        [range(6), range(5)], names=["entity", "time"]
    )
    panel_exog = rng.standard_normal((30, 2))
    panel_dependent = (
        panel_exog @ np.array([0.4, -0.3])
        + np.repeat(rng.standard_normal(6), 5)
        + rng.standard_normal(30)
    )
    panel = PanelOLS(
        pd.Series(panel_dependent, index=panel_index),
        pd.DataFrame(panel_exog, index=panel_index),
    ).fit(debiased=False)
    panel_debiased = PanelOLS(
        pd.Series(panel_dependent, index=panel_index),
        pd.DataFrame(panel_exog, index=panel_index),
    ).fit(debiased=True)

    equations = {}
    for i in range(2):
        system_exog = np.column_stack([np.ones(nobs), rng.standard_normal(nobs)])
        system_dependent = system_exog @ np.array(
            [1.0, 0.5 + 0.2 * i]
        ) + rng.standard_normal(nobs)
        equations[f"eq{i}"] = (system_dependent, system_exog)
    sur = SUR(equations).fit(debiased=False)
    sur_debiased = SUR(equations).fit(debiased=True)

    return {
        "iv": iv,
        "ols": ols,
        "panel": panel,
        "sur": sur,
        "iv_debiased": iv_debiased,
        "panel_debiased": panel_debiased,
        "sur_debiased": sur_debiased,
    }


@pytest.mark.parametrize(
    ("result_name", "level"), list(product(RESULT_NAMES, INVALID_LEVELS))
)
def test_invalid_conf_int_level(results, result_name, level):
    with pytest.raises(ValueError, match="level"):
        results[result_name].conf_int(level)


@pytest.mark.parametrize("result_name", RESULT_NAMES)
def test_valid_conf_int_level(results, result_name):
    result = results[result_name]
    critical_value = stats.norm.ppf(0.95)
    expected = np.column_stack(
        [
            result.params - critical_value * result.std_errors,
            result.params + critical_value * result.std_errors,
        ]
    )
    assert_allclose(result.conf_int(0.9).to_numpy(), expected, rtol=1e-10)

    critical_value = stats.norm.ppf(0.975)
    expected = np.column_stack(
        [
            result.params - critical_value * result.std_errors,
            result.params + critical_value * result.std_errors,
        ]
    )
    assert_allclose(result.conf_int().to_numpy(), expected, rtol=1e-10)


@pytest.mark.parametrize(
    "result_name", ["iv_debiased", "panel_debiased", "sur_debiased"]
)
def test_valid_conf_int_level_debiased(results, result_name):
    result = results[result_name]
    critical_value = stats.t.ppf(0.95, result.df_resid)
    expected = np.column_stack(
        [
            result.params - critical_value * result.std_errors,
            result.params + critical_value * result.std_errors,
        ]
    )
    assert_allclose(result.conf_int(0.9).to_numpy(), expected, rtol=1e-10)
