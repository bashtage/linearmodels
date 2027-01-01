"""
Results containers and post-estimation diagnostics for IV models.
"""

from __future__ import annotations

from linearmodels.compat.statsmodels import Summary

from collections.abc import Sequence
import datetime as dt
from functools import cached_property
from typing import Any, Literal, Union
import warnings

from numpy import (
    array,
    asarray,
    c_,
    diag,
    divide,
    empty,
    errstate,
    isfinite,
    isnan,
    log,
    nan,
    ndarray,
    ones,
    outer,
    sqrt,
    squeeze,
    zeros,
)
from numpy.linalg import LinAlgError, eigvalsh, inv, svd
from pandas import DataFrame, Series, concat, to_numeric
from scipy import stats
from statsmodels.iolib.summary import SimpleTable, fmt_2cols, fmt_params
from statsmodels.iolib.table import default_txt_fmt

import linearmodels
from linearmodels.iv._tf import _tf_critical_value
from linearmodels.iv._utility import annihilate, orthonormal_basis, proj, resolve_method
from linearmodels.iv.common import _kleibergen_paap, cragg_donald, cragg_donald_f
from linearmodels.iv.covariance import (
    ClusteredCovariance,
    HeteroskedasticCovariance,
    HomoskedasticCovariance,
    KernelCovariance,
)
from linearmodels.iv.data import IVData, IVDataLike
from linearmodels.shared.base import _ModelComparison, _SummaryStr
from linearmodels.shared.covariance import _is_singular
from linearmodels.shared.exceptions import NegativeVarianceWarning
from linearmodels.shared.hypotheses import (
    InvalidTestStatistic,
    WaldTestStatistic,
    quadratic_form_test,
)
from linearmodels.shared.io import _str, add_star, pval_format
from linearmodels.shared.rsquared import total_ss_is_zero
import linearmodels.typing.data

__all__ = [
    "AbsorbingLSResults",
    "FirstStageResults",
    "IVGMMResults",
    "IVModelComparison",
    "IVResults",
    "OLSResults",
    "compare",
]


_KAPPA_UNAVAILABLE = (
    "The kappa of LIML, which the statistic is computed from, could not be "
    "estimated, so the statistic is not defined. This occurs, for example, when "
    "there are fewer than 1 + the number of endogenous regressors observations "
    "more than the number of exogenous regressors and instruments."
)

_ZERO_RESIDUALS = "Model residuals are zero, so the statistic is not defined."


def stub_concat(
    lists: Sequence[list[str] | tuple[str, ...]], sep: str = "="
) -> list[str]:
    """
    Concatenate the stubs of tables, separating them by a line.

    Parameters
    ----------
    lists : sequence of list of str or sequence of tuple of str
        The stubs of each table.
    sep : str, optional
        The character that makes up the separating line. The default is "=".

    Returns
    -------
    list of str
        The stubs, with a separating line between the tables.
    """
    col_size = max(max(map(len, stubs)) for stubs in lists)
    out: list[str] = []
    for stubs in lists:
        out.extend(stubs)
        out.append(sep * (col_size + 2))
    return out[:-1]


def table_concat(lists: Sequence[list[list[str]]], sep: str = "=") -> list[list[str]]:
    """
    Concatenate the rows of tables, separating them by a line.

    Parameters
    ----------
    lists : sequence of list of list of str
        The rows of each table.
    sep : str, optional
        The character that makes up the separating line. The default is "=".

    Returns
    -------
    list of list of str
        The rows, with a separating line between the tables.
    """
    col_sizes = []
    for table in lists:
        size = [[len(item) for item in row] for row in table]
        size_arr = array(size)
        col_sizes.append(list(asarray(size_arr.max(0))))
    col_size = asarray(array(col_sizes).max(axis=0))
    sep_cols: list[str] = [sep * (cs + 2) for cs in col_size]
    out: list[list[str]] = []
    for table in lists:
        out.extend(table)
        out.append(sep_cols)
    return out[:-1]


class _LSModelResultsBase(_SummaryStr):
    """
    Results from the estimation of a linear model.

    Parameters
    ----------
    results : dict of str to object
        A dictionary of results from the model estimation.
    model : _OLS
        The model used to estimate parameters.
    """

    def __init__(self, results: dict[str, Any], model: Any) -> None:
        self._resid = results["eps"]
        self._wresid = results["weps"]
        self._params = results["params"]
        self._cov = results["cov"]
        self.model = model
        self._r2 = results["r2"]
        self._cov_type = results["cov_type"]
        self._rss = results["residual_ss"]
        self._tss = results["total_ss"]
        self._s2 = results["s2"]
        self._debiased = results["debiased"]
        self._f_statistic = results["fstat"]
        self._vars = results["vars"]
        self._cov_config = results["cov_config"]
        self._method = results["method"]
        self._kappa = results.get("kappa", None)
        # The numerical method of fit. Only IV2SLS and IVLIML have one, the other
        # models use "pinv"
        self._numerical_method = results.get("fit_method", "pinv")
        self._datetime = dt.datetime.now()
        self._cov_estimator = results["cov_estimator"]
        self._original_index = results["original_index"]
        self._fitted = results["fitted"]
        self._df_model = results.get("df_model", self._params.shape[0])

    @property
    def cov_config(self) -> dict[str, Any]:
        """Parameter values from covariance estimator."""
        return self._cov_config

    @property
    def cov_estimator(self) -> str:
        """Type of covariance estimator used to compute covariance."""
        return self._cov_type

    @property
    def cov(self) -> DataFrame:
        """Estimated covariance of parameters."""
        return self._cov

    @property
    def params(self) -> Series:
        """Estimated parameters."""
        return self._params

    @cached_property
    def resids(self) -> Series:
        """Estimated residuals."""
        return self._resid()

    @cached_property
    def fitted_values(self) -> Series:
        """Fitted values."""
        return self._fitted()

    @property
    def idiosyncratic(self) -> Series:
        """
        Idiosyncratic error.

        Notes
        -----
        Differs from resids since this is the estimated idiosyncratic shock
        from the data. It has the same dimension as the dependent data.
        The shape and nature of resids depends on the model estimated. These
        estimates only depend on the model estimated through the estimation
        of parameters and inclusion of effects, if any.
        """
        return self.resids

    @cached_property
    def wresids(self) -> Series:
        """Weighted estimated residuals."""
        return self._wresid()

    @property
    def nobs(self) -> int:
        """Number of observations."""
        return self.model.dependent.shape[0]

    @property
    def df_resid(self) -> int:
        """Residual degree of freedom."""
        return self.nobs - self.df_model

    @property
    def df_model(self) -> int:
        """Model degree of freedom."""
        return int(self._df_model)

    @property
    def has_constant(self) -> bool:
        """Flag indicating the model includes a constant or equivalent."""
        return self.model.has_constant

    @property
    def rsquared(self) -> float:
        """
        Coefficient of determination (R**2).

        Returns
        -------
        float
            The coefficient of determination.

        Notes
        -----
        The total sum of squares is centered if the model has a constant. The
        coefficient of determination is NaN if the total sum of squares is zero, up to
        rounding error, since it is not defined then, e.g., if the dependent variable
        does not vary in a model with a constant, or is all zero. No error or warning
        is raised.
        """
        return self._r2

    @property
    def rsquared_adj(self) -> float:
        """
        Sample-size adjusted coefficient of determination (R**2).

        Returns
        -------
        float
            The adjusted coefficient of determination.

        Notes
        -----
        It is NaN if ``rsquared`` is NaN, and if the model has as many parameters as
        observations, so that it has no residual degrees of freedom.
        """
        n, k, c = self.nobs, self.df_model, int(self.has_constant)
        if n <= k:
            return float("nan")
        return 1 - ((n - c) / (n - k)) * (1 - self._r2)

    @property
    def cov_type(self) -> str:
        """Covariance estimator used."""
        return self._cov_type

    @cached_property
    def std_errors(self) -> Series:
        """Estimated parameter standard errors."""
        # A negative variance has already been reported by fit
        with errstate(invalid="ignore"):
            std_errors = sqrt(diag(self.cov))
        return Series(std_errors, index=self._vars, name="stderr")

    @cached_property
    def tstats(self) -> Series:
        """Parameter t-statistics."""
        return Series(self._params / self.std_errors, name="tstat")

    @cached_property
    def pvalues(self) -> Series:
        """
        Parameter p-values. Uses t(df_resid) if ``debiased`` is True, else normal.
        """
        if self.debiased:
            pvals = 2 * stats.t.sf(abs(self.tstats), self.df_resid)
        else:
            pvals = 2 * stats.norm.sf(abs(self.tstats))

        return Series(pvals, index=self._vars, name="pvalue")

    @property
    def total_ss(self) -> float:
        """Total sum of squares."""
        return self._tss

    @property
    def model_ss(self) -> float:
        """Model sum of squares."""
        return self._tss - self._rss

    @property
    def resid_ss(self) -> float:
        """Residual sum of squares."""
        return self._rss

    @property
    def s2(self) -> float:
        """Residual variance estimator."""
        return self._s2

    @property
    def debiased(self) -> bool:
        """Flag indicating whether covariance uses a small-sample adjustment."""
        return self._debiased

    @property
    def f_statistic(self) -> WaldTestStatistic:
        """
        Model F-statistic.

        Returns
        -------
        WaldTestStatistic
            Test statistic for null all coefficients excluding constant terms
            are zero.

        Notes
        -----
        Despite name, always implemented using a quadratic-form test based on
        estimated parameter covariance. Default is to use a chi2 distribution
        to compute p-values. If ``debiased`` is True, divides statistic by
        number of parameters tested and uses an F-distribution.

        This version of the F-statistic directly uses the model covariance
        estimator and so is robust against the same specification issues.

        For IV estimators, if the regressors span a constant without an explicit
        constant column, the null is that the fitted values are constant. For
        example, with a dummy for every group, the group coefficients must be
        equal and all other coefficients must be zero.

        An ``InvalidTestStatistic`` is returned if the model has no non-constant
        exogenous terms, or if the covariance of the parameters is singular, e.g.,
        the dependent variable is all zero, so that the model fits exactly.
        """
        return self._f_statistic

    @property
    def method(self) -> str:
        """Method used to estimate model parameters."""
        return self._method

    def conf_int(self, level: float = 0.95) -> DataFrame:
        """
        Confidence interval construction.

        Parameters
        ----------
        level : float, optional
            Confidence level for interval. The default is 0.95.

        Returns
        -------
        DataFrame
            Confidence interval of the form [lower, upper] for each parameters.

        Raises
        ------
        ValueError
            If level is not strictly between 0 and 1.

        Notes
        -----
        Uses a t(df_resid) if ``debiased`` is True, else normal.
        """
        if not 0.0 < level < 1.0:
            raise ValueError(f"level must be strictly between 0 and 1. Got {level}.")
        ci_quantiles = array([(1 - level) / 2, 1 - (1 - level) / 2])
        if self._debiased:
            q: ndarray = stats.t.ppf(ci_quantiles, self.df_resid)
        else:
            q = stats.norm.ppf(ci_quantiles)
        q = q[None, :]
        ci = asarray(self.params)[:, None] + asarray(self.std_errors)[:, None] * q
        return DataFrame(ci, index=self._vars, columns=["lower", "upper"])

    def _top_right(self) -> list[tuple[str, str]]:
        f_stat = _str(self.f_statistic.stat)
        if isnan(self.f_statistic.stat):
            f_stat = "      N/A"

        return [
            ("R-squared:", _str(self.rsquared)),
            ("Adj. R-squared:", _str(self.rsquared_adj)),
            ("F-statistic:", f_stat),
            ("P-value (F-stat)", pval_format(self.f_statistic.pval)),
            ("Distribution:", str(self.f_statistic.dist_name)),
            ("", ""),
            ("", ""),
        ]

    @property
    def summary(self) -> Summary:
        """
        Model estimation summary.

        Returns
        -------
        Summary
            Summary table of model estimation results.

        Notes
        -----
        Supports export to csv, html and latex  using the methods ``summary.as_csv()``,
        ``summary.as_html()`` and ``summary.as_latex()``.
        """

        title = self._method + " Estimation Summary"
        mod = self.model
        top_left = [
            ("Dep. Variable:", mod.dependent.cols[0]),
            ("Estimator:", self._method),
            ("No. Observations:", self.nobs),
            ("Date:", self._datetime.strftime("%a, %b %d %Y")),
            ("Time:", self._datetime.strftime("%H:%M:%S")),
            ("Cov. Estimator:", self._cov_type),
            ("", ""),
        ]

        top_right = self._top_right()

        stubs = []
        vals = []
        for stub, val in top_left:
            stubs.append(stub)
            vals.append([val])
        table = SimpleTable(vals, txt_fmt=fmt_2cols, title=title, stubs=stubs)

        # create summary table instance
        smry = Summary()
        # Top Table
        # Parameter table
        fmt = fmt_2cols
        fmt["data_fmts"][1] = "%18s"

        top_right = [("%-21s" % ("  " + k), v) for k, v in top_right]
        stubs = []
        vals = []
        for stub, val in top_right:
            stubs.append(stub)
            vals.append([val])
        table.extend_right(SimpleTable(vals, stubs=stubs))
        smry.tables.append(table)

        param_data = c_[
            self.params.to_numpy()[:, None],
            self.std_errors.to_numpy()[:, None],
            self.tstats.to_numpy()[:, None],
            self.pvalues.to_numpy()[:, None],
            self.conf_int().to_numpy(),
        ]
        data = []
        for row in param_data:
            txt_row = []
            for i, v in enumerate(row):
                f = _str
                if i == 3:
                    f = pval_format
                txt_row.append(f(v))
            data.append(txt_row)
        title = "Parameter Estimates"
        table_stubs = list(self.params.index)
        extra_text = []
        if table_stubs:
            header = [
                "Parameter",
                "Std. Err.",
                "T-stat",
                "P-value",
                "Lower CI",
                "Upper CI",
            ]
            table = SimpleTable(
                data, stubs=table_stubs, txt_fmt=fmt_params, headers=header, title=title
            )
            smry.tables.append(table)
        else:
            extra_text.append("Model contains no parameters")

        extra_text = self._update_extra_text(extra_text)
        if extra_text:
            smry.add_extra_txt(extra_text)

        return smry

    def _update_extra_text(self, extra_text: list[str]) -> list[str]:
        return extra_text

    def wald_test(
        self,
        restriction: DataFrame | ndarray | None = None,
        value: Series | ndarray | None = None,
        *,
        formula: str | list[str] | dict[str, float] | None = None,
    ) -> WaldTestStatistic:
        r"""
        Test linear equality constraints using a Wald test.

        Parameters
        ----------
        restriction : array_like, optional
            Array with q rows and nvar columns containing linear weights to apply
            to parameters when forming the restrictions. It is not possible to use
            both restriction and formula.
        value : array_like, optional
            Array with q elements containing the restricted values. The default is
            zeros.
        formula : str, list of str or dict of str to float, optional
            Linear constraints in the formulaic syntax. The simplest formats are
            one of:

            * A single comma-separated string such as "x1=0, x2+x3=1"
            * A list of strings where each element is a single constraint
              such as ["x1=0", "x2+x3=1"]
            * A single string without commas to test simple constraints such
              as "x1=x2=x3=0"
            * A dictionary where each key is a parameter restriction and
              the corresponding value is the restriction value, e.g.,
              {"x1": 0, "x2+x3": 1}.

            It is not possible to use both ``restriction`` and ``formula``.
            The names in the restrictions are the entries of the index of
            ``params``. A name that is not valid Python, for example one that
            contains ``:`` or ``[`` such as ``exper:black``, must be enclosed in
            back-ticks, e.g., ``"`exper:black` = 0"``.

        Returns
        -------
        WaldTestStatistic
            Test statistic for null that restrictions are valid.

        Raises
        ------
        ValueError
            If both ``restriction`` and ``formula`` are provided.

        Notes
        -----
        Hypothesis test examines whether :math:`H_0:C\theta=v` where the
        matrix C is ``restriction`` and v is ``value``. The test statistic
        has a :math:`\chi^2_q` distribution where q is the number of rows in C.

        Examples
        --------
        >>> import numpy as np
        >>> from linearmodels.datasets import wage
        >>> from linearmodels.iv import IV2SLS
        >>> data = wage.load()
        >>> formula = "np.log(wage) ~ 1 + exper + I(exper**2) + brthord + [educ ~ sibs]"
        >>> res = IV2SLS.from_formula(formula, data).fit()

        Testing the experience is not needed in the model

        >>> restriction = np.array([[0, 1, 0, 0, 0],
        ...                         [0, 0, 1, 0, 0]])
        >>> value = np.array([0, 0])
        >>> wald_res = res.wald_test(restriction, value)

        Using the formula interface to test the same restrictions. The names
        are those in the index of ``params``, which has ``I(exper ** 2)``

        >>> formula = "exper = I(exper ** 2) = 0"
        >>> wald_res = res.wald_test(formula=formula)

        Using the formula interface with a list

        >>> wald_res = res.wald_test(formula=["exper = 0", "I(exper ** 2) = 0"])

        A name that is not valid Python, such as an interaction, is enclosed in
        back-ticks

        >>> formula = "np.log(wage) ~ 1 + exper + black + exper:black + [educ ~ sibs]"
        >>> res = IV2SLS.from_formula(formula, data).fit()
        >>> wald_res = res.wald_test(formula="`exper:black` = 0")
        """
        return quadratic_form_test(
            self._params,
            self.cov,
            restriction=restriction,
            value=value,
            formula=formula,
        )


class OLSResults(_LSModelResultsBase):
    """
    Results from OLS model estimation.

    Parameters
    ----------
    results : dict of str to object
        A dictionary of results from the model estimation.
    model : _OLS
        The model used to estimate parameters.
    """

    def __init__(
        self,
        results: dict[str, Any],
        model: linearmodels.iv.model._IVModelBase,
    ) -> None:
        super().__init__(results, model)

    def _out_of_sample(
        self,
        exog: IVDataLike | None,
        endog: IVDataLike | None,
        data: DataFrame | None,
        missing: bool | None,
    ) -> DataFrame:
        """Interface between model predict and predict for OOS fits."""
        if not (exog is None and endog is None) and data is not None:
            raise ValueError(
                "Predictions can only be constructed using one "
                "of exog/endog or data, but not both."
            )
        # Variables of the formula are those of the frame that called OLSResults.predict
        pred = self.model.predict(
            self.params, exog=exog, endog=endog, data=data, eval_env=4
        )
        if not missing:
            pred = pred.loc[pred.notnull().all(axis=1)]
        return pred

    def predict(
        self,
        exog: IVDataLike | None = None,
        endog: IVDataLike | None = None,
        *,
        data: DataFrame | None = None,
        fitted: bool = True,
        idiosyncratic: bool = False,
        missing: bool = False,
    ) -> DataFrame:
        """
        In- and out-of-sample predictions.

        Parameters
        ----------
        exog : array_like, optional
            Exogenous values to use in out-of-sample prediction (nobs by nexog).
        endog : array_like, optional
            Endogenous values to use in out-of-sample prediction (nobs by nendog).
        data : DataFrame, optional
            DataFrame to use for out-of-sample predictions when model was
            constructed using a formula.
        fitted : bool, optional
            Flag indicating whether to include the fitted values. The default is
            True.
        idiosyncratic : bool, optional
            Flag indicating whether to include the estimated idiosyncratic shock.
            The default is False.
        missing : bool, optional
            Flag indicating to adjust for dropped observations.  If True, the
            values returned will have the same size as the original input data
            before filtering missing values.  If False, then missing
            observations will not be returned. The default is False.

        Returns
        -------
        DataFrame
            DataFrame containing columns for all selected outputs.

        Raises
        ------
        ValueError
            If neither ``fitted`` nor ``idiosyncratic`` is selected for an
            in-sample prediction, or if ``data`` is used with ``exog`` or
            ``endog``. The errors of
            :meth:`~linearmodels.iv.model.IV2SLS.predict` are raised for an
            out-of-sample prediction.

        Notes
        -----
        If `exog`, `endog` and `data` are all `None`, in-sample predictions
        (fitted values) will be returned.

        If `data` is not none, then `exog` and `endog` must be none.
        Predictions from models constructed using formulas can
        be computed using either `exog` and `endog`, which will treat these are
        arrays of values corresponding to the formula-process data, or using
        `data` which will be processed using the formula used to construct the
        values corresponding to the original model specification.

        .. versionchanged:: 7.2

           With ``data``, the regressors are built with the categories and the state of
           the stateful transforms, such as ``center``, of the estimation data. They
           were built from ``data`` alone.
        """
        if not (exog is None and endog is None and data is None):
            return self._out_of_sample(exog, endog, data, missing)
        out = []
        if fitted:
            out.append(self.fitted_values)
        if idiosyncratic:
            out.append(self.idiosyncratic)
        if len(out) == 0:
            raise ValueError("At least one output must be selected")
        out_df: DataFrame = concat(out, axis=1)
        if missing:
            index = self._original_index
            out_df = out_df.reindex(index)
        return out_df

    @property
    def kappa(self) -> float | None:
        """Value of kappa in the k-class estimator."""
        return self._kappa

    @property
    def fit_method(self) -> Literal["pinv", "qr"]:
        """
        Numerical method used to compute the estimates, "pinv" or "qr".

        The ``method`` of ``fit`` of IV2SLS and IVLIML, which the diagnostics of the
        results also use. IVGMM, IVGMMCUE and IVJIVE report "pinv" but use QR
        for the first stage with the same rank tolerance as the model.
        """
        return self._numerical_method

    def _update_extra_text(self, extra_text: list[str]) -> list[str]:
        instruments = self.model.instruments
        if instruments.shape[1] > 0:
            endog = self.model.endog
            extra_text.append("Endogenous: " + ", ".join(map(str, endog.cols)))
            extra_text.append("Instruments: " + ", ".join(map(str, instruments.cols)))
            cov_descr = str(self._cov_estimator)
            extra_text.extend(list(cov_descr.split("\n")))

        return extra_text


class AbsorbingLSResults(_LSModelResultsBase):
    """
    Results from the estimation of a model with absorbed effects.

    Parameters
    ----------
    results : dict of str to object
        A dictionary of results from the model estimation.
    model : AbsorbingLS
        The model used to estimate parameters.
    """

    def __init__(
        self, results: dict[str, Any], model: linearmodels.iv.absorbing.AbsorbingLS
    ) -> None:
        super().__init__(results, model)
        self._absorbed_rsquared = results["absorbed_r2"]
        self._absorbed_effects = results["absorbed_effects"]

    def _top_right(self) -> list[tuple[str, str]]:
        f_stat = _str(self.f_statistic.stat)
        if isnan(self.f_statistic.stat):
            f_stat = "      N/A"

        return [
            ("R-squared:", _str(self.rsquared)),
            ("Adj. R-squared:", _str(self.rsquared_adj)),
            ("F-statistic:", f_stat),
            ("P-value (F-stat):", pval_format(self.f_statistic.pval)),
            ("Distribution:", str(self.f_statistic.dist_name)),
            ("R-squared (No Effects):", _str(round(self.absorbed_rsquared, 5))),
            ("Variables Absorbed:", _str(self.df_absorbed)),
        ]

    @property
    def absorbed_rsquared(self) -> float:
        """
        Coefficient of determination (R**2), ignoring absorbed variables.

        Returns
        -------
        float
            The coefficient of determination of the regressors that were not absorbed.

        Notes
        -----
        The total sum of squares is that of the dependent variable once the absorbed
        variables have been removed. The coefficient of determination is NaN if it is
        zero, up to rounding error, e.g., if the absorbed variables explain the
        dependent variable, or if it does not vary. No error or warning is raised.

        The limit is the rounding error of the computation. The variables are absorbed
        exactly only if they are a single categorical variable and the model is not
        weighted. Otherwise an iterative algorithm is used, and its error is larger,
        by default about 1e-8 relative to the size of the dependent variable for LSMR
        (see ``lsmr_options`` of ``fit``), so that a dependent variable that the
        absorbed variables explain exactly can have a total sum of squares that is not
        recognized as zero.
        """
        return self._absorbed_rsquared

    @cached_property
    def absorbed_effects(self) -> DataFrame:
        """
        Fitted values from only absorbed terms.

        The part of ``fitted_values`` that the absorbed terms explain, which is
        ``fitted_values - exog @ params``, in the units of the dependent variable. It
        has one value for each observation. It is the contribution of the effects, the
        interactions and the continuous variables that were absorbed, and of any
        regressor in ``exog`` that was dropped because it was absorbed.

        If ``exog`` contains a constant and the effects include a categorical
        variable, the constant has the mean of the effects and the absorbed terms have
        mean 0, using the weights of the model. Otherwise the absorbed terms include
        the mean.
        """
        return self._absorbed_effects()

    @property
    def df_absorbed(self) -> int:
        """Number of variables absorbed."""
        return self.df_model - self.params.shape[0]


class FirstStageResults(_SummaryStr):
    """
    First stage estimation results and diagnostics.

    Parameters
    ----------
    dep : IVData
        Dependent variable.
    exog : IVData
        Exogenous regressors.
    endog : IVData
        Endogenous regressors.
    instr : IVData
        Instruments.
    weights : IVData
        Observation weights, scaled to have a mean of 1.
    cov_type : str
        Name of the covariance estimator of the model. It is used for the first
        stage regressions and for the rank tests.
    cov_config : dict
        Options of the covariance estimator of the model.
    method : {"pinv", "qr"}, optional
        Numerical method of the first stage regressions and tests. If not given,
        "pinv" is used and a ``FutureWarning`` is issued, since the default will be
        "qr" in linearmodels 8.0.

        .. versionadded:: 7.2
    """

    _scaled_model: linearmodels.iv.model._IVModelBase | None = None

    def __init__(
        self,
        dep: IVData,
        exog: IVData,
        endog: IVData,
        instr: IVData,
        weights: IVData,
        cov_type: str,
        cov_config: dict[str, Any],
        *,
        method: Literal["pinv", "qr"] | None = None,
    ) -> None:
        self.dep = dep
        self._numerical_method = resolve_method(method, "FirstStageResults")
        self.exog = exog
        self.endog = endog
        self.instr = instr
        self.weights = weights
        reg = c_[self.exog.ndarray, self.endog.ndarray]
        self._reg = DataFrame(reg, columns=self.exog.cols + self.endog.cols)
        self._cov_type = cov_type
        self._cov_config = cov_config

    @cached_property
    def _diagnostic_instruments(self) -> IVData:
        """Instruments for statistics that depend only on their span given exog."""
        model = self._scaled_model
        if model is None or not self.instr.shape[1]:
            return self.instr
        # The last columns of Q span the weighted instruments after partialling
        # out exog. Use them for the joint Wald test and the rank tests so the
        # cross products do not square the condition number of the instruments.
        q = model._qr_z_basis
        if q is None:
            q = orthonormal_basis(model._wz)
        q = q[:, self.exog.shape[1] :]
        # The auxiliary regressions apply the weights themselves.
        w = model._sqrt_weights
        z = divide(q, w, out=zeros(q.shape), where=w > 0)
        return IVData(
            DataFrame(z, columns=self.instr.cols, index=self.instr.pandas.index)
        )

    def _weighted_arrays(
        self,
    ) -> tuple[
        linearmodels.typing.data.Float64Array,
        linearmodels.typing.data.Float64Array,
        linearmodels.typing.data.Float64Array,
    ]:
        """Weighted endogenous, instrument and exogenous arrays."""
        w = sqrt(self.weights.ndarray)
        endog = w * self.endog.ndarray.astype(float, copy=False)
        instr = w * self._diagnostic_instruments.ndarray.astype(float, copy=False)
        exog = w * self.exog.ndarray.astype(float, copy=False)
        return endog, instr, exog

    @cached_property
    def cragg_donald(self) -> WaldTestStatistic | InvalidTestStatistic:
        r"""
        Cragg-Donald test of underidentification.

        Returns
        -------
        WaldTestStatistic or InvalidTestStatistic
            Test statistic for the null that the first-stage coefficient
            matrix does not have full column rank, so that the model is
            underidentified. It is distributed chi2(ninstr - nendog + 1).
            An InvalidTestStatistic is returned if the model has no
            endogenous regressors or the statistic is not defined.

        Warnings
        --------
        The statistic requires conditionally homoskedastic and serially
        uncorrelated errors and **ignores the covariance estimator used to fit
        the model**. When the model uses a robust, clustered or kernel
        covariance, use :attr:`kleibergen_paap`. The null is that the model is
        underidentified, so rejecting it does not show that the instruments
        are strong. The p-value is asymptotic and is unreliable when the
        instruments are weak.

        See Also
        --------
        cragg_donald_f
            The F form of the statistic.
        kleibergen_paap
            Generalization that does not require homoskedastic errors.

        Notes
        -----
        The statistic accounts for correlation between the endogenous
        regressors, unlike the per-variable F-statistics in ``diagnostics``.
        It equals ``ninstr`` times the classical F-statistic when there is
        one endogenous regressor. See :func:`linearmodels.iv.common.cragg_donald`
        for the definition.

        In a weighted model the statistic is computed from the data multiplied
        by the square root of the weights of the model, which are scaled to
        have mean 1. It does not depend on the scale of the weights. It does not
        use a covariance estimator, and so it does not depend on the clusters
        or the kernel of the model, and is the same for every covariance
        estimator.
        """
        return cragg_donald(*self._weighted_arrays(), method=self._numerical_method)

    @cached_property
    def cragg_donald_f(self) -> float:
        r"""
        Cragg-Donald Wald F statistic.

        Returns
        -------
        float
            The Cragg-Donald statistic divided by the number of excluded
            instruments, or NaN if it is not defined.

        Warnings
        --------
        Stock-Yogo critical values are only valid for conditionally
        homoskedastic and serially uncorrelated errors, and they are not
        provided here. The statistic ignores the covariance estimator used to
        fit the model. It is not a test and has no p-value, and a value above a
        critical value does not guarantee reliable inference with 2SLS.

        Notes
        -----
        This is the statistic that Stock and Yogo (2005) tabulate critical
        values for, and Stata's ``ivreg2`` reports it as the "Cragg-Donald
        Wald F statistic". See :func:`linearmodels.iv.common.cragg_donald_f`.

        The weights are used as for :attr:`cragg_donald`, and the statistic
        does not depend on the scale of the weights or on the clusters of the
        model.
        """
        return cragg_donald_f(*self._weighted_arrays(), method=self._numerical_method)

    @cached_property
    def _rk_lm(self) -> WaldTestStatistic | InvalidTestStatistic:
        return _kleibergen_paap(
            *self._weighted_arrays(),
            self._cov_type,
            self._cov_config,
            wald=False,
            method=self._numerical_method,
        )[0]

    @cached_property
    def _rk_wald_f(self) -> float:
        return _kleibergen_paap(
            *self._weighted_arrays(),
            self._cov_type,
            self._cov_config,
            method=self._numerical_method,
        )[1]

    @property
    def kleibergen_paap(self) -> WaldTestStatistic | InvalidTestStatistic:
        r"""
        Kleibergen-Paap rk LM test of underidentification.

        Returns
        -------
        WaldTestStatistic or InvalidTestStatistic
            Test statistic for the null that the first-stage coefficient
            matrix does not have full column rank, so that the model is
            underidentified. It is distributed chi2(ninstr - nendog + 1). An
            InvalidTestStatistic is returned if the model has no endogenous
            regressors or the statistic is not defined, including when two-way
            clustering is used.

        Warnings
        --------
        The statistic is asymptotic and is only as robust as the model's
        covariance estimator. It needs many observations relative to the number
        of instruments times the number of endogenous regressors, and many
        clusters if the model is clustered. If the covariance is rank deficient
        a warning is issued and the result should not be relied upon. The null
        is that the model is underidentified, so this is not a test for weak
        instruments: rejecting it does not show that the instruments are
        strong.

        See Also
        --------
        kleibergen_paap_f
            The rk Wald F statistic.
        cragg_donald
            The version that requires homoskedastic errors.

        Notes
        -----
        The statistic uses the same covariance estimator as the model:
        unadjusted, robust, clustered (one-way) or kernel. The ``debiased``
        option of the model has no effect on it. With the unadjusted
        covariance it is Anderson's canonical correlation LM statistic. It
        corresponds to the "Kleibergen-Paap rk LM statistic" reported by
        Stata's ``ivreg2``. See :func:`linearmodels.iv.common.kleibergen_paap`
        for the definition and for conventions that differ from Stata.

        In a weighted model the scores are those of the weighted first-stage
        regressions, and the statistic does not depend on the scale of the
        weights. A clustered covariance estimator uses the ``clusters`` that
        were passed to ``fit``. There must be at least ``ninstr - nendog + 1``
        clusters, or ``ninstr - nendog + 2`` for :attr:`kleibergen_paap_f`, and
        a warning is issued if there are fewer. A kernel covariance estimator
        uses the kernel and the bandwidth of the model, including a bandwidth
        that the model selected.
        """
        return self._rk_lm

    @property
    def kleibergen_paap_f(self) -> float:
        r"""
        Kleibergen-Paap rk Wald F statistic.

        Returns
        -------
        float
            The rk Wald F statistic, or NaN if it is not defined.

        Warnings
        --------
        The statistic is not a test and has no p-value. Stock-Yogo critical
        values were derived for conditionally homoskedastic and serially
        uncorrelated errors and are not valid for this statistic when the
        errors are not i.i.d. Comparing the two is only a heuristic. With one
        endogenous regressor the effective F-statistic of Olea and Pflueger
        (2013), which is not implemented here, is better founded. A large
        value does not guarantee that 2SLS confidence intervals have correct
        coverage. See also the warnings for :attr:`kleibergen_paap`.

        Notes
        -----
        A robust analogue of the Cragg-Donald F statistic that uses the same
        covariance estimator as the model. With the unadjusted covariance it
        is the Cragg-Donald F statistic. Stata's ``ivreg2`` reports it as the
        "Kleibergen-Paap rk Wald F statistic". See
        :func:`linearmodels.iv.common.kleibergen_paap_f` for the definition.

        The weights, clusters and kernel are used as for
        :attr:`kleibergen_paap`. With a clustered covariance estimator there
        must be at least ``ninstr - nendog + 2`` clusters, and a warning is
        issued if there are fewer.
        """
        return self._rk_wald_f

    @cached_property
    def diagnostics(self) -> DataFrame:
        r"""
        Post estimation diagnostics of first-stage fit.

        Returns
        -------
        DataFrame
            DataFrame where each endogenous variable appears as a row and
            the columns contain alternative measures.  The columns are:

            * rsquared - R-squared from regression of endogenous on exogenous
              and instruments
            * partial.rsquared - R-squared from regression of the exogenous
              variable on instruments where both the exogenous variable and
              the instrument have been orthogonalized to the exogenous
              regressors in the model.
            * f.stat - Test that all coefficients are zero in the model
              used to estimate the partial R-squared. If the covariance
              estimator is unadjusted, it is the Wald statistic divided by
              the number of excluded instruments, and it has an F
              distribution. Otherwise it is the Wald statistic, which has a
              chi2 distribution. See Notes.
            * f.pval - P-value of the test that all coefficients are zero
              in the model used to estimate the partial R-squared
            * f.dist - Distribution of f.stat
            * shea.rsquared - Shea's r-squared which measures the correlation
              between the projected and orthogonalized instrument on the
              orthogonalized endogenous regressor where the orthogonalization
              is with respect to the other included variables in the model.

        Notes
        -----
        ``f.stat`` is the Wald statistic of the test that the coefficients on
        the :math:`q` excluded instruments are 0 in the first-stage regression,
        which is computed using the covariance estimator of the model.

        If ``cov_type`` is "unadjusted" (or "homoskedastic"), the statistic is
        divided by :math:`q` and its p-value uses an :math:`F_{q,n-k}`
        distribution, where :math:`k` is the number of exogenous regressors
        plus the number of excluded instruments. This is the textbook
        F-statistic only if the model was fit with ``debiased=True``. Without
        it, the covariance estimator divides by :math:`n` and not by
        :math:`n-k`, and the statistic is :math:`n/(n-k)` times larger.

        For all other covariance estimators, ``f.stat`` is the Wald statistic
        and it has a :math:`\chi^2_q` distribution. It is not divided by
        :math:`q`. Software that reports an F-statistic for a test that is
        robust to heteroskedasticity, for example ``ivreg`` in R, reports the
        Wald statistic divided by :math:`q`.
        """
        from linearmodels.iv.model import _OLS, IV2SLS, _Diagnostic2SLS, _FirstStageOLS

        ols = _FirstStageOLS if self._scaled_model is not None else _OLS
        tsls = _Diagnostic2SLS if self._scaled_model is not None else IV2SLS
        endog, exog, weights = self.endog, self.exog, self.weights
        instr = self._diagnostic_instruments
        w = sqrt(weights.ndarray)
        z = w * instr.ndarray.astype(float, copy=False)
        nz = z.shape[1]
        x = w * exog.ndarray.astype(float, copy=False)
        ez = annihilate(z, x, method=self._numerical_method)
        individual_results = (
            self.individual if instr is self.instr else self._individual(instr)
        )
        out_df = DataFrame(
            index=["rsquared", "partial.rsquared", "f.stat", "f.pval", "f.dist"],
            columns=[],
        )
        for col in endog.pandas:
            # TODO: BUG in pandas-stube
            #  https://github.com/pandas-dev/pandas-stubs/issues/97
            y = w * endog.pandas[[col]].to_numpy()
            ey = annihilate(y, x, method=self._numerical_method)
            partial = ols(ey, ez).fit(
                cov_type=self._cov_type,
                method=self._numerical_method,
                **self._cov_config,
            )
            full = individual_results[str(col)]
            params = full.params.to_numpy()[-nz:]
            params = params[:, None]
            c = asarray(full.cov)[-nz:, -nz:]
            if _is_singular(c):
                # A two-way clustered covariance whose negative eigenvalues were
                # set to zero (fix_psd=True) can be singular
                stat = nan
            else:
                stat = float((params.T @ inv(c) @ params).squeeze())
            if full.cov_type in ("homoskedastic", "unadjusted"):
                df_denom = full.df_resid
                stat /= params.shape[0]
            else:
                df_denom = None
            w_test = WaldTestStatistic(
                stat, null="", df=params.shape[0], df_denom=df_denom
            )
            inner = {
                "rsquared": full.rsquared,
                "partial.rsquared": partial.rsquared,
                "f.stat": w_test.stat,
                "f.pval": w_test.pval,
                "f.dist": w_test.dist_name,
            }
            out_df[col] = Series(inner)
        out_df = out_df.T

        dep = self.dep
        method = self._numerical_method
        r2sls = tsls(dep, exog, endog, instr, weights=weights).fit(
            cov_type="unadjusted", method=method
        )
        rols = ols(dep, self._reg, weights=weights).fit(
            cov_type="unadjusted", method=method
        )
        shea = (rols.std_errors / r2sls.std_errors) ** 2
        shea *= (1 - r2sls.rsquared) / (1 - rols.rsquared)
        out_df["shea.rsquared"] = shea[out_df.index]
        cols = [
            "rsquared",
            "partial.rsquared",
            "shea.rsquared",
            "f.stat",
            "f.pval",
            "f.dist",
        ]
        out_df = out_df[cols]
        for col in out_df:
            try:
                out_df[col] = to_numeric(out_df[col])
            except ValueError:
                # If an error is raised, ignore and keep the column
                pass

        return out_df

    @cached_property
    def individual(self) -> dict[str, OLSResults]:
        """
        Individual model results from first-stage regressions.

        Returns
        -------
        dict of str to OLSResults
            Dictionary containing first stage estimation results. Keys are
            the variable names of the endogenous regressors.
        """
        return self._individual(self.instr)

    def _individual(self, instr: IVData) -> dict[str, OLSResults]:
        """Fit the first stage in the supplied instrument coordinates."""
        from linearmodels.iv.model import _OLS, _FirstStageOLS

        ols = _FirstStageOLS if self._scaled_model is not None else _OLS
        exog_instr = DataFrame(
            c_[self.exog.ndarray, instr.ndarray],
            columns=self.exog.cols + instr.cols,
        )
        res: dict[str, OLSResults] = {}
        for col in self.endog.pandas:
            dep = self.endog.pandas[col]
            mod = ols(dep, exog_instr, weights=self.weights.ndarray)
            res[str(col)] = mod.fit(
                cov_type=self._cov_type,
                method=self._numerical_method,
                **self._cov_config,
            )

        return res

    @property
    def summary(self) -> Summary:
        """
        Model estimation summary.

        Returns
        -------
        Summary
            Summary table of model estimation results.

        Notes
        -----
        Supports export to csv, html and latex  using the methods ``summary.as_csv()``,
        ``summary.as_html()`` and ``summary.as_latex()``.
        """
        smry = Summary()
        if not self.individual:
            table = SimpleTable([[]])
            smry.tables.append(table)
            smry.add_extra_txt(
                ["Model contains no endogenous variables. No first stage results."]
            )
            return smry
        stubs_lookup = {
            "rsquared": "R-squared",
            "partial.rsquared": "Partial R-squared",
            "shea.rsquared": "Shea's R-squared",
            "f.stat": "Partial F-statistic",
            "f.pval": "P-value (Partial F-stat)",
            "f.dist": "Partial F-stat Distn",
        }

        diagnostics = self.diagnostics
        vals = []
        for c in diagnostics:
            if c != "f.dist":
                vals.append([_str(v) for v in diagnostics[c]])
            else:
                vals.append(list(diagnostics[c]))
        stubs = [stubs_lookup[s] for s in list(diagnostics.columns)]
        header = [str(var) for var in diagnostics.index]

        params = []
        for var in header:
            res = self.individual[var]
            v = c_[res.params.to_numpy(), res.tstats.to_numpy()]
            params.append(v.ravel())
        params_arr = array(params)
        params_fmt = [[_str(val) for val in row] for row in params_arr.T]
        for i in range(1, len(params_fmt), 2):
            for j in range(len(params_fmt[i])):
                params_fmt[i][j] = f"({params_fmt[i][j]})"

        params_stub = []
        for var in res.params.index:
            params_stub.extend([str(var), ""])

        title = "First Stage Estimation Results"

        vals = table_concat((vals, params_fmt))
        stubs = stub_concat((stubs, params_stub))

        txt_fmt = default_txt_fmt.copy()
        txt_fmt["data_aligns"] = "r"
        txt_fmt["header_align"] = "r"
        table = SimpleTable(
            vals, headers=header, title=title, stubs=stubs, txt_fmt=txt_fmt
        )
        smry.tables.append(table)
        extra_txt = [
            "T-stats reported in parentheses",
            "T-stats use same covariance type as original model",
        ]
        smry.add_extra_txt(extra_txt)
        return smry


class _CommonIVResults(OLSResults):
    """
    Results from IV estimation
    """

    def __init__(
        self,
        results: dict[str, Any],
        model: linearmodels.iv.model._IVModelBase,
    ) -> None:
        super().__init__(results, model)
        self._liml_kappa = results.get("liml_kappa", None)

    @property
    def first_stage(self) -> FirstStageResults:
        """
        First stage regression results.

        Returns
        -------
        FirstStageResults
            Object containing results for diagnosing instrument relevance issues.
        """
        # The GMM and JIVE instrument check scales columns like QR, but uses
        # the matrix_rank tolerance instead of the stricter k-class cutoff.
        scaled_rank = not self.model._supports_qr
        stage = FirstStageResults(
            self.model.dependent,
            self.model.exog,
            self.model.endog,
            self.model.instruments,
            self.model.weights,
            self._cov_type,
            self._cov_config,
            method="qr" if scaled_rank else self._numerical_method,
        )
        if scaled_rank:
            stage._scaled_model = self.model
        return stage


class IVResults(_CommonIVResults):
    """
    Results from IV estimation.

    Parameters
    ----------
    results : dict of str to object
        A dictionary of results from the model estimation.
    model : IV2SLS, IVLIML or IVJIVE
        The model used to estimate parameters.
    """

    def __init__(
        self, results: dict[str, Any], model: linearmodels.iv.model._IVModelBase
    ) -> None:
        super().__init__(results, model)
        self._kappa = results.get("kappa", 1)

    @property
    def _jive_basis(self) -> linearmodels.typing.data.Float64Array | None:
        """Weighted instrument basis for JIVE. K-class tests use the fit method."""
        return None if self.model._supports_qr else self.model._qr_z_basis

    def _project_on_instruments(
        self, y: linearmodels.typing.data.Float64Array
    ) -> linearmodels.typing.data.Float64Array:
        """Project weighted data on the weighted exogenous variables and instruments."""
        q = self._jive_basis
        if q is not None:
            return q @ (q.T @ y)
        return proj(y, self.model._wz, method=self._numerical_method)

    def tf_conf_int(self, level: float = 0.95) -> DataFrame:
        """
        Construct a tF confidence interval for the endogenous coefficient.

        Parameters
        ----------
        level : float, optional
            Confidence level. The default is 0.95. The supported levels are 0.75,
            0.8, 0.85, 0.875, 0.9, 0.925, 0.94, 0.95, 0.96, 0.97, 0.975, 0.98,
            0.99, 0.995, 0.998, 0.999, 0.9995 and 0.9999.

        Returns
        -------
        DataFrame
            Lower and upper bounds for the endogenous regressor's coefficient.
            The columns are ``lower`` and ``upper``. When the first-stage
            statistic is at or below the squared normal critical value for
            the requested level, the bounds are negative and positive infinity.

        Raises
        ------
        ValueError
            If the model is not IV2SLS with constant weights, one endogenous
            regressor and one excluded instrument, or the level is unsupported.
            The covariance must be unadjusted, heteroskedasticity-robust,
            clustered or kernel (HAC), with ``debiased=False``.
            It is also raised if the first-stage variance of the instrument is
            negative, which is possible with two-way clusters, whether or not
            ``fix_psd`` is True.

        See Also
        --------
        conf_int
            Construct conventional confidence intervals for all coefficients.
        first_stage
            Access first-stage regressions and diagnostics.

        Notes
        -----
        The tF procedure of Lee et al. [1]_ adjusts the critical value using
        the squared first-stage t statistic. It provides asymptotic inference
        robust to weak identification under the single-instrument IV model's
        assumptions. It does not address invalid instruments or guarantee
        finite-sample coverage.

        The critical values are computed from the construction in Appendix B.3
        of [1]_, not interpolated from its rounded printed tables. At 95%, the
        interval is finite for F above the squared normal critical value,
        about 3.8415, so also for F between it and 4, where the printed table
        starts.

        The critical value stops falling at the F where it reaches the normal
        critical value (levels through 0.95) or the largest F that Property (C)
        of [1]_ allows (levels from 0.97). At 0.96 a numerical search determined
        the cutoff. Numerical integration checked the rejection probability
        over a grid of nuisance parameters. This does not prove a uniform size
        bound.

        This method does not define p-values. The coefficient
        estimate, reported standard error and conventional inference are not
        changed.

        .. versionadded:: 7.2

        References
        ----------
        .. [1] Lee, D. S., J. McCrary, M. J. Moreira, and J. Porter (2022).
           "Valid t-Ratio Inference for IV." American Economic Review,
           112(10), 3260-3290. https://doi.org/10.1257/aer.20211063.
           Author version: https://eml.berkeley.edu/~jmccrary/LMMP_2_15_22.pdf.
        """
        if (
            self.method != "IV-2SLS"
            or self.model.endog.shape[1] != 1
            or self.model.instruments.shape[1] != 1
        ):
            raise ValueError(
                "tF inference requires IV2SLS with one endogenous regressor "
                "and one excluded instrument."
            )
        if self.debiased or type(self._cov_estimator) not in (
            HomoskedasticCovariance,
            HeteroskedasticCovariance,
            ClusteredCovariance,
            KernelCovariance,
        ):
            raise ValueError(
                "tF inference requires unadjusted, robust, clustered or kernel covariance "
                "with debiased=False."
            )
        if (self.model.weights.ndarray != 1).any():
            raise ValueError("tF inference does not support nonconstant weights.")

        name = self.model.endog.cols[0]
        first_stage = self.first_stage.individual[str(name)]
        check = getattr(first_stage._cov_estimator, "_psd_check", None)
        if check is not None and check.negative[-1]:
            # Setting the negative eigenvalues to zero makes F arbitrarily large
            raise ValueError(
                "tF inference requires a positive first-stage variance of the "
                "instrument, but its two-way clustered estimate is negative."
            )
        estimate = float(self.params.iloc[-1])
        first_t = float(first_stage.tstats.iloc[-1])
        critical = _tf_critical_value(first_t * first_t, level)
        half_width = critical * float(self.std_errors.iloc[-1])
        return DataFrame(
            [[estimate - half_width, estimate + half_width]],
            index=self.params.index[-1:],
            columns=["lower", "upper"],
        )

    def anderson_rubin_wald(
        self, value: float | linearmodels.typing.data.ArrayLike | None = None
    ) -> InvalidTestStatistic | WaldTestStatistic:
        r"""
        Anderson-Rubin Wald test of endogenous-regressor coefficients.

        Parameters
        ----------
        value : float or array_like, optional
            Hypothesized coefficients on the endogenous regressors, in the order
            of ``model.endog.cols``. A scalar is accepted when there is one
            endogenous regressor. A Series is aligned by endogenous-regressor name.
            The default is a vector of zeros.

        Returns
        -------
        WaldTestStatistic or InvalidTestStatistic
            Test statistic, p-value, distribution and null hypothesis. An
            InvalidTestStatistic is returned if the model has no endogenous
            regressors, or if the covariance of the instrument coefficients is
            not positive definite.

        Raises
        ------
        KeyError
            If a Series does not contain exactly the endogenous-regressor names.
        ValueError
            If ``value`` has the wrong shape or contains a non-finite value.

        See Also
        --------
        anderson_rubin
            LIML-kappa test of overidentifying restrictions.
        first_stage
            Results for diagnosing instrument relevance.
        wald_test
            Wald test of linear restrictions on the fitted IV coefficients.

        Notes
        -----
        For a hypothesized coefficient vector :math:`\beta_0`, the test fits

        .. math::

           y - Y\beta_0 = X\gamma + Z\delta + e

        and tests :math:`H_0:\delta=0`, where :math:`Z` contains the excluded
        instruments. The test is valid whatever the strength of the instruments
        and uses the covariance estimator used to fit the IV model. Inverting the
        test over a grid of values gives a weak-instrument-robust confidence set.

        The statistic has a :math:`\chi^2_q` distribution, where :math:`q` is the
        number of excluded instruments. If the model was fit with
        ``debiased=True``, the covariance of the auxiliary regression is debiased
        as well, and the statistic is divided by :math:`q` and has an
        :math:`F_{q,n-k}` distribution, where :math:`k` is the number of exogenous
        regressors and instruments.

        With clustered covariances and ``debiased=True``, the denominator degrees
        of freedom are :math:`n-k`, as in ``f_statistic``; Stata's ivreg2 reports
        the same statistic for its AR F test but uses :math:`G-1`, where :math:`G`
        is the number of clusters.

        The test is not available for ``IVGMMResults``. ``extra_df``, if it was
        passed to ``fit``, is not used, as in ``wooldridge_regression``.

        .. versionadded:: 7.2
        """
        name = "Anderson-Rubin Wald test"
        endog_names = list(self.model.endog.cols)
        nendog = len(endog_names)
        if nendog == 0:
            return InvalidTestStatistic(
                "Model contains no endogenous regressors; the Anderson-Rubin "
                "Wald test is not defined.",
                name=name,
            )
        if value is None:
            value_arr = zeros(nendog)
        elif isinstance(value, Series):
            if not value.index.is_unique:
                raise KeyError("value must have unique endogenous-regressor names")
            missing = [name for name in endog_names if name not in value.index]
            unknown = [name for name in value.index if name not in endog_names]
            if missing or unknown:
                raise KeyError(
                    "value names must match the endogenous regressors; "
                    f"missing={missing}, unknown={unknown}"
                )
            value_arr = asarray(value.reindex(endog_names), dtype=float)
        else:
            value_arr = asarray(value, dtype=float)
            if value_arr.ndim == 0:
                value_arr = value_arr.reshape(1)

        if value_arr.ndim != 1 or value_arr.shape[0] != nendog:
            raise ValueError(
                f"value must contain {nendog} coefficient value(s), one for each "
                "endogenous regressor"
            )
        if not bool(asarray(isfinite(value_arr)).all()):
            raise ValueError("value must contain only finite coefficient values")

        from linearmodels.iv.model import _OLS

        y0 = (
            self.model.dependent.ndarray - self.model.endog.ndarray @ value_arr[:, None]
        )
        q = self._jive_basis
        if q is not None:
            # The first columns of Q span the weighted exog, so the joint
            # restriction on the remaining coefficients is unchanged.
            mod = _OLS(y0 * self.model._sqrt_weights, q)
        else:
            exog_instr = DataFrame(
                c_[self.model.exog.ndarray, self.model.instruments.ndarray],
                columns=self.model.exog.cols + self.model.instruments.cols,
            )
            mod = _OLS(y0, exog_instr, weights=self.model.weights)
        with warnings.catch_warnings():
            # A two-way clustered covariance that is not positive semi-definite
            # makes the test invalid below, which says so
            warnings.simplefilter("ignore", NegativeVarianceWarning)
            res = mod.fit(
                cov_type=self.cov_type,
                method=self._numerical_method,
                **self.cov_config,
            )
        ninstr = self.model.instruments.shape[1]
        params = asarray(res.params.to_numpy()[-ninstr:], dtype=float)
        cov = res.cov.to_numpy()[-ninstr:, -ninstr:]
        # Positive definiteness is tested on the correlation matrix so that the
        # tolerance does not depend on the units of the instruments.
        variances = diag(cov)
        positive_definite = bool(isfinite(cov).all() and (variances > 0).all())
        if positive_definite:
            std = sqrt(variances)
            eigenvalues = eigvalsh(cov / outer(std, std))
            # The covariance is singular if there are fewer clusters than
            # instruments, and rounding leaves eigenvalues of up to about 50 eps,
            # so the tolerance is well above eps. Valid covariances are far above it.
            positive_definite = bool(eigenvalues[0] > 1e-10 * eigenvalues[-1])
        if not positive_definite:
            return InvalidTestStatistic(
                "The covariance of the instrument coefficients is not positive "
                "definite, so the statistic is not defined.",
                name=name,
            )
        stat = float(params.T @ inv(cov) @ params)

        df_denom = None
        if self.debiased:
            stat /= ninstr
            df_denom = res.df_resid
        null = f"Coefficients on the endogenous variables are {value_arr.tolist()}"
        return WaldTestStatistic(stat, null, ninstr, df_denom=df_denom, name=name)

    def _has_zero_residuals(self, resids: ndarray) -> bool:
        resid_ss = float(squeeze(resids.T @ resids))
        wy = self.model._wy
        y_ss = float(squeeze(wy.T @ wy))
        return total_ss_is_zero(resid_ss, y_ss, resids.shape[0])

    @cached_property
    def sargan(self) -> InvalidTestStatistic | WaldTestStatistic:
        r"""
        Sargan test of overidentifying restrictions.

        Returns
        -------
        WaldTestStatistic or InvalidTestStatistic
            Object containing test statistic, p-value, distribution and null.
            An InvalidTestStatistic is returned if the model does not have more
            instruments than endogenous variables or if the model residuals are
            zero.

        See Also
        --------
        wooldridge_overid
            Test of the overidentifying restrictions that is robust to
            heteroskedasticity.

        Notes
        -----
        Requires more instruments than endogenous variables.

        The test assumes that the errors are homoskedastic. It does not use the
        covariance estimator that was used to fit the model, so it is the same
        for every ``cov_type``.

        Tests the ratio of re-projected IV regression residual variance to
        variance of the IV residuals.

        .. math ::

          n(1-\hat{\epsilon}^{\prime}M_{Z}\hat{\epsilon}/
          \hat{\epsilon}^{\prime}\hat{\epsilon})\sim\chi_{v}^{2}

        where :math:`M_{z}` is the annihilator matrix where z is the set of
        instruments and :math:`\hat{\epsilon}` are the residuals from the IV
        estimator.  The degree of freedom is the difference between the number
        of instruments and the number of endogenous regressors.

        .. math ::

          v = n_{instr} - n_{endog}
        """
        z = self.model.instruments.ndarray
        nobs, ninstr = z.shape
        nendog = self.model.endog.shape[1]
        name = "Sargan's test of overidentification"
        if ninstr - nendog == 0:
            return InvalidTestStatistic(
                "Test requires more instruments than endogenous variables.",
                name=name,
            )

        eps = self.wresids.to_numpy()[:, None]
        if self._has_zero_residuals(eps):
            return InvalidTestStatistic(_ZERO_RESIDUALS, name=name)
        u = eps - self._project_on_instruments(eps)
        stat = nobs * (1 - (u.T @ u) / (eps.T @ eps)).squeeze()
        null = "The model is not overidentified."

        return WaldTestStatistic(stat, null, ninstr - nendog, name=name)

    @cached_property
    def basmann(self) -> InvalidTestStatistic | WaldTestStatistic:
        r"""
        Basmann's test of overidentifying restrictions.

        Returns
        -------
        WaldTestStatistic or InvalidTestStatistic
            Object containing test statistic, p-value, distribution and null.
            An InvalidTestStatistic is returned if the model does not have more
            instruments than endogenous variables or if the model residuals are
            zero.

        See Also
        --------
        wooldridge_overid
            Test of the overidentifying restrictions that is robust to
            heteroskedasticity.

        Notes
        -----
        Requires more instruments than endogenous variables.

        The test assumes that the errors are homoskedastic. It does not use the
        covariance estimator that was used to fit the model, so it is the same
        for every ``cov_type``.

        The test is a small-sample version of Sargan's test that has the same
        distribution. With :math:`s` the Sargan statistic,

        .. math ::

          s (n - n_{exog} - n_{instr}) / (n - s) \sim \chi^2_{v}

        where :math:`n_{instr}` is the number of instruments, :math:`n_{exog}`
        is the number of exogenous regressors and :math:`n_{endog}` is the
        number of endogenous regressors.  The degree of freedom is the
        difference between the number of instruments and the number of
        endogenous regressors.

        .. math ::

          v = n_{instr} - n_{endog}
        """
        mod = self.model
        ninstr = mod.instruments.shape[1]
        nobs, nendog = mod.endog.shape
        nz = mod._z.shape[1]
        name = "Basmann's test of overidentification"
        if ninstr - nendog == 0:
            return InvalidTestStatistic(
                "Test requires more instruments than endogenous variables.",
                name=name,
            )
        sargan_test = self.sargan
        if isinstance(sargan_test, InvalidTestStatistic):
            return InvalidTestStatistic(sargan_test._reason, name=name)
        s = sargan_test.stat
        stat = s * (nobs - nz) / (nobs - s)
        return WaldTestStatistic(stat, sargan_test.null, sargan_test.df, name=name)

    def _endogeneity_setup(
        self, variables: str | list[str] | None = None
    ) -> tuple[ndarray, ndarray, ndarray, int, int, int, int]:
        """Setup function for some endogeneity iv."""
        if isinstance(variables, str):
            variables = [variables]
        elif variables is not None and not isinstance(variables, list):
            raise TypeError("variables must be a str or a list of str.")

        nobs = self.model.dependent.shape[0]
        w = self.model._sqrt_weights
        e2 = asarray(self.wresids.to_numpy())
        nendog, nexog = self.model.endog.shape[1], self.model.exog.shape[1]
        if variables is None:
            assumed_exog = self.model.endog.ndarray
            aug_exog = c_[self.model.exog.ndarray, assumed_exog]
            still_endog = empty((nobs, 0))
        else:
            assert isinstance(variables, list)
            assumed_exog = self.model.endog.pandas[variables].to_numpy()
            ex = [c for c in self.model.endog.cols if c not in variables]
            still_endog = self.model.endog.pandas[ex].to_numpy()
            aug_exog = c_[self.model.exog.ndarray, assumed_exog]
        ntested = assumed_exog.shape[1]

        from linearmodels.iv.model import IV2SLS, _Diagnostic2SLS

        jive = self._jive_basis is not None
        tsls = _Diagnostic2SLS if jive else IV2SLS
        mod = tsls(
            self.model.dependent,
            aug_exog,
            still_endog,
            self.model.instruments,
            weights=self.model.weights,
        )
        method: Literal["pinv", "qr"] = "qr" if jive else self._numerical_method
        e0 = mod.fit(method=method).wresids.to_numpy()[:, None]
        if jive:
            # The auxiliary fit already factored [exog, assumed_exog, instruments].
            q = mod._qr_z_basis
            assert q is not None
            e1 = q @ (q.T @ e0)
        else:
            z1 = c_[self.model._wz, assumed_exog * w]
            e1 = proj(e0, z1, method=method)
        e2 = self._project_on_instruments(e2)
        return e0, e1, e2, nobs, nexog, nendog, ntested

    def durbin(self, variables: str | list[str] | None = None) -> WaldTestStatistic:
        r"""
        Compute Durbin's test of exogeneity.

        Parameters
        ----------
        variables : str or list of str, optional
            Name or list of names of the endogenous regressors to test for
            exogeneity.  If not provided, all endogenous regressors are jointly
            tested.

        Returns
        -------
        WaldTestStatistic
            Object containing test statistic, p-value, distribution and null.

        Raises
        ------
        TypeError
            If ``variables`` is not a str or a list of str.
        KeyError
            If a name in ``variables`` is not an endogenous regressor.

        See Also
        --------
        wooldridge_regression
            Test of exogeneity that uses the covariance estimator that was
            used to fit the model.
        wooldridge_score
            Test of exogeneity that is robust to heteroskedasticity.

        Notes
        -----
        The test assumes that the errors are homoskedastic. It does not use the
        covariance estimator that was used to fit the model, so it is the same
        for every ``cov_type``.

        Test statistic is difference between sum of squared OLS and sum of
        squared IV residuals where each set of residuals has been projected
        onto the set of instruments in the IV model.

        Start by defining

        .. math ::

          \delta & = \hat{\epsilon}'_e P_{[z,w]} \hat{\epsilon}_e -
                     \hat{\epsilon}'_c P_{z} \hat{\epsilon}_c

        where :math:`\hat{\epsilon}_e` are the regression residuals from a
        model where ``variables`` are treated as exogenous,
        :math:`\hat{\epsilon}_c` are the regression residuals from the model
        leaving ``variables`` as endogenous, :math:`P_{[z,w]}` is a projection
        matrix onto the exogenous variables and instruments (`z`) as well as
        ``variables``, and :math:`P_{z}` is a projection matrix only onto `z`.

        The test statistic is then

        .. math ::

            \delta / (\hat{\epsilon}'_e\hat{\epsilon}_e) / n \sim \chi^2_{q}

        where :math:`q` is the number of variables tested.
        """
        e0, e1, e2, nobs, _, _, ntested = self._endogeneity_setup(variables)
        if variables is None:
            null = "All endogenous variables are exogenous"
        else:
            variable_lst = [variables] if isinstance(variables, str) else variables
            null = "Variables {} are exogenous".format(", ".join(variable_lst))

        stat = e1.T @ e1 - e2.T @ e2
        stat /= (e0.T @ e0) / nobs

        name = "Durbin test of exogeneity"
        df = ntested
        return WaldTestStatistic(float(squeeze(stat)), null, df, name=name)

    def wu_hausman(self, variables: str | list[str] | None = None) -> WaldTestStatistic:
        r"""
        Wu-Hausman test of exogeneity.

        Parameters
        ----------
        variables : str or list of str, optional
            Name or list of names of the endogenous regressors to test for
            exogeneity.  If not provided, all endogenous regressors are jointly
            tested.

        Returns
        -------
        WaldTestStatistic
            Object containing test statistic, p-value, distribution and null.

        Raises
        ------
        TypeError
            If ``variables`` is not a str or a list of str.
        KeyError
            If a name in ``variables`` is not an endogenous regressor.

        See Also
        --------
        wooldridge_regression
            Test of exogeneity that uses the covariance estimator that was
            used to fit the model.
        wooldridge_score
            Test of exogeneity that is robust to heteroskedasticity.

        Notes
        -----
        The test assumes that the errors are homoskedastic. It does not use the
        covariance estimator that was used to fit the model, so it is the same
        for every ``cov_type``.

        Test statistic is difference between sum of squared OLS and sum of
        squared IV residuals where each set of residuals has been projected
        onto the set of instruments in the IV model.

        Start by defining

        .. math ::

          \delta & = \hat{\epsilon}'_e P_{[z,w]} \hat{\epsilon}_e -
                     \hat{\epsilon}'_c P_{z} \hat{\epsilon}_c

        where :math:`\hat{\epsilon}_e` are the regression residuals from a
        model where ``variables`` are treated as exogenous,
        :math:`\hat{\epsilon}_c` are the regression residuals from the model
        leaving ``variables`` as endogenous, :math:`P_{[z,w]}` is a projection
        matrix onto the exogenous variables and instruments (`z`) as well as
        ``variables``, and :math:`P_{z}` is a projection matrix only onto `z`.

        The test statistic is then

        .. math ::

            \frac{\delta / q}{(\hat{\epsilon}'_e\hat{\epsilon}_e - \delta) / v}

        where :math:`q` is the number of variables tested,
        :math:`v = n - n_{endog} - n_{exog} - q`. The test statistic has a
        :math:`F_{q, v}` distribution.
        """
        e0, e1, e2, nobs, nexog, nendog, ntested = self._endogeneity_setup(variables)
        if variables is None:
            null = "All endogenous variables are exogenous"
        else:
            variable_lst = [variables] if isinstance(variables, str) else variables
            null = "Variables {} are exogenous".format(", ".join(variable_lst))

        df = ntested
        df_denom = nobs - nexog - nendog - ntested
        delta = e1.T @ e1 - e2.T @ e2
        stat = delta / df
        stat /= (e0.T @ e0 - delta) / df_denom
        stat = float(squeeze(stat))

        name = "Wu-Hausman test of exogeneity"
        return WaldTestStatistic(stat, null, df, df_denom, name=name)

    @cached_property
    def wooldridge_score(self) -> InvalidTestStatistic | WaldTestStatistic:
        r"""
        Wooldridge's score test of exogeneity.

        Returns
        -------
        WaldTestStatistic or InvalidTestStatistic
            Object containing test statistic, p-value, distribution and null.
            An InvalidTestStatistic is returned if the model residuals are zero.

        Notes
        -----
        Wooldridge's test examines whether there is correlation between the
        errors produced when the endogenous variable are treated as
        exogenous so that the model can be fit by OLS, and the component of
        the endogenous variables that cannot be explained by the instruments.

        The test is implemented using a regression,

        .. math ::

          1 = \gamma_1 \hat{\epsilon}_1 \hat{v}_{1,i} + \ldots
            + \gamma_p \hat{\epsilon}_1 \hat{v}_{p,i} + \eta_i

        where :math:`\hat{v}_{j,i}` is the residual from regressing endogenous
        variable :math:`x_j` on the exogenous variables and instruments.

        The test is a :math:`n\times R^2 \sim \chi^2_{p}`.

        Implemented using the expression in Wooldridge (2002), Eq. 6.19
        """
        from linearmodels.iv.model import _OLS

        w = self.model._sqrt_weights
        method = self._numerical_method
        e = annihilate(self.model._wy, self.model._wx, method=method)
        nobs = e.shape[0]
        name = "Wooldridge's score test of exogeneity"
        if self._has_zero_residuals(e):
            return InvalidTestStatistic(_ZERO_RESIDUALS, name=name)
        endog = self.model.endog.ndarray * w
        r = endog - self._project_on_instruments(endog)
        r = annihilate(r, self.model._wx, method=method)
        res = _OLS(ones((nobs, 1)), r * e).fit(cov_type="unadjusted", method=method)
        stat = res.nobs - res.resid_ss
        df = self.model.endog.shape[1]
        null = "Endogenous variables are exogenous"
        return WaldTestStatistic(stat, null, df, name=name)

    @cached_property
    def wooldridge_regression(self) -> WaldTestStatistic:
        r"""
        Wooldridge's regression test of exogeneity.

        Returns
        -------
        WaldTestStatistic
            Object containing test statistic, p-value, distribution and null.

        Notes
        -----
        Wooldridge's test examines whether there is correlation between the
        components of the endogenous variables that cannot be explained by
        the instruments and the OLS regression residuals.

        The test is implemented as an OLS where

        .. math ::

          y_i = x_{1i}\beta_i + x_{2i}\beta_2 + \hat{e}_i\gamma + \epsilon_i

        where :math:`x_{1i}` are the exogenous regressors, :math:`x_{2i}` are
        the  endogenous regressors and :math:`\hat{e}_{i}` are the residuals
        from regressing the endogenous variables on the exogenous variables
        and instruments. The null is :math:`\gamma=0` and is implemented
        using a Wald test.  The covariance estimator used in the test is
        identical to the covariance estimator used with ``fit``.
        """
        from linearmodels.iv.model import _OLS

        w = self.model._sqrt_weights
        # The first-stage residuals are computed on the weighted data. They are
        # divided by the root weights since _OLS applies the weights again
        # when it forms its own weighted regressors.
        method = self._numerical_method
        endog = self.model.endog.ndarray * w
        r = (endog - self._project_on_instruments(endog)) / w
        augx = c_[self.model._x, r]
        mod = _OLS(self.model.dependent, augx, weights=self.model.weights)
        res = mod.fit(cov_type=self.cov_type, method=method, **self.cov_config)
        norig = self.model._x.shape[1]
        test_params = asarray(res.params.to_numpy()[norig:], dtype=float)
        test_cov = res.cov.to_numpy()[norig:, norig:]
        stat = test_params.T @ inv(test_cov) @ test_params
        df = len(test_params)
        null = "Endogenous variables are exogenous"
        name = "Wooldridge's regression test of exogeneity"
        return WaldTestStatistic(stat, null, df, name=name)

    @cached_property
    def wooldridge_overid(self) -> InvalidTestStatistic | WaldTestStatistic:
        r"""
        Wooldridge's score test of overidentification.

        Returns
        -------
        WaldTestStatistic or InvalidTestStatistic
            Object containing test statistic, p-value, distribution and null.
            An InvalidTestStatistic is returned if the model does not have more
            instruments than endogenous variables or if the model residuals are
            zero.

        Notes
        -----
        Wooldridge's test examines whether there is correlation between the
        model residuals and the component of the instruments that is
        orthogonal to the endogenous variables. Define :math:`\tilde{z}`
        to be the residuals of the instruments regressed on the exogenous
        variables and the first-stage fitted values of the endogenous
        variables.  The test is computed as a regression

        .. math ::

          1 = \gamma_1 \hat{\epsilon}_i \tilde{z}_{i,1} + \ldots +
              \gamma_q \hat{\epsilon}_i \tilde{z}_{i,q}

        where :math:`q = n_{instr} - n_{endog}`.  The test is a
        :math:`n\times R^2 \sim \chi^2_{q}`.

        The order of the instruments does not affect this test.
        """
        from linearmodels.iv.model import _OLS

        exog, endog = self.model.exog, self.model.endog
        instruments = self.model.instruments
        nobs, nendog = endog.shape
        ninstr = instruments.shape[1]
        name = "Wooldridge's score test of overidentification"
        if ninstr - nendog == 0:
            return InvalidTestStatistic(
                "Test requires more instruments than endogenous variables.",
                name=name,
            )

        eps = self.wresids.to_numpy()[:, None]
        if self._has_zero_residuals(eps):
            return InvalidTestStatistic(_ZERO_RESIDUALS, name=name)

        w = self.model._sqrt_weights
        method = self._numerical_method
        endog_hat = self._project_on_instruments(endog.ndarray * w)
        df = ninstr - nendog
        basis = self._jive_basis
        if basis is not None:
            z = basis[:, exog.shape[1] :]
        else:
            z = instruments.ndarray * w
        z_res = annihilate(z, c_[exog.ndarray * w, endog_hat], method=method)
        # Orthonormal basis of the df-dimensional orthogonal complement avoids
        # depending on column order when leading instruments lie in span(exog, endog_hat).
        q_res = svd(z_res, full_matrices=False)[0][:, :df]
        test_functions = q_res * eps
        res = _OLS(ones((nobs, 1)), test_functions).fit(
            cov_type="unadjusted", method=method
        )

        stat = res.nobs * res.rsquared
        null = "Model is not overidentified."
        return WaldTestStatistic(stat, null, df, name=name)

    @cached_property
    def anderson_rubin(self) -> InvalidTestStatistic | WaldTestStatistic:
        r"""
        Anderson-Rubin test of overidentifying restrictions.

        Returns
        -------
        WaldTestStatistic or InvalidTestStatistic
            Object containing test statistic, p-value, distribution and null.

        See Also
        --------
        anderson_rubin_wald
            Anderson-Rubin Wald test of the endogenous-regressor coefficients.

        Notes
        -----
        The Anderson-Rubin test examines whether the value of :math:`\kappa`
        computed for the LIML estimator is sufficiently close to one to
        indicate the model is not overidentified. The test statistic is

        .. math ::

          n \ln(\hat{\kappa}) \sim \chi^2_{q}

        where :math:`q = n_{instr} - n_{endog}`.

        The test requires more instruments than endogenous variables, and a
        value of :math:`\kappa`. An ``InvalidTestStatistic`` is returned
        if there are not more instruments, or if :math:`\kappa` could not be
        estimated, which occurs if there are fewer than 1 + the number of
        endogenous regressors observations more than the number of exogenous
        regressors and instruments. See :class:`~linearmodels.iv.model.IVLIML`.

        .. versionchanged:: 7.1

           An ``InvalidTestStatistic`` is returned if :math:`\kappa` could
           not be estimated. The statistic was NaN, or computed from a value of
           :math:`\kappa` that was rounding error.
        """
        nobs, ninstr = self.model.instruments.shape
        nendog = self.model.endog.shape[1]
        name = "Anderson-Rubin test of overidentification"
        if ninstr - nendog == 0:
            return InvalidTestStatistic(
                "Test requires more instruments than endogenous variables.",
                name=name,
            )
        assert self._liml_kappa is not None
        if isnan(self._liml_kappa):
            return InvalidTestStatistic(_KAPPA_UNAVAILABLE, name=name)
        stat = nobs * log(self._liml_kappa)
        df = ninstr - nendog
        null = "The model is not overidentified."
        return WaldTestStatistic(stat, null, df, name=name)

    @cached_property
    def basmann_f(self) -> InvalidTestStatistic | WaldTestStatistic:
        r"""
        Basmann's F test of overidentifying restrictions.

        Returns
        -------
        WaldTestStatistic or InvalidTestStatistic
            Object containing test statistic, p-value, distribution and null.

        Notes
        -----
        Basmann's F test examines whether the value of :math:`\kappa`
        computed for the LIML estimator is sufficiently close to one to
        indicate the model is not overidentified. The test statistic is

        .. math ::

          (\hat{\kappa} - 1) (n - n_{exog} - n_{instr})/q \sim F_{q, n - n_{exog} - n_{instr}}

        where :math:`q = n_{instr} - n_{endog}`.

        The test requires more instruments than endogenous variables, and a
        value of :math:`\kappa`. An ``InvalidTestStatistic`` is returned
        if there are not more instruments, or if :math:`\kappa` could not be
        estimated, which occurs if there are fewer than 1 + the number of
        endogenous regressors observations more than the number of exogenous
        regressors and instruments. See :class:`~linearmodels.iv.model.IVLIML`.

        .. versionchanged:: 7.1

           An ``InvalidTestStatistic`` is returned if :math:`\kappa` could
           not be estimated. The statistic was NaN, or computed from a value of
           :math:`\kappa` that was rounding error.
        """
        nobs, ninstr = self.model.instruments.shape
        nendog, nexog = self.model.endog.shape[1], self.model.exog.shape[1]
        name = "Basmann' F  test of overidentification"
        if ninstr - nendog == 0:
            return InvalidTestStatistic(
                "Test requires more instruments than endogenous variables.",
                name=name,
            )
        df = ninstr - nendog
        df_denom = nobs - (nexog + ninstr)
        assert self._liml_kappa is not None
        if isnan(self._liml_kappa):
            return InvalidTestStatistic(_KAPPA_UNAVAILABLE, name=name)
        stat = (self._liml_kappa - 1) * df_denom / df
        null = "The model is not overidentified."
        return WaldTestStatistic(stat, null, df, df_denom=df_denom, name=name)


class IVGMMResults(_CommonIVResults):
    """
    Results from GMM estimation of IV models.

    Parameters
    ----------
    results : dict of str to object
        A dictionary of results from the model estimation.
    model : IVGMM or IVGMMCUE
        The model used to estimate parameters.
    """

    def __init__(
        self, results: dict[str, Any], model: linearmodels.iv.model._IVGMMBase
    ):
        super().__init__(results, model)
        self._weight_mat = results["weight_mat"]
        self._weight_type = results["weight_type"]
        self._weight_config = results["weight_config"]
        self._iterations = results["iterations"]
        self._j_stat = results["j_stat"]
        self._centered_j_stat = results["centered_j_stat"]

    @property
    def weight_matrix(self) -> linearmodels.typing.data.Float64Array:
        """Weight matrix used in the final-step GMM estimation."""
        return self._weight_mat

    @property
    def iterations(self) -> int:
        """Iterations used in GMM estimation."""
        return self._iterations

    @property
    def weight_type(self) -> str:
        """Weighting matrix method used in estimation."""
        return self._weight_type

    @property
    def weight_config(self) -> dict[str, Any]:
        """
        Weighting matrix configuration used in estimation.

        Notes
        -----
        The keys depend on ``weight_type``. For a kernel weight matrix,
        ``bandwidth`` is the bandwidth used to compute the final weight
        matrix, which is not None even if it was selected automatically. The
        configuration can be passed to a new model along with ``weight_type``
        to create a model with the same type of weight matrix estimator.
        """
        return self._weight_config

    @property
    def j_stat(self) -> InvalidTestStatistic | WaldTestStatistic:
        r"""
        J-test of overidentifying restrictions.

        Returns
        -------
        WaldTestStatistic or InvalidTestStatistic
            J statistic  test of overidentifying restrictions.
            An InvalidTestStatistic is returned if the estimate of the
            covariance of the moment conditions that was inverted to compute
            the weight matrix is singular. This can only happen at the final
            estimates of IVGMMCUE, since IVGMM and IVGMMCUE raise a
            ValueError if it is singular, which is the case if there are too
            few clusters.

        Notes
        -----
        The J statistic tests whether the moment conditions are sufficiently
        close to zero to indicate that the model is not overidentified. The
        statistic is defined as

        .. math ::

          n \bar{g}'W^{-1}\bar{g} \sim \chi^2_q

        where :math:`\bar{g} = n^{-1}\sum \hat{\epsilon}_i z_i` where
        :math:`z_i` includes both the exogenous variables and instruments and
        :math:`\hat{\epsilon}_i` are the model residuals. :math:`W` is a consistent
        estimator of the variance of :math:`\sqrt{n}\bar{g}`. The degree of
        freedom is :math:`q = n_{instr} - n_{endog}`.

        The statistic is not defined if the estimate of the covariance of the
        moment conditions that is inverted to compute the weight matrix is
        singular. A clustered estimate that uses G clusters has rank at most
        G, and at most G - 1 if the moment conditions are centered (``center``
        is True), because the centered cluster sums add to zero. There have to
        be at least as many clusters as moment conditions, and more if they are
        centered. The rank of a kernel or robust estimate is bounded in the
        same way by the number of observations. Whether the estimate is
        singular does not depend on the units in which the variables are
        measured.

        ``IVGMM.fit`` raises a ``ValueError`` if the estimate is singular in
        any step, and ``IVGMMCUE.fit`` raises one if it is singular at the
        first step estimates, since the weight matrix and the objective
        function are not defined. The statistic is invalid only if the
        estimate of ``IVGMMCUE`` is singular at its final estimates and not at
        the first step estimates.
        """
        return self._j_stat

    @property
    def centered_j_stat(self) -> InvalidTestStatistic | WaldTestStatistic:
        r"""
        J-test of overidentifying restrictions using a centered moment covariance.

        Returns
        -------
        WaldTestStatistic or InvalidTestStatistic
            J statistic test of overidentifying restrictions that uses a
            covariance of the moment conditions that has been centered.
            An InvalidTestStatistic is returned if that covariance is
            singular, which can happen if there are too few clusters.

        Notes
        -----
        The statistic is defined as

        .. math ::

          n \bar{g}'\hat{S}_c^{-1}\bar{g} \sim \chi^2_q

        where :math:`\bar{g} = n^{-1}\sum \hat{\epsilon}_i z_i`,
        :math:`z_i` includes both the exogenous variables and instruments,
        :math:`\hat{\epsilon}_i` are the model residuals and the degree of
        freedom is :math:`q = n_{instr} - n_{endog}`. :math:`\hat{S}_c` is the
        estimator of the variance of :math:`\sqrt{n}\bar{g}` selected by
        ``weight_type`` and ``weight_config``, applied to the centered moment
        conditions :math:`g_i - \bar{g}` and evaluated at the final parameter
        estimates. For ``weight_type="robust"`` it is

        .. math ::

          \hat{S}_c = n^{-1}\sum_{i=1}^{n}(g_i - \bar{g})(g_i - \bar{g})'

        :math:`\hat{S}_c` and the :math:`W` of :attr:`j_stat` estimate the same
        quantity when the model is correctly specified, and so the
        statistics have the same asymptotic :math:`\chi^2_q` null
        distribution. If the model is misspecified, :math:`E[g_i] \neq 0`,
        both statistics are consistent tests and grow at rate :math:`n`, but
        the uncentered estimator also contains :math:`\bar{g}\bar{g}'`. When
        it is evaluated using weights from the final parameter estimates, as
        in iterated GMM, this bounds the J statistic by :math:`n`, however
        large the violation of the moment conditions, whereas the centered
        statistic is not bounded. For ``weight_type="robust"`` and converged
        iterated GMM, the two are related by
        :math:`n \bar{g}'\hat{S}_c^{-1}\bar{g} = J / (1 - J / n)`, where
        :math:`J` is the statistic in :attr:`j_stat`. This relationship is
        :math:`J / (1 - s J / n)` if the estimator is scaled by
        :math:`s = n / (n - k)` because ``debiased`` is ``True``. The
        difference matters when :math:`J / n` is not small.

        Centering has no effect when ``weight_type`` is "unadjusted",
        since that estimator uses the residual variance about its mean, and
        the statistic then coincides with :attr:`j_stat` up to the step of
        the estimation at which the weight matrix is evaluated.
        It also has no effect in :class:`~linearmodels.iv.model.IVGMMCUE`
        models unless ``center=False`` was set.

        In a weighted model the moment conditions are
        :math:`w_i z_i \hat{\epsilon}_i`, where :math:`w_i` are the weights of
        the model, as in :attr:`j_stat`. The statistic and the test of whether
        the covariance is singular do not depend on the units in which the
        variables are measured.

        References
        ----------
        Hall, A. R. (2000). Covariance matrix estimation and the power of the
        overidentifying restrictions test. *Econometrica*, 68(6), 1517-1528.

        Hansen, B. E. and Lee, S. (2021). Inference for iterated GMM under
        misspecification. *Econometrica*, 89(3), 1419-1447. Theorem 1 and
        Example 1 discuss the centered weight matrix.
        """
        return self._centered_j_stat

    def c_stat(
        self, variables: list[str] | str | None = None
    ) -> InvalidTestStatistic | WaldTestStatistic:
        r"""
        C-test of endogeneity.

        Parameters
        ----------
        variables : str or list of str, optional
            Name or list of names of the endogenous regressors to test for
            exogeneity.  If not provided, all endogenous regressors are jointly
            tested.

        Returns
        -------
        WaldTestStatistic or InvalidTestStatistic
            Object containing test statistic, p-value, distribution and null.
            An InvalidTestStatistic is returned if the covariance of the
            moment conditions of the first model is singular, which can happen
            if there are too few clusters.

        Raises
        ------
        TypeError
            If ``variables`` is not a str or a list of str.
        KeyError
            If a name in ``variables`` is not an endogenous regressor.

        Notes
        -----
        The C statistic is the difference between the J statistics of two GMM
        estimates of the model, where one or more of the endogenous variables
        are assumed to be exogenous in the first.  Both J statistics use the
        same estimate of the covariance of the moment conditions.  Using a
        common covariance estimate is required for the C statistic to be
        non-negative.

        The first model treats the tested variables as exogenous.  Its moment
        conditions are the exogenous variables, the tested variables and the
        instruments.  The model would be relatively efficient if the
        assumption were true, and two quantities are computed, the J
        statistic, :math:`J_e`, and the estimated covariance of the moment
        conditions, :math:`S_e`, which is the inverse of the weight matrix
        :math:`W_e` used to compute the efficient estimate.

        The moment conditions of the original model, the exogenous variables
        and the instruments, are a subset of the moment conditions in the
        first model.  Let :math:`S_{e,c}` be the sub-matrix of :math:`S_e`
        that contains the rows and columns of the original moment conditions,
        which excludes those for the tested variables.  The second J
        statistic, :math:`J_c`, is computed using the weight matrix
        :math:`S_{e,c}^{-1}` and parameters that are estimated from the
        original moment conditions using this weight matrix.  Note that this
        is not the same as the sub-matrix of :math:`W_e`.

        The test statistic is then

        .. math ::

          J_e - J_c \sim \chi^2_{m}

        where :math:`m` is the number of variables whose exogeneity is being
        tested.  If the original model is just identified, :math:`J_c=0` and
        the C statistic is the J statistic of the first model.

        The covariance of the moment conditions in the first model is
        estimated using the same ``weight_type`` and weight configuration as
        the model that the statistic is computed from, e.g., clustered or
        kernel, so that the statistic is valid under the same assumptions
        about the moment conditions.

        The first model has a moment condition for each tested variable that
        the model does not have. The estimate of the covariance of its moment
        conditions has to be nonsingular, and the statistic is invalid if it is
        not. A clustered estimate that uses G clusters has rank at most G, and
        at most G - 1 if the moment conditions are centered (``center`` is
        True), because the centered cluster sums add to zero. There have to be
        at least as many clusters as moment conditions in the first model, and
        more if they are centered. The rank of a kernel or robust estimate is
        bounded in the same way by the number of observations.

        See Hayashi (2000), pp. 218-221 and 232-234, or Baum, Schaffer and
        Stillman (2003), section 4.4, for details.
        """
        dependent, instruments = self.model.dependent, self.model.instruments
        exog, endog = self.model.exog, self.model.endog
        if variables is None:
            exog_e = c_[exog.ndarray, endog.ndarray]
            nobs = exog_e.shape[0]
            endog_e = empty((nobs, 0))
            null = "All endogenous variables are exogenous"
        else:
            if isinstance(variables, list):
                variable_lst = variables
            elif isinstance(variables, str):
                variable_lst = [variables]
            else:
                raise TypeError("variables must be a str or a list of str.")
            exog_e = c_[exog.ndarray, endog.pandas[variable_lst].to_numpy()]
            ex = [c for c in endog.pandas if c not in variable_lst]
            endog_e = endog.pandas[ex].to_numpy()
            null = "Variables {} are exogenous".format(", ".join(variable_lst))
        from linearmodels.iv.model import IVGMM, IVGMMCUE

        assert isinstance(self.model, (IVGMM, IVGMMCUE))
        # The covariance of the moment conditions is estimated in the same way
        # as in the model being tested
        mod = IVGMM(
            dependent,
            exog_e,
            endog_e,
            instruments,
            weights=self.model.weights,
            weight_type=self.model._weight_type,
            **self.model._weight_kwargs,
        )
        reason = (
            "The covariance of the moment conditions of the model that treats "
            "the tested variables as exogenous is singular, so the statistic "
            "is not defined. This occurs, for example, when there are too few "
            "clusters, since that model has a moment condition for each tested "
            "variable that this model does not."
        )
        try:
            res_e = mod.fit(cov_type=self.cov_type, **self.cov_config)
        except (LinAlgError, ValueError):
            # The covariance of the moment conditions is singular: fit raises
            # a ValueError, and NumPy raises a LinAlgError if it is exactly
            # singular. LinAlgError is not a ValueError in NumPy 1.x
            return InvalidTestStatistic(reason, name="C-statistic")
        assert isinstance(res_e, IVGMMResults)
        if isinstance(res_e.j_stat, InvalidTestStatistic):
            return InvalidTestStatistic(reason, name="C-statistic")
        j_e = res_e.j_stat.stat

        x = self.model._wx
        y = self.model._wy
        z = self.model._wz
        # The moment conditions of the model above are ordered [exog, tested,
        # instruments], and the original model's are [exog, instruments].
        nexog, ninstr = exog.shape[1], instruments.shape[1]
        ntested = exog_e.shape[1] - nexog
        original = list(range(nexog)) + list(
            range(nexog + ntested, nexog + ntested + ninstr)
        )
        # Use the sub-matrix of the covariance S_e = W_e^{-1}, not of W_e, so
        # that both J statistics are built from the same estimate of S_e
        cov_e = inv(asarray(res_e.weight_matrix))
        weight_mat_c = inv(cov_e[original][:, original])
        params_c = mod.estimate_parameters(x, y, z, weight_mat_c)

        j_c = self.model._j_statistic(params_c, weight_mat_c).stat

        stat = j_e - j_c
        df = exog_e.shape[1] - exog.shape[1]
        return WaldTestStatistic(stat, null, df, name="C-statistic")


AnyResult = Union[IVResults, IVGMMResults, OLSResults]


class IVModelComparison(_ModelComparison):
    """
    Comparison of multiple models.

    Parameters
    ----------
    results : sequence of results or dict of str to results
        Set of results to compare, which are IVResults, IVGMMResults or
        OLSResults.  If a dict, the keys will be used as model names.
    precision : {"tstats", "std_errors", "std-errors", "pvalues"}, optional
        Estimator precision estimator to include in the comparison output. The
        default is "tstats". The names are not case sensitive.
    stars : bool, optional
        Add stars based on the p-value of the coefficient where 1, 2 and
        3-stars correspond to p-values of 10%, 5% and 1%, respectively. The
        default is False.

    Raises
    ------
    TypeError
        If a result is not an IVResults, IVGMMResults or OLSResults.
    ValueError
        If ``precision`` is not supported.
    """

    _supported = (IVResults, IVGMMResults, OLSResults)

    def __init__(
        self,
        results: Sequence[AnyResult] | dict[str, AnyResult],
        *,
        precision: str = "tstats",
        stars: bool = False,
    ):
        super().__init__(results, precision=precision, stars=stars)

    @property
    def rsquared_adj(self) -> Series:
        """
        Sample-size adjusted coefficients of determination (R**2).

        Returns
        -------
        Series
            The adjusted coefficient of determination of each model.

        Notes
        -----
        The value of a model is NaN if its coefficient of determination is not
        defined, i.e., if the total sum of squares is zero, up to rounding error, or
        if the model has as many parameters as observations. See ``rsquared_adj`` of
        the results of the models.
        """
        return self._get_property("rsquared_adj")

    @property
    def estimator_method(self) -> Series:
        """Estimation methods."""
        return self._get_property("_method")

    @property
    def cov_estimator(self) -> Series:
        """Covariance estimator descriptions."""
        return self._get_property("cov_estimator")

    @property
    def summary(self) -> Summary:
        """
        Model estimation summary.

        Returns
        -------
        Summary
            Summary table of model estimation results.

        Notes
        -----
        Supports export to csv, html and latex  using the methods ``summary.as_csv()``,
        ``summary.as_html()`` and ``summary.as_latex()``.
        """
        smry = Summary()
        models = list(self._results.keys())
        title = "Model Comparison"
        stubs = [
            "Dep. Variable",
            "Estimator",
            "No. Observations",
            "Cov. Est.",
            "R-squared",
            "Adj. R-squared",
            "F-statistic",
            "P-value (F-stat)",
        ]
        dep_name: dict[str, str] = {}
        for key in self._results:
            dep_name[key] = str(self._results[key].model.dependent.cols[0])
        dep_names = Series(dep_name)

        vals = concat(
            [
                dep_names,
                self.estimator_method,
                self.nobs,
                self.cov_estimator,
                self.rsquared,
                self.rsquared_adj,
                self.f_statistic,
            ],
            axis=1,
        )
        vals_list = [list(v) for v in vals.T.to_numpy()]
        vals_list[2] = [str(v) for v in vals_list[2]]
        for i in range(4, len(vals_list)):
            vals_list[i] = [_str(v) for v in vals_list[i]]

        params = self.params
        precision = getattr(self, self._precision)
        pvalues = asarray(self.pvalues)
        params_fmt = []
        params_stub: list[str] = []

        for i in range(len(params)):
            formatted_and_starred = []
            for v, pv in zip(params.to_numpy()[i], pvalues[i], strict=False):
                formatted_and_starred.append(add_star(_str(v), pv, self._stars))
            params_fmt.append(formatted_and_starred)
            precision_fmt = []
            for v in precision.to_numpy()[i]:
                v_str = _str(v)
                v_str = f"({v_str})" if v_str.strip() else v_str
                precision_fmt.append(v_str)
            params_fmt.append(precision_fmt)
            params_stub.append(str(params.index[i]))
            params_stub.append(" ")

        vals_tab = table_concat((vals_list, params_fmt))
        stubs = stub_concat((stubs, params_stub))

        all_instr = []
        for key in self._results:
            res = self._results[key]
            all_instr.append(res.model.instruments.cols)
        ninstr = max(map(len, all_instr))
        instruments = []
        instrument_stub = ["Instruments"]
        for i in range(ninstr):
            if i > 0:
                instrument_stub.append("")
            row = []
            for j in range(len(self._results)):
                instr = all_instr[j]
                if len(instr) > i:
                    row.append(instr[i])
                else:
                    row.append("")
            instruments.append(row)
        if instruments:
            vals_tab = table_concat((vals_tab, instruments))
            stubs = stub_concat((stubs, instrument_stub))

        txt_fmt = default_txt_fmt.copy()
        txt_fmt["data_aligns"] = "r"
        txt_fmt["header_align"] = "r"
        table = SimpleTable(
            vals_tab, headers=models, title=title, stubs=stubs, txt_fmt=txt_fmt
        )
        smry.tables.append(table)
        prec_type = self._PRECISION_TYPES[self._precision]
        smry.add_extra_txt([f"{prec_type} reported in parentheses"])
        return smry


def compare(
    results: dict[str, AnyResult] | Sequence[AnyResult],
    *,
    precision: str = "tstats",
    stars: bool = False,
) -> IVModelComparison:
    """
    Compare the results of multiple models.

    Parameters
    ----------
    results : sequence of results or dict of str to results
        Set of results to compare, which are IVResults, IVGMMResults or
        OLSResults.  If a dict, the keys will be used as model names.
    precision : {"tstats", "std_errors", "std-errors", "pvalues"}, optional
        Estimator precision estimator to include in the comparison output. The
        default is "tstats". The names are not case sensitive.
    stars : bool, optional
        Add stars based on the p-value of the coefficient where 1, 2 and
        3-stars correspond to p-values of 10%, 5% and 1%, respectively. The
        default is False.

    Returns
    -------
    IVModelComparison
        The model comparison object.

    Raises
    ------
    TypeError
        If a result is not an IVResults, IVGMMResults or OLSResults.
    ValueError
        If ``precision`` is not supported.
    """
    return IVModelComparison(results, precision=precision, stars=stars)
