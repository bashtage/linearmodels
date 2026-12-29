Confidence intervals with a weak instrument
===========================================

:meth:`~linearmodels.iv.results.IVResults.tf_conf_int` constructs a tF interval
for one endogenous regressor and one excluded instrument. It is
an explicit alternative to the conventional :meth:`~linearmodels.iv.results.IVResults.conf_int`.
It supports IV2SLS with unadjusted, heteroskedasticity-robust, clustered or
kernel (HAC) covariance,
``debiased=False``, and constant observation weights. Other configurations raise
``ValueError``. Included exogenous controls are allowed.

For example, use proximity to a four-year college as an instrument for education:

.. doctest::

    >>> from linearmodels.datasets import card
    >>> from linearmodels.iv import IV2SLS
    >>> data = card.load()
    >>> columns = ["lwage", "educ", "exper", "expersq", "black", "south", "smsa", "nearc4"]
    >>> data = data[columns].dropna()
    >>> formula = "lwage ~ 1 + exper + expersq + black + south + smsa + [educ ~ nearc4]"
    >>> result = IV2SLS.from_formula(formula, data).fit(cov_type="robust", method="qr")
    >>> interval = result.tf_conf_int()
    >>> list(interval.index), list(interval.columns)
    (['educ'], ['lower', 'upper'])
    >>> conventional = result.conf_int().loc["educ"]
    >>> bool(interval.loc["educ", "lower"] <= conventional["lower"])
    True
    >>> bool(interval.loc["educ", "upper"] >= conventional["upper"])
    True
    >>> interval_99 = result.tf_conf_int(level=0.99)
    >>> bool(interval_99.loc["educ", "lower"] < interval.loc["educ", "lower"])
    True
    >>> bool(interval_99.loc["educ", "upper"] > interval.loc["educ", "upper"])
    True

The first-stage statistic is the squared t statistic for the excluded instrument,
using the fitted model's covariance convention. The coefficient and SE are reused.
Neither the original SE nor the conventional p-values and intervals are changed.

The critical values follow Lee, McCrary, Moreira and Porter's
`Valid t-Ratio Inference for IV <https://doi.org/10.1257/aer.20211063>`_.
They are computed from the construction in Appendix B.3 of the
`author manuscript <https://eml.berkeley.edu/~jmccrary/LMMP_2_15_22.pdf>`_
rather than read from its rounded printed tables, and take a few milliseconds
per level, once per session.

``level`` is a confidence level, matching ``conf_int(level=...)``; the default
is 0.95. The supported levels are 0.75, 0.8, 0.85, 0.875, 0.9, 0.925, 0.94,
0.95, 0.96, 0.97, 0.975, 0.98, 0.99, 0.995, 0.998, 0.999, 0.9995 and 0.9999.
Other levels raise ``ValueError``.

The interval is unbounded when the first-stage statistic is at or below the
squared normal critical value for the requested level. At 95% this is about
3.84146, so F between it and 4, where the printed table starts, gives finite
bounds. For F=10 the 95% critical value is about 3.4303537; an estimate of 1
with SE=0.4 therefore gives bounds of approximately [-0.37214, 2.37214]. Above
a level-specific F the critical value stops falling: at 95% this is F of about
104.67, with the normal critical value 1.96, and at 99% the plateau value is
about 2.72549, above the normal 99% critical value of 2.57583.

The critical value stops falling at the F where it reaches the normal
critical value (levels through 0.95) or the largest F that Property (C)
of the paper allows (levels from 0.97). At 0.96 a numerical search determined
the cutoff. Numerical integration checked the rejection probability
over a grid of nuisance parameters. This does not prove a uniform size
bound.

This implementation does not round up as in the printed tables.
It does not compute p-values or guarantee finite-sample
coverage. Instrument validity and the model's other identifying and sampling
assumptions still matter. The newer VtF procedure uses additional information
and can yield shorter intervals; this method implements tF, not VtF. The
existing ``anderson_rubin`` property is a test of overidentification, not a
weak-instrument confidence set for this coefficient.
