"""
Core covariance estimators that the models share.
"""

from typing import NamedTuple

from numpy import (
    add,
    any as npany,
    arange,
    argsort,
    cumsum,
    diag,
    finfo,
    float64,
    lexsort,
    maximum,
    r_,
    sqrt,
    unique,
    where,
)
from numpy.linalg import eigh, eigvalsh
from pandas import isnull

import linearmodels.typing.data


def group_debias_coefficient(clusters: linearmodels.typing.data.IntArray) -> float:
    r"""
    Compute the group debiasing scale.

    Parameters
    ----------
    clusters : ndarray
        One-dimensional array containing cluster group membership.

    Returns
    -------
    float
        The scale to debias.

    Notes
    -----
    The debiasing coefficient is defined

    .. math::

       \frac{g}{g-1}\frac{n-1}{n}

    where g is the number of groups and n is the sample size.
    """
    n = clusters.shape[0]
    ngroups = unique(clusters).shape[0]
    return (ngroups / (ngroups - 1)) * ((n - 1) / n)


def cluster_union(
    clusters: linearmodels.typing.data.IntArray,
) -> linearmodels.typing.data.IntArray:
    """
    Compute a set of clusters that is nested within 2 clusters.

    Parameters
    ----------
    clusters : ndarray
        An array with shape (nobs, 2) of integer values of cluster group
        membership.

    Returns
    -------
    ndarray
        An array with shape (nobs,) of integer cluster group memberships. Two
        observations are in the same group if they are in the same group of both
        columns of ``clusters``.
    """
    sort_keys = lexsort(clusters.T)
    locs = arange(clusters.shape[0])
    lex_sorted = clusters[sort_keys]
    sorted_locs = locs[sort_keys]
    diff = npany(lex_sorted[1:] != lex_sorted[:-1], 1)
    union = cumsum(r_[0, diff])
    resort_locs = argsort(sorted_locs)
    return union[resort_locs]


def clip_negative_eigenvalues(
    cov: linearmodels.typing.data.Float64Array,
) -> linearmodels.typing.data.Float64Array:
    r"""
    Make a symmetric covariance positive semi-definite.

    .. versionadded:: 7.2

    Parameters
    ----------
    cov : ndarray
        Symmetric covariance with shape (k, k).

    Returns
    -------
    ndarray
        The covariance with its negative eigenvalues set to zero. It is `cov`
        if `cov` has no negative eigenvalues.

    Notes
    -----
    The covariance is decomposed as :math:`V = U \Lambda U'` and is replaced by
    :math:`U \Lambda_+ U'`, where :math:`\Lambda_+` sets the negative
    eigenvalues to zero, as in Cameron, Gelbach and Miller (2011).

    References
    ----------
    .. [*] Cameron, A. C., Gelbach, J. B. and Miller, D. L. (2011). "Robust
       Inference With Multiway Clustering". Journal of Business & Economic
       Statistics, 29(2), 238-249.
    """
    eigenvalues, eigenvectors = eigh(cov)
    if not npany(eigenvalues < 0):
        return cov
    out = (eigenvectors * maximum(eigenvalues, 0.0)) @ eigenvectors.T
    return (out + out.T) / 2


def _unit_diagonal(
    cov: linearmodels.typing.data.Float64Array,
) -> linearmodels.typing.data.Float64Array:
    """
    Scale a symmetric covariance so that its eigenvalues do not depend on units.

    The rows and columns are divided by the square roots of the absolute variances,
    so the diagonal of the result is 1, -1 or 0. It is the correlation matrix if all
    variances are positive.
    """
    variances = abs(diag(cov))
    # The row and column of a parameter with a zero variance are not scaled
    scale = 1 / sqrt(where(variances > 0, variances, 1.0))
    return scale[:, None] * cov * scale[None, :]


def _is_psd(cov: linearmodels.typing.data.Float64Array) -> bool:
    """
    Test whether a symmetric covariance is positive semi-definite.

    The eigenvalues are those of the covariance scaled by ``_unit_diagonal``, so the
    test does not depend on the units of the parameters. A negative variance is -1
    on the diagonal of the scaled covariance, so its smallest eigenvalue is at most
    -1. An eigenvalue above -sqrt(eps) is a rounding error of a singular covariance.
    """
    # initial handles a model without parameters, whose covariance is empty
    eigenvalues = eigvalsh(_unit_diagonal(cov))
    return bool(eigenvalues.min(initial=0.0) >= -sqrt(finfo(float64).eps))


def _is_singular(cov: linearmodels.typing.data.Float64Array) -> bool:
    """
    Test whether a symmetric covariance is singular.

    The eigenvalues are those of the covariance scaled by ``_unit_diagonal``, so the
    test does not depend on the units of the parameters. An eigenvalue within
    sqrt(eps) of zero is a rounding error of a zero eigenvalue, which is what a
    covariance whose negative eigenvalues were set to zero has. Whether ``inv``
    raises for such a covariance depends on the LAPACK library.
    """
    eigenvalues = eigvalsh(_unit_diagonal(cov))
    return bool(abs(eigenvalues).min() < sqrt(finfo(float64).eps))


class _PSDCheck(NamedTuple):
    """
    A two-way clustered covariance that is not positive semi-definite.

    Attributes
    ----------
    fixed : bool
        Flag indicating whether its negative eigenvalues were set to zero.
    negative : ndarray
        Boolean array that is True for the parameters whose variances were
        negative before any negative eigenvalues were set to zero.
    """

    fixed: bool
    negative: linearmodels.typing.data.BoolArray


def _two_way_psd(
    cov: linearmodels.typing.data.Float64Array, fix_psd: bool
) -> tuple[linearmodels.typing.data.Float64Array, _PSDCheck | None]:
    """
    Make, or check, a two-way clustered covariance positive semi-definite.

    Parameters
    ----------
    cov : ndarray
        Two-way clustered covariance of the parameters.
    fix_psd : bool
        Flag indicating whether to set the negative eigenvalues of ``cov`` to zero.

    Returns
    -------
    cov : ndarray
        The covariance, with its negative eigenvalues set to zero if ``fix_psd``.
    check : _PSDCheck or None
        None if ``cov`` is positive semi-definite. The models report the check in a
        ``NegativeVarianceWarning``.
    """
    check = None if _is_psd(cov) else _PSDCheck(fix_psd, diag(cov) < 0)
    if fix_psd:
        cov = clip_negative_eigenvalues(cov)
    return cov, check


def cov_cluster(
    z: linearmodels.typing.data.Float64Array,
    clusters: linearmodels.typing.data.AnyArray,
) -> linearmodels.typing.data.Float64Array:
    """
    Core cluster covariance estimator.

    Parameters
    ----------
    z : ndarray
        Mean zero data with shape (n, k).
    clusters : ndarray
        Array with shape (n,) that contains the cluster that each observation
        belongs to.

    Returns
    -------
    ndarray
        Cluster asymptotic covariance with shape (k, k).

    Raises
    ------
    ValueError
        If clusters contains missing values, since the observations they belong to
        cannot be assigned to a cluster, or has fewer than two groups.
    """
    if isnull(clusters).any():
        raise ValueError("clusters cannot contain missing values.")
    sort_args = argsort(clusters)
    clusters = clusters[sort_args]
    starts = where(r_[True, clusters[:-1] != clusters[1:]])[0]
    if len(starts) < 2:
        raise ValueError(
            "A clustered covariance requires at least two clusters, but clusters "
            "has one group."
        )
    group_sums = add.reduceat(z[sort_args], starts, axis=0, dtype=float64)
    return (group_sums.T @ group_sums) / z.shape[0]


def cov_kernel(
    z: linearmodels.typing.data.Float64Array, w: linearmodels.typing.data.Float64Array
) -> linearmodels.typing.data.Float64Array:
    """
    Core kernel covariance estimator.

    Parameters
    ----------
    z : ndarray
        Mean zero data with shape (n, k).
    w : ndarray
        Kernel weights with shape (m,) for lags 0, 1, ..., m - 1. The weight of
        lag 0 is not used, since the variance is always included with a weight
        of 1.

    Returns
    -------
    ndarray
        Kernel asymptotic covariance with shape (k, k).

    Raises
    ------
    ValueError
        If the number of weights is larger than the number of observations.
    """
    k = len(w)
    n = z.shape[0]
    if k > n:
        raise ValueError(
            "Length of w ({}) is larger than the number "
            "of elements in z ({})".format(k, n)
        )
    s = z.T @ z
    for i in range(1, len(w)):
        op = z[i:].T @ z[:-i]
        s += w[i] * (op + op.T)

    s /= n
    return s
