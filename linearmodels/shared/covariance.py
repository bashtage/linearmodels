"""
Core covariance estimators that the models share.
"""

import warnings

from numpy import (
    add,
    any as npany,
    arange,
    argsort,
    cumsum,
    finfo,
    float64,
    lexsort,
    maximum,
    r_,
    unique,
    where,
)
from numpy.linalg import eigh
from pandas import isnull

from linearmodels.shared.exceptions import TwoWayClusterWarning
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


def clip_negative_eigenvalues(
    cov: linearmodels.typing.data.Float64Array, clip: bool = True
) -> linearmodels.typing.data.Float64Array:
    r"""
    Replace the negative eigenvalues of a two-way clustered covariance with zero.

    Parameters
    ----------
    cov : ndarray
        Two-way clustered covariance of the parameters, with shape (k, k).
    clip : bool, optional
        Flag indicating whether to replace the negative eigenvalues with zero. If
        False, ``cov`` is returned unchanged, with a warning if it has negative
        eigenvalues. The default is True.

    Returns
    -------
    ndarray
        The covariance, with its negative eigenvalues replaced with zero if
        ``clip`` is True.

    Notes
    -----
    The two-way clustered covariance of Cameron, Gelbach and Miller (2011) sums the
    covariances clustered by each of the two variables and subtracts the one
    clustered by their intersection. It is not guaranteed to be positive
    semi-definite, and in small samples a variance can be negative. They suggest
    replacing the negative eigenvalues with zero, which is done when ``clip`` is
    True. A :class:`~linearmodels.shared.exceptions.TwoWayClusterWarning` is issued
    whenever ``cov`` has a negative eigenvalue. Eigenvalues that are negative only
    by rounding error are ignored, and a positive semi-definite covariance is
    returned unchanged.

    Replacing the negative eigenvalues changes the variances of all of the
    parameters that load on the eigenvectors, and the result depends on which
    parameters are in ``cov``. For example, the covariance of the slopes of a
    model with absorbed effects differs from that of the same model with dummy
    variables for the effects, although the two are equal before the
    replacement.
    """
    vals, vecs = eigh(cov)
    largest = float(abs(vals).max()) if vals.size else 0.0
    negative = vals < -largest * cov.shape[0] * finfo(float64).eps
    if not npany(negative):
        return cov
    count = int(negative.sum())
    ratio = float(-vals.min() / largest)
    found = (
        f"The two-way clustered covariance has {count} negative eigenvalue(s), the "
        f"smallest {ratio:.3g} times the largest in magnitude"
    )
    if clip:
        msg = (
            f"{found}. They were replaced with zero, as Cameron, Gelbach and Miller "
            "(2011) suggest. Pass two_way_psd=False to keep the covariance "
            "unchanged."
        )
        cov = (vecs * maximum(vals, 0.0)) @ vecs.T
        cov = (cov + cov.T) / 2
    else:
        msg = (
            f"{found}, and so is not positive semi-definite. Some variances may be "
            "negative, and their standard errors NaN. Pass two_way_psd=True to "
            "replace the negative eigenvalues with zero."
        )
    warnings.warn(msg, TwoWayClusterWarning, stacklevel=3)
    return cov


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
