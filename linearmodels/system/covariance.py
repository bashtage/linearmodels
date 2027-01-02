"""
Covariance estimators for system regression models.
"""

from __future__ import annotations

from typing import cast

from numpy import absolute, bool_, diag, empty, eye, ndarray, repeat, sqrt, where, zeros
from numpy.linalg import inv, lstsq
from pandas import DataFrame

from linearmodels.asset_pricing.covariance import _HACMixin
from linearmodels.iv.covariance import cov_cluster
from linearmodels.panel.covariance import cluster_union
from linearmodels.shared.covariance import (
    _PSDCheck,
    _two_way_psd,
    group_debias_coefficient,
)
from linearmodels.shared.inputs import as_ndarray
from linearmodels.shared.utility import AttrDict
from linearmodels.system._utility import (
    LinearConstraint,
    blocked_cross_prod,
    blocked_diag_product,
    blocked_inner_prod,
)
import linearmodels.typing.data

CLUSTERS_FORMAT = """\
clusters must be an ndarray with as shape (nobs, ncluster) where ncluster is the \
number of clustering variables.  Clustering is only supported in 1 or 2 dimensions.
"""


def _debias_scale(x: list[ndarray]) -> ndarray:
    nobs = x[0].shape[0]
    ks = [a.shape[1] for a in x]
    return sqrt(repeat([nobs / (nobs - k) for k in ks], ks))


def _restricted_debiased_covariance(
    a: ndarray, b: ndarray, t: ndarray, scale: ndarray
) -> ndarray:
    # A is the information matrix, B the covariance of the scores, T a
    # null-space basis, and D = diag(scale). The derivative of the restricted
    # estimator is P = T (T' A T)^(-1) T' A. Debias the unrestricted influence
    # before transforming it: P D A^(-1) B A^(-1)' D P'.
    bread = t @ inv(t.T @ a @ t)
    adjusted_t = scale[:, None] * t
    if t.shape[1] and (a * scale != scale[:, None] * a).any():
        # Solve A' L = D A' T. Scale the system to avoid dependence on units.
        # A can be singular when the restrictions identify an IV system. D
        # is constant within each equation, so it preserves the null space of
        # A and any solution gives the same projected score covariance.
        size = sqrt(absolute(diag(a)))
        size = where(size > 0, size, 1.0)
        normalized = a.T / size[:, None] / size[None, :]
        rhs = scale[:, None] * (a.T @ t) / size[:, None]
        adjusted_t = lstsq(normalized, rhs, rcond=None)[0] / size[:, None]
    influence = bread @ adjusted_t.T
    return influence @ b @ influence.T


class HomoskedasticCovariance:
    r"""
    Homoskedastic covariance estimation for system regression.

    Parameters
    ----------
    x : list of ndarray
        Regressors of each equation, with shape (nobs, k_i) for equation i.
    eps : ndarray
        Model residuals, with shape (nobs, neq).
    sigma : ndarray
        Covariance of the residuals of the equations that is used to weight the
        equations if ``gls`` is True, with shape (neq, neq).
    full_sigma : ndarray
        Covariance of the residuals of the equations at the final estimates, with
        shape (neq, neq). It differs from ``sigma`` if the weights are not the
        covariance of the final residuals, e.g., if the model was given ``sigma``
        or did not iterate. It is used to estimate the covariance of the scores
        if ``gls`` is True.
    gls : bool, optional
        Flag indicating to compute the GLS covariance estimator. If False, assume
        OLS was used. The default is False.
    debiased : bool, optional
        Flag indicating to apply a small sample adjustment. The default is False.
    constraints : LinearConstraint, optional
        Constraints used in estimation. The default is no constraints.

    Notes
    -----
    If GLS is used, the covariance is estimated by

    .. math::

        (X'\Omega^{-1}X)^{-1}

    where X is a block diagonal matrix of exogenous variables. When GLS is
    not used, the covariance is estimated by

    .. math::

        (X'X)^{-1}(X'\Omega X)(X'X)^{-1}
    """

    def __init__(
        self,
        x: list[ndarray],
        eps: linearmodels.typing.data.Float64Array,
        sigma: linearmodels.typing.data.Float64Array,
        full_sigma: linearmodels.typing.data.Float64Array,
        *,
        gls: bool = False,
        debiased: bool = False,
        constraints: LinearConstraint | None = None,
    ) -> None:
        self._eps = eps
        self._x = x
        self._nobs = eps.shape[0]
        self._k = len(x)
        self._sigma = sigma
        self._full_sigma = full_sigma
        self._gls = gls
        self._debiased = debiased
        self._constraints = constraints
        self._name = "Homoskedastic (Unadjusted) Covariance"
        self._str_extra = AttrDict(Debiased=self._debiased, GLS=self._gls)
        self._cov_config = AttrDict(debiased=self._debiased)

    def __str__(self) -> str:
        out = self._name
        extra = [
            ": ".join([str(key), str(self._str_extra[key])]) for key in self._str_extra
        ]
        if extra:
            out += " (" + ", ".join(extra) + ")"
        return out

    def __repr__(self) -> str:
        out = self.__str__()
        return out + f", id: {hex(id(self))}"

    @property
    def sigma(self) -> linearmodels.typing.data.Float64Array:
        """Covariance of the residuals of the equations."""
        return self._sigma

    def _adjustment(self) -> float | ndarray:
        # Sigma is pre-debiased
        return 1.0

    def _mvreg_cov(self) -> linearmodels.typing.data.Float64Array:
        x = self._x

        xeex = blocked_inner_prod(x, self._sigma)
        xpx = blocked_inner_prod(self._x, eye(len(x)))

        if self._constraints is None:
            xpxi = inv(xpx)
            cov = xpxi @ xeex @ xpxi
        else:
            cons = self._constraints
            xpx = cons.t.T @ xpx @ cons.t
            xpxi = inv(xpx)
            xeex = cons.t.T @ xeex @ cons.t
            cov = cons.t @ (xpxi @ xeex @ xpxi) @ cons.t.T

        cov = (cov + cov.T) / 2
        return cov

    def _gls_cov(self) -> linearmodels.typing.data.Float64Array:
        x = self._x
        sigma = self._sigma
        sigma_inv = cast("linearmodels.typing.data.Float64Array", inv(sigma))

        xpx = blocked_inner_prod(x, sigma_inv)
        # Handles case where sigma_inv is not inverse of full_sigma
        xeex = blocked_inner_prod(x, sigma_inv @ self._full_sigma @ sigma_inv)
        if self._constraints is None:
            xpxi = inv(xpx)
            cov = xpxi @ xeex @ xpxi
        else:
            cons = self._constraints
            xpx = cons.t.T @ xpx @ cons.t
            xpxi = inv(xpx)
            xeex = cons.t.T @ xeex @ cons.t
            cov = cons.t @ (xpxi @ xeex @ xpxi) @ cons.t.T

        cov = (cov + cov.T) / 2
        return cov

    @property
    def cov(self) -> linearmodels.typing.data.Float64Array:
        """Covariance of the parameter estimates."""
        adj = self._adjustment()
        if self._gls:
            return cast("ndarray", adj * self._gls_cov())
        else:
            return cast("ndarray", adj * self._mvreg_cov())

    @property
    def cov_config(self) -> AttrDict:
        """Configuration of the covariance estimator."""
        return self._cov_config


class HeteroskedasticCovariance(HomoskedasticCovariance):
    r"""
    Heteroskedastic covariance estimation for system regression.

    Parameters
    ----------
    x : list of ndarray
        Regressors of each equation, with shape (nobs, k_i) for equation i.
    eps : ndarray
        Model residuals, with shape (nobs, neq).
    sigma : ndarray
        Covariance of the residuals of the equations that is used to weight the
        equations if ``gls`` is True, with shape (neq, neq).
    full_sigma : ndarray
        Covariance of the residuals of the equations at the final estimates, with
        shape (neq, neq). It differs from ``sigma`` if the weights are not the
        covariance of the final residuals, e.g., if the model was given ``sigma``
        or did not iterate. It is used to estimate the covariance of the scores
        if ``gls`` is True.
    gls : bool, optional
        Flag indicating to compute the GLS covariance estimator. If False, assume
        OLS was used. The default is False.
    debiased : bool, optional
        Flag indicating to apply a small sample adjustment. The default is False.
    constraints : LinearConstraint, optional
        Constraints used in estimation. The default is no constraints.

    Notes
    -----
    If GLS is used, the covariance is estimated by

    .. math::

        (X'\Omega^{-1}X)^{-1}\tilde{S}(X'\Omega^{-1}X)^{-1}

    where X is a block diagonal matrix of exogenous variables and where
    :math:`\tilde{S}` is a estimator of the model scores based on the model
    residuals and the weighted X matrix :math:`\Omega^{-1/2}X`.

    When GLS is not used, the covariance is estimated by

    .. math::

        (X'X)^{-1}\hat{S}(X'X)^{-1}

    where :math:`\hat{S}` is a estimator of the covariance of the model scores.
    """

    def __init__(
        self,
        x: list[ndarray],
        eps: linearmodels.typing.data.Float64Array,
        sigma: linearmodels.typing.data.Float64Array,
        full_sigma: linearmodels.typing.data.Float64Array,
        *,
        gls: bool = False,
        debiased: bool = False,
        constraints: LinearConstraint | None = None,
    ) -> None:
        super().__init__(
            x,
            eps,
            sigma,
            full_sigma,
            gls=gls,
            debiased=debiased,
            constraints=constraints,
        )
        self._name = "Heteroskedastic (Robust) Covariance"

        k = len(x)
        nobs = eps.shape[0]

        if gls:
            weights = cast("linearmodels.typing.data.Float64Array", inv(sigma))
            bigx = blocked_diag_product(x, weights)
            e = eps.T.ravel()[:, None]
            bigxe = bigx * e
            m = bigx.shape[1]
            xe = zeros((nobs, m))
            for i in range(len(x)):
                xe += bigxe[i * nobs : (i + 1) * nobs]
        else:
            # Do not require blocking when not using GLS
            k_tot = sum(a.shape[1] for a in x)
            xe = empty((nobs, k_tot))
            loc = 0
            for i in range(k):
                offset = x[i].shape[1]
                xe[:, loc : loc + offset] = x[i] * eps[:, i : i + 1]
                loc += offset

        self._moments = xe

    def _xeex(self) -> linearmodels.typing.data.Float64Array:
        nobs = self._moments.shape[0]
        return self._moments.T @ self._moments / nobs

    def _cov(self, gls: bool) -> linearmodels.typing.data.Float64Array:
        x = self._x
        nobs = x[0].shape[0]
        k = len(x)
        sigma = self.sigma
        weights = (
            cast("linearmodels.typing.data.Float64Array", inv(sigma)) if gls else eye(k)
        )
        xpx = blocked_inner_prod(x, weights) / nobs
        xeex = self._xeex()

        if self._constraints is None:
            xpxi = inv(xpx)
            cov = xpxi @ xeex @ xpxi
        elif self._debiased:
            cov = _restricted_debiased_covariance(
                xpx, xeex, self._constraints.t, _debias_scale(x)
            )
        else:
            cons = self._constraints
            xpx = cons.t.T @ xpx @ cons.t
            xpxi = inv(xpx)
            xeex = cons.t.T @ xeex @ cons.t
            cov = cons.t @ (xpxi @ xeex @ xpxi) @ cons.t.T

        cov = (cov + cov.T) / 2
        return cov / nobs

    def _mvreg_cov(self) -> linearmodels.typing.data.Float64Array:
        return self._cov(False)

    def _gls_cov(self) -> linearmodels.typing.data.Float64Array:
        return self._cov(True)

    def _adjustment(self) -> float | ndarray:
        if not self._debiased or self._constraints is not None:
            return 1.0
        scale = _debias_scale(self._x)
        return scale[:, None] @ scale[None, :]


class KernelCovariance(HeteroskedasticCovariance, _HACMixin):
    r"""
    Kernel (HAC) covariance estimation for system regression.

    Parameters
    ----------
    x : list of ndarray
        Regressors of each equation, with shape (nobs, k_i) for equation i.
    eps : ndarray
        Model residuals, with shape (nobs, neq).
    sigma : ndarray
        Covariance of the residuals of the equations that is used to weight the
        equations if ``gls`` is True, with shape (neq, neq).
    full_sigma : ndarray
        Covariance of the residuals of the equations at the final estimates, with
        shape (neq, neq). It differs from ``sigma`` if the weights are not the
        covariance of the final residuals, e.g., if the model was given ``sigma``
        or did not iterate. It is used to estimate the covariance of the scores
        if ``gls`` is True.
    gls : bool, optional
        Flag indicating to compute the GLS covariance estimator. If False, assume
        OLS was used. The default is False.
    debiased : bool, optional
        Flag indicating to apply a small sample adjustment. The default is False.
    constraints : LinearConstraint, optional
        Constraints used in estimation. The default is no constraints.
    kernel : str, optional
        Name of the kernel. The default is "bartlett". The names are not case
        sensitive. Supported kernels are:

        * "bartlett", "newey-west" - Bartlett's kernel
        * "parzen", "gallant" - Parzen's kernel
        * "qs", "quadratic-spectral", "andrews" - Quadratic spectral kernel

    bandwidth : float, optional
        Non-negative bandwidth to use for the kernel. If not provided, the optimal
        bandwidth will be estimated. It needs at least 4 observations with the
        Bartlett kernel, 5 with the Parzen kernel and 6 with the quadratic
        spectral kernel, and a ``ValueError`` is raised for fewer when the
        covariance is first used. See
        :func:`~linearmodels.iv.covariance.kernel_optimal_bandwidth`.

    See Also
    --------
    linearmodels.iv.covariance.kernel_weight_bartlett
        Weights of the Bartlett kernel.
    linearmodels.iv.covariance.kernel_weight_parzen
        Weights of the Parzen kernel.
    linearmodels.iv.covariance.kernel_weight_quadratic_spectral
        Weights of the quadratic spectral kernel.

    Notes
    -----
    If GLS is used, the covariance is estimated by

    .. math::

        (X'\Omega^{-1}X)^{-1}\tilde{S}(X'\Omega^{-1}X)^{-1}

    where X is a block diagonal matrix of exogenous variables and where
    :math:`\tilde{S}` is a estimator of the covariance of the model scores
    based on the model residuals and the weighted X matrix :math:`\Omega^{-1/2}X`.

    When GLS is not used, the covariance is estimated by

    .. math::

        (X'X)^{-1}\hat{S}(X'X)^{-1}

    where :math:`\hat{S}` is a estimator of the covariance of the model scores.

    .. versionchanged:: 7.1

       The optimal bandwidth raises a ``ValueError`` if there are fewer
       observations than the kernel needs, and if it is not finite. Earlier
       versions raised "cannot convert float infinity to integer" (an
       ``OverflowError``) or "cannot convert float NaN to integer" for some
       data, and used a bandwidth of nobs - 1, or another bandwidth, for other
       data.
    """

    def __init__(
        self,
        x: list[ndarray],
        eps: linearmodels.typing.data.Float64Array,
        sigma: linearmodels.typing.data.Float64Array,
        full_sigma: linearmodels.typing.data.Float64Array,
        *,
        gls: bool = False,
        debiased: bool = False,
        constraints: LinearConstraint | None = None,
        kernel: str = "bartlett",
        bandwidth: float | None = None,
    ):
        _HACMixin.__init__(self, kernel, bandwidth)
        super().__init__(
            x,
            eps,
            sigma,
            full_sigma,
            gls=gls,
            debiased=debiased,
            constraints=constraints,
        )

        self._check_kernel(kernel)
        self._check_bandwidth(bandwidth)
        self._name = "Kernel (HAC) Covariance"
        self._str_extra["Kernel"] = kernel
        self._cov_config["kernel"] = kernel

    def _xeex(self) -> linearmodels.typing.data.Float64Array:
        return self._kernel_cov(self._moments)

    @property
    def cov_config(self) -> AttrDict:
        """Configuration of the covariance estimator."""
        out = AttrDict([(k, v) for k, v in self._cov_config.items()])
        out["bandwidth"] = self.bandwidth
        return out


class _ClusteredMixin:
    """
    Clusters, and the covariance of the moments that is clustered by them.

    It is inherited together with a covariance estimator that sets ``_eps`` and
    ``_cov_config``.
    """

    _eps: linearmodels.typing.data.Float64Array
    _cov_config: AttrDict

    def _init_clusters(
        self,
        clusters: linearmodels.typing.data.IntArray | None,
        group_debias: bool,
        fix_psd: bool,
    ) -> None:
        """Set the options of the clustered covariance."""
        self._fix_psd = bool(fix_psd)
        self._group_debias = group_debias
        self._nclusters: list[int] = []
        self._clusters = self._check_clusters(clusters)
        self._psd_check: _PSDCheck | None = None

    def _check_clusters(
        self, clusters: linearmodels.typing.data.IntArray | None
    ) -> linearmodels.typing.data.IntArray:
        """Check cluster dimension and ensure ndarray."""
        if clusters is None:
            return empty((self._eps.size, 0), dtype=int)
        _clusters = as_ndarray(clusters, "clusters")

        if _clusters.ndim not in (1, 2):
            raise ValueError(CLUSTERS_FORMAT)
        elif _clusters.ndim == 1:
            _clusters = _clusters[:, None]
        shape = _clusters.shape
        if shape[0] != self._eps.shape[0] or not 1 <= shape[1] <= 2:
            raise ValueError(CLUSTERS_FORMAT)

        df = DataFrame(_clusters)
        nunique = df.nunique()
        if _clusters.shape[1] == 2:
            both = df.groupby([0, 1]).ngroups
            if both == nunique.max():
                raise ValueError(
                    "clusters must be non-nested. You must drop nested "
                    "the nested cluster before computing the clustered"
                    "covariance."
                )
        self._nclusters = list(nunique)
        return _clusters

    def _clustered_cov(
        self, moments: linearmodels.typing.data.Float64Array
    ) -> linearmodels.typing.data.Float64Array:
        """Clustered covariance of the moments. There is at least 1 cluster variable."""
        if self._clusters.shape[1] == 1:
            s = cov_cluster(moments, self._clusters[:, 0])
            if self._group_debias:
                s *= group_debias_coefficient(self._clusters[:, 0])
            return s

        else:
            xeex0 = cov_cluster(moments, self._clusters[:, 0])
            xeex1 = cov_cluster(moments, self._clusters[:, 1])

            clusters01 = cluster_union(self._clusters)
            xeex01 = cov_cluster(moments, clusters01)

            if self._group_debias:
                xeex0 *= group_debias_coefficient(self._clusters[:, 0])
                xeex1 *= group_debias_coefficient(self._clusters[:, 1])
                xeex01 *= group_debias_coefficient(clusters01)

            return xeex0 + xeex1 - xeex01

    def _finalize_cov(
        self, cov: linearmodels.typing.data.Float64Array
    ) -> linearmodels.typing.data.Float64Array:
        """Check the covariance of the parameters if it is two-way clustered."""
        if self._clusters.shape[1] == 2:
            # The model reports the check when it finalizes the results
            cov, self._psd_check = _two_way_psd(cov, self._fix_psd)
        return cov

    @property
    def cov_config(self) -> AttrDict:
        """Configuration of the covariance estimator."""
        out = AttrDict([(k, v) for k, v in self._cov_config.items()])
        out["clusters"] = self._clusters
        out["group_debias"] = self._group_debias
        out["fix_psd"] = self._fix_psd
        return out


def _check_fix_psd(fix_psd: bool) -> None:
    """Raise a TypeError if fix_psd is not a bool."""
    if not isinstance(fix_psd, (bool, bool_)):
        raise TypeError(f"fix_psd must be a bool, not {type(fix_psd).__name__}.")


class ClusteredCovariance(_ClusteredMixin, HeteroskedasticCovariance):
    r"""
    Clustered covariance estimation for system regression.

    Parameters
    ----------
    x : list of ndarray
        Regressors of each equation, with shape (nobs, k_i) for equation i.
    eps : ndarray
        Model residuals, with shape (nobs, neq).
    sigma : ndarray
        Covariance of the residuals of the equations that is used to weight the
        equations if ``gls`` is True, with shape (neq, neq).
    full_sigma : ndarray
        Covariance of the residuals of the equations at the final estimates, with
        shape (neq, neq). It differs from ``sigma`` if the weights are not the
        covariance of the final residuals, e.g., if the model was given ``sigma``
        or did not iterate. It is used to estimate the covariance of the scores
        if ``gls`` is True.
    gls : bool, optional
        Flag indicating to compute the GLS covariance estimator. If False, assume
        OLS was used. The default is False.
    debiased : bool, optional
        Flag indicating to apply a small sample adjustment. The default is False.
    constraints : LinearConstraint, optional
        Constraints used in estimation. The default is no constraints.
    clusters : array_like, optional
        Array of cluster ids. It must be integer valued, and have shape (nobs,) or
        (nobs, ncluster) where ncluster is 1 or 2. The default is no clusters,
        which gives the heteroskedasticity robust covariance.
    group_debias : bool, optional
        Flag indicating whether to debias by the number of groups. The default is
        False.
    fix_psd : bool, optional
        Flag indicating whether to set the negative eigenvalues of a two-way
        clustered covariance to zero, so that it is positive semi-definite. It
        has no effect with one-way clustering. The default is False.

        .. versionadded:: 7.2

    Raises
    ------
    TypeError
        If ``fix_psd`` is not a bool.

    See Also
    --------
    linearmodels.shared.covariance.cov_cluster
        Core cluster covariance estimator.
    linearmodels.shared.covariance.group_debias_coefficient
        Scale that debiases a covariance by the number of groups.
    linearmodels.shared.covariance.clip_negative_eigenvalues
        Sets the negative eigenvalues of a covariance to zero.

    Notes
    -----
    If GLS is used, the covariance is estimated by

    .. math::

        (X'\Omega^{-1}X)^{-1}\tilde{S}_{\mathcal{G}}(X'\Omega^{-1}X)^{-1}

    where X is a block diagonal matrix of exogenous variables and where
    :math:`\tilde{S}_{\mathcal{G}}` is a clustered estimator of the model
    scores based on the model residuals and the weighted X matrix
    :math:`\Omega^{-1/2}X`.

    When GLS is not used, the covariance is estimated by

    .. math::

        (X'X)^{-1}\hat{S}_{\mathcal{G}}(X'X)^{-1}

    where :math:`\hat{S}` is a clustered estimator of the covariance of the
    model scores.

    With two-way clustering, the estimator of the scores is the sum of the
    estimators clustered by each of the two variables minus the estimator
    clustered by their intersection (Cameron, Gelbach and Miller, 2011). The
    covariance is then not guaranteed to be positive semi-definite, and in small
    samples a variance can be negative. ``fix_psd=True`` replaces the covariance
    :math:`V = U \Lambda U'` with :math:`U \Lambda_+ U'`, where
    :math:`\Lambda_+` sets the negative eigenvalues to zero. The covariance is
    not changed if it has no negative eigenvalues.

    References
    ----------
    .. [*] Cameron, A. C., Gelbach, J. B. and Miller, D. L. (2011). "Robust
       Inference With Multiway Clustering". Journal of Business & Economic
       Statistics, 29(2), 238-249.
    """

    def __init__(
        self,
        x: list[ndarray],
        eps: linearmodels.typing.data.Float64Array,
        sigma: linearmodels.typing.data.Float64Array,
        full_sigma: linearmodels.typing.data.Float64Array,
        *,
        gls: bool = False,
        debiased: bool = False,
        constraints: LinearConstraint | None = None,
        clusters: linearmodels.typing.data.IntArray | None = None,
        group_debias: bool = False,
        fix_psd: bool = False,
    ) -> None:
        _check_fix_psd(fix_psd)
        super().__init__(
            x,
            eps,
            sigma,
            full_sigma,
            gls=gls,
            debiased=debiased,
            constraints=constraints,
        )
        self._init_clusters(clusters, group_debias, fix_psd)
        self._str_extra["Number of Grouping Variables"] = self._clusters.shape[1]
        if self._clusters.shape[1] > 0:
            num_cl = [f"{nc} (Variable {i})" for i, nc in enumerate(self._nclusters)]
            self._str_extra["Number of Groups"] = " and ".join(num_cl)
        self._str_extra["Group Debias"] = self._group_debias

    def _xeex(self) -> linearmodels.typing.data.Float64Array:
        if self._clusters.shape[1] == 0:
            # Heteroskedastic but not clustered
            return super()._xeex()
        return self._clustered_cov(self._moments)

    @property
    def cov(self) -> linearmodels.typing.data.Float64Array:
        """Covariance of the parameter estimates."""
        return self._finalize_cov(super().cov)


class GMMHomoskedasticCovariance:
    r"""
    Covariance estimator for IV system estimation with homoskedastic data.

    Parameters
    ----------
    x : list of ndarray
        Regressors of each equation, with shape (nobs, k_i) for equation i.
    z : list of ndarray
        Instruments of each equation, with shape (nobs, nz_i) for equation i.
    eps : ndarray
        Residuals with shape (nobs, neq), where each column corresponds to an
        equation in the system.
    w : ndarray
        Weighting matrix used in estimation, with shape (nmoments, nmoments).
    sigma : ndarray, optional
        Residual covariance used in estimation, with shape (neq, neq). It is
        required by ``GMMHomoskedasticCovariance``, which uses it to estimate the
        covariance of the moment conditions. The other estimators ignore it.
    debiased : bool, optional
        Flag indicating to apply a small sample adjustment. The default is False.
    constraints : LinearConstraint, optional
        Constraints used in estimation. The default is no constraints.

    Notes
    -----
    The covariance is estimated by

    .. math::

      (X'ZW^{-1}Z'X)^{-1}(X'ZW^{-1}\Omega W^{-1}Z'X)(X'ZW^{-1}Z'X)^{-1}

    where :math:`\Omega = W = Z'(\Sigma \otimes I_N)Z` where m is the number of
    moments in the system
    """

    def __init__(
        self,
        x: list[ndarray],
        z: list[ndarray],
        eps: linearmodels.typing.data.Float64Array,
        w: linearmodels.typing.data.Float64Array,
        *,
        sigma: ndarray | None = None,
        debiased: bool = False,
        constraints: LinearConstraint | None = None,
    ) -> None:
        self._x = x
        self._z = z
        self._eps = eps
        self._sigma = sigma
        self._w = w
        self._debiased = debiased
        self._constraints = constraints
        self._name = "GMM Homoskedastic (Unadjusted) Covariance"
        self._cov_config = AttrDict(debiased=self._debiased)

    def __str__(self) -> str:
        out = self._name
        return out

    def __repr__(self) -> str:
        out = self.__str__()
        return out + f", id: {hex(id(self))}"

    @property
    def cov(self) -> linearmodels.typing.data.Float64Array:
        """Covariance of the parameter estimates."""
        x, z = self._x, self._z
        k = len(x)
        nobs = x[0].shape[0]
        xpz = blocked_cross_prod(x, z, eye(k))
        xpz /= nobs
        wi = inv(self._w)
        xpz_wi_zpx = xpz @ wi @ xpz.T

        omega = self._omega()
        xpz_wi_omega_wi_zpx = xpz @ wi @ omega @ wi @ xpz.T
        adj = self._adjustment()
        if self._constraints is None:
            xpz_wi_zpxi = inv(xpz_wi_zpx)
            cov = xpz_wi_zpxi @ xpz_wi_omega_wi_zpx @ xpz_wi_zpxi / nobs
        elif self._debiased:
            cov = (
                _restricted_debiased_covariance(
                    xpz_wi_zpx,
                    xpz_wi_omega_wi_zpx,
                    self._constraints.t,
                    _debias_scale(x),
                )
                / nobs
            )
        else:
            cons = self._constraints
            xpz_wi_zpx = cons.t.T @ xpz_wi_zpx @ cons.t
            xpz_wi_zpxi = inv(xpz_wi_zpx)
            xpz_wi_omega_wi_zpx = cons.t.T @ xpz_wi_omega_wi_zpx @ cons.t
            cov = (
                cons.t
                @ xpz_wi_zpxi
                @ xpz_wi_omega_wi_zpx
                @ xpz_wi_zpxi
                @ cons.t.T
                / nobs
            )

        cov = (cov + cov.T) / 2
        return adj * cov

    def _omega(self) -> linearmodels.typing.data.Float64Array:
        z = self._z
        nobs = z[0].shape[0]
        sigma = self._sigma
        assert sigma is not None
        omega = blocked_inner_prod(z, sigma)
        omega /= nobs

        return omega

    def _adjustment(self) -> float | ndarray:
        if not self._debiased or self._constraints is not None:
            return 1.0
        scale = _debias_scale(self._x)
        return scale[:, None] @ scale[None, :]

    @property
    def cov_config(self) -> AttrDict:
        """Configuration of the covariance estimator."""
        return self._cov_config


class GMMHeteroskedasticCovariance(GMMHomoskedasticCovariance):
    r"""
    Covariance estimator for IV system estimation with heteroskedastic data.

    Parameters
    ----------
    x : list of ndarray
        Regressors of each equation, with shape (nobs, k_i) for equation i.
    z : list of ndarray
        Instruments of each equation, with shape (nobs, nz_i) for equation i.
    eps : ndarray
        Residuals with shape (nobs, neq), where each column corresponds to an
        equation in the system.
    w : ndarray
        Weighting matrix used in estimation, with shape (nmoments, nmoments).
    sigma : ndarray, optional
        Residual covariance used in estimation, with shape (neq, neq). It is
        required by ``GMMHomoskedasticCovariance``, which uses it to estimate the
        covariance of the moment conditions. The other estimators ignore it.
    debiased : bool, optional
        Flag indicating to apply a small sample adjustment. The default is False.
    constraints : LinearConstraint, optional
        Constraints used in estimation. The default is no constraints.

    Notes
    -----
    The covariance is estimated by

    .. math::

      (X'ZW^{-1}Z'X)^{-1}(X'ZW^{-1}\Omega W^{-1}Z'X)(X'ZW^{-1}Z'X)^{-1}

    where :math:`\Omega` is the covariance of the moment conditions.
    """

    def __init__(
        self,
        x: list[ndarray],
        z: list[ndarray],
        eps: linearmodels.typing.data.Float64Array,
        w: linearmodels.typing.data.Float64Array,
        *,
        sigma: ndarray | None = None,
        debiased: bool = False,
        constraints: LinearConstraint | None = None,
    ) -> None:
        super().__init__(
            x, z, eps, w, sigma=sigma, debiased=debiased, constraints=constraints
        )
        self._name = "GMM Heteroskedastic (Robust) Covariance"

        k = len(z)
        k_total = sum(a.shape[1] for a in z)
        nobs = z[0].shape[0]
        loc = 0
        ze = empty((nobs, k_total))
        for i in range(k):
            kz = z[i].shape[1]
            ze[:, loc : loc + kz] = z[i] * eps[:, [i]]
            loc += kz
        self._moments = ze

    def _omega(self) -> linearmodels.typing.data.Float64Array:
        z = self._z
        nobs = z[0].shape[0]
        omega = self._moments.T @ self._moments / nobs

        return omega


class GMMKernelCovariance(GMMHeteroskedasticCovariance, _HACMixin):
    r"""
    Kernel (HAC) covariance estimator for IV system estimation.

    Parameters
    ----------
    x : list of ndarray
        Regressors of each equation, with shape (nobs, k_i) for equation i.
    z : list of ndarray
        Instruments of each equation, with shape (nobs, nz_i) for equation i.
    eps : ndarray
        Residuals with shape (nobs, neq), where each column corresponds to an
        equation in the system.
    w : ndarray
        Weighting matrix used in estimation, with shape (nmoments, nmoments).
    sigma : ndarray, optional
        Residual covariance used in estimation, with shape (neq, neq). It is
        required by ``GMMHomoskedasticCovariance``, which uses it to estimate the
        covariance of the moment conditions. The other estimators ignore it.
    debiased : bool, optional
        Flag indicating to apply a small sample adjustment. The default is False.
    constraints : LinearConstraint, optional
        Constraints used in estimation. The default is no constraints.
    kernel : str, optional
        Name of the kernel. The default is "bartlett". The names are not case
        sensitive. Supported kernels are:

        * "bartlett", "newey-west" - Bartlett's kernel
        * "parzen", "gallant" - Parzen's kernel
        * "qs", "quadratic-spectral", "andrews" - Quadratic spectral kernel

    bandwidth : float, optional
        Non-negative bandwidth to use for the kernel. If not provided, the optimal
        bandwidth will be estimated. It needs at least 4 observations with the
        Bartlett kernel, 5 with the Parzen kernel and 6 with the quadratic
        spectral kernel, and a ``ValueError`` is raised for fewer when the
        covariance is first used. See
        :func:`~linearmodels.iv.covariance.kernel_optimal_bandwidth`.

    Notes
    -----
    The covariance is estimated by

    .. math::

      (X'ZW^{-1}Z'X)^{-1}(X'ZW^{-1}\Omega W^{-1}Z'X)(X'ZW^{-1}Z'X)^{-1}

    where :math:`\Omega` is the covariance of the moment conditions.

    .. versionchanged:: 7.1

       The optimal bandwidth raises a ``ValueError`` if there are fewer
       observations than the kernel needs, and if it is not finite. Earlier
       versions raised "cannot convert float infinity to integer" (an
       ``OverflowError``) or "cannot convert float NaN to integer" for some
       data, and used a bandwidth of nobs - 1, or another bandwidth, for other
       data.
    """

    def __init__(
        self,
        x: list[ndarray],
        z: list[ndarray],
        eps: linearmodels.typing.data.Float64Array,
        w: linearmodels.typing.data.Float64Array,
        *,
        sigma: ndarray | None = None,
        debiased: bool = False,
        constraints: LinearConstraint | None = None,
        kernel: str = "bartlett",
        bandwidth: float | None = None,
    ) -> None:
        _HACMixin.__init__(self, kernel, bandwidth)
        super().__init__(
            x, z, eps, w, sigma=sigma, debiased=debiased, constraints=constraints
        )
        self._name = "GMM Kernel (HAC) Covariance"
        self._check_bandwidth(bandwidth)
        self._check_kernel(kernel)
        self._cov_config["kernel"] = kernel

    def _omega(self) -> linearmodels.typing.data.Float64Array:
        return self._kernel_cov(self._moments)

    @property
    def cov_config(self) -> AttrDict:
        """Configuration of the covariance estimator."""
        out = AttrDict([(k, v) for k, v in self._cov_config.items()])
        out["bandwidth"] = self.bandwidth
        return out


class GMMClusteredCovariance(_ClusteredMixin, GMMHeteroskedasticCovariance):
    r"""
    Clustered covariance estimator for IV system estimation.

    .. versionadded:: 7.2

    Parameters
    ----------
    x : list of ndarray
        Regressors of each equation, with shape (nobs, k_i) for equation i.
    z : list of ndarray
        Instruments of each equation, with shape (nobs, nz_i) for equation i.
    eps : ndarray
        Residuals with shape (nobs, neq), where each column corresponds to an
        equation in the system.
    w : ndarray
        Weighting matrix used in estimation, with shape (nmoments, nmoments).
    sigma : ndarray, optional
        Residual covariance used in estimation, with shape (neq, neq). It is
        required by ``GMMHomoskedasticCovariance``, which uses it to estimate the
        covariance of the moment conditions. The other estimators ignore it.
    debiased : bool, optional
        Flag indicating to apply a small sample adjustment. The default is False.
    constraints : LinearConstraint, optional
        Constraints used in estimation. The default is no constraints.
    clusters : array_like, optional
        Array of cluster ids, with shape (nobs,) or (nobs, ncluster) where
        ncluster is 1 or 2. The default is no clusters, which gives the
        heteroskedasticity robust covariance.
    group_debias : bool, optional
        Flag indicating whether to debias by the number of groups. The default is
        False.
    fix_psd : bool, optional
        Flag indicating whether to set the negative eigenvalues of a two-way
        clustered covariance to zero, so that it is positive semi-definite. It
        has no effect with one-way clustering. The default is False.

    Raises
    ------
    TypeError
        If ``fix_psd`` is not a bool.

    See Also
    --------
    linearmodels.system.covariance.ClusteredCovariance
        Clustered covariance of SUR and IV3SLS, which describes two-way
        clustering and ``fix_psd``.

    Notes
    -----
    The covariance is estimated by

    .. math::

      (X'ZW^{-1}Z'X)^{-1}(X'ZW^{-1}\Omega_{\mathcal{G}}W^{-1}Z'X)(X'ZW^{-1}Z'X)^{-1}

    where :math:`\Omega_{\mathcal{G}}` is a clustered estimator of the covariance
    of the moment conditions. The moment conditions of all of the equations are
    summed within a cluster, so that they can be dependent both within an equation
    and across the equations.
    """

    def __init__(
        self,
        x: list[ndarray],
        z: list[ndarray],
        eps: linearmodels.typing.data.Float64Array,
        w: linearmodels.typing.data.Float64Array,
        *,
        sigma: ndarray | None = None,
        debiased: bool = False,
        constraints: LinearConstraint | None = None,
        clusters: linearmodels.typing.data.IntArray | None = None,
        group_debias: bool = False,
        fix_psd: bool = False,
    ) -> None:
        _check_fix_psd(fix_psd)
        super().__init__(
            x, z, eps, w, sigma=sigma, debiased=debiased, constraints=constraints
        )
        self._name = "GMM Clustered Covariance"
        self._init_clusters(clusters, group_debias, fix_psd)

    def _omega(self) -> linearmodels.typing.data.Float64Array:
        if self._clusters.shape[1] == 0:
            # Heteroskedastic but not clustered
            return super()._omega()
        return self._clustered_cov(self._moments)

    @property
    def cov(self) -> linearmodels.typing.data.Float64Array:
        """Covariance of the parameter estimates."""
        return self._finalize_cov(super().cov)
