"""Public functions."""

import math
import operator
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import OptimizeResult, OptimizeWarning

from homotopylib._dense import DenseCorrector
from homotopylib._homotopy import Homotopy, Kind
from homotopylib._numerics import EPS
from homotopylib._result import MESSAGES, Status
from homotopylib._tracker import Settings, Tracker
from homotopylib._typing import F64Array


def _validate_x0(x0: ArrayLike) -> F64Array:
    array = np.asarray(x0)
    if not np.can_cast(array.dtype, np.float64, casting="same_kind"):
        raise TypeError(f"`x0` must be real, but got {array.dtype}.")
    # A copy, because it is used until the end of the solve
    x = np.array(array, dtype=np.float64, ndmin=1)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("`x0` must be a scalar or a non-empty 1-D array.")
    if not np.isfinite(x).all():
        raise ValueError("`x0` must be finite.")
    return x


def _validate_number(value: float, name: str, *, zero: bool = False) -> float:
    value = float(value)
    if not (math.isfinite(value) and (value > 0 or (zero and value == 0))):
        bound = "nonnegative" if zero else "positive"
        raise ValueError(f"`{name}` must be finite and {bound}.")
    return value


def _validate_settings(
    n: int,
    *,
    rtol: float,
    atol: float,
    maxiter: int,
    track_rtol: float | None,
    track_atol: float | None,
    min_step: float | None,
    max_step: float | None,
    min_factor: float,
    max_factor: float,
) -> Settings:
    """Check the settings, and substitute the defaults."""
    rtol = _validate_number(rtol, "rtol")
    atol = _validate_number(atol, "atol", zero=True)
    maxiter = operator.index(maxiter)
    if maxiter < 1:
        raise ValueError("`maxiter` must be positive.")
    if track_rtol is None:
        track_rtol = math.sqrt(rtol) / 2
    if track_atol is None:
        track_atol = math.sqrt(atol) / 2
    if min_step is None:
        min_step = (math.sqrt(n + 1) + 4) * EPS
    if max_step is None:
        # The arc length of similar curves grows with `sqrt(n)`
        max_step = max(1.0, 0.1 * math.sqrt(n))
    settings = Settings(
        rtol=rtol,
        atol=atol,
        track_rtol=_validate_number(track_rtol, "track_rtol"),
        track_atol=_validate_number(track_atol, "track_atol", zero=True),
        maxiter=maxiter,
        min_step=_validate_number(min_step, "min_step"),
        max_step=_validate_number(max_step, "max_step"),
        min_factor=_validate_number(min_factor, "min_factor"),
        max_factor=_validate_number(max_factor, "max_factor"),
    )
    if settings.min_step > settings.max_step:
        raise ValueError("`min_step` must not exceed `max_step`.")
    if settings.min_factor > 1 or settings.max_factor < 1:
        raise ValueError("`min_factor` must be at most 1, and `max_factor` at least 1.")
    return settings


def _result(**fields: Any) -> OptimizeResult:
    result = OptimizeResult()
    result.update(fields)
    return result


def _solve(
    kind: Kind,
    fun: Callable[..., ArrayLike],
    x0: ArrayLike,
    args: Any,
    jac: Callable[..., ArrayLike] | None,
    callback: Callable[[OptimizeResult], object] | None,
    **options: Any,
) -> OptimizeResult:
    """Solve a problem. The arguments are those of the public functions."""
    if not callable(fun):
        raise TypeError("`fun` must be callable.")
    if jac is None:
        raise NotImplementedError("Finite differences are not available yet; pass `jac`.")
    if not callable(jac):
        raise TypeError("`jac` must be callable or None.")
    if callback is not None and not callable(callback):
        raise TypeError("`callback` must be callable or None.")
    if not isinstance(args, tuple):
        args = (args,)
    x = _validate_x0(x0)
    settings = _validate_settings(x.size, **options)

    homotopy = Homotopy(kind, fun, jac, x, args)

    def progress(tracker: Tracker) -> dict[str, Any]:
        return {
            "x": tracker.y[1:].copy(),
            "lam": float(tracker.y[0]),
            "arc_length": tracker.arc_length,
            "nit": tracker.nit,
            "nfev": homotopy.nfev,
            "njev": homotopy.njev,
        }

    def report(tracker: Tracker) -> bool:
        assert callback is not None
        try:
            callback(_result(**progress(tracker)))
        except StopIteration:
            return True
        return False

    tracker = Tracker(
        DenseCorrector(homotopy), x, settings, None if callback is None else report
    )
    status = tracker.run()

    if tracker.rtol > settings.rtol or tracker.atol > settings.atol:
        warnings.warn(
            "The requested tolerances could not be achieved, and were increased to "
            f"rtol={tracker.rtol:.3g} and atol={tracker.atol:.3g}.",
            OptimizeWarning,
            stacklevel=3,
        )
    return _result(
        **progress(tracker),
        success=status is Status.SUCCESS,
        status=int(status),
        message=MESSAGES[status],
        rtol=tracker.rtol,
        atol=tracker.atol,
    )


def root(
    fun: Callable[..., ArrayLike],
    x0: ArrayLike,
    args: Any = (),
    *,
    jac: Callable[..., ArrayLike] | None = None,
    rtol: float = 1e-10,
    atol: float = 1e-10,
    maxiter: int = 1000,
    callback: Callable[[OptimizeResult], object] | None = None,
    track_rtol: float | None = None,
    track_atol: float | None = None,
    min_step: float | None = None,
    max_step: float | None = None,
    min_factor: float = 0.1,
    max_factor: float = 7.0,
) -> OptimizeResult:
    r"""Find a root of a system of nonlinear equations with a homotopy method.

    The solution of :math:`f(x) = 0` is found by following the curve of solutions of

    .. math:: \lambda f(x) + (1 - \lambda)(x - x_0) = 0

    from :math:`x = x_0` at :math:`\lambda = 0` to :math:`\lambda = 1`. This can succeed
    from starting points that are too far from the solution for Newton-like methods.

    Parameters
    ----------
    fun : callable
        Function ``fun(x, *args)``, where ``x`` is an array of shape (n,). It must return
        an array of shape (n,).
    x0 : array_like
        Starting point, of shape (n,).
    args : tuple, optional
        Extra arguments of `fun` and `jac`.
    jac : callable
        Jacobian ``jac(x, *args)`` of `fun`, an array of shape (n, n) whose element (i, j)
        is the derivative of ``fun(x)[i]`` with respect to ``x[j]``. It is required in
        this version.
    rtol : float, optional
        Relative tolerance of the solution. The default is 1e-10.
    atol : float, optional
        Absolute tolerance of the solution. The default is 1e-10.
    maxiter : int, optional
        Maximum number of steps along the curve. The default is 1000.
    callback : callable, optional
        Function called as ``callback(intermediate_result)`` after every step along the
        curve. `intermediate_result` is an `~scipy.optimize.OptimizeResult` with fields
        ``x``, ``lam``, ``arc_length``, ``nit``, ``nfev`` and ``njev``. The solve stops if
        it raises ``StopIteration``.
    track_rtol : float, optional
        Relative tolerance of the points along the curve. The default is
        ``0.5*sqrt(rtol)``. A smaller value makes it less likely that the solver jumps to
        another curve.
    track_atol : float, optional
        Absolute tolerance of the points along the curve. The default is
        ``0.5*sqrt(atol)``.
    min_step : float, optional
        Minimum length of a step. The default is ``(sqrt(n + 1) + 4)*eps``, where ``eps``
        is the machine precision.
    max_step : float, optional
        Maximum length of a step. The default is ``max(1, 0.1*sqrt(n))``.
    min_factor : float, optional
        Minimum ratio between the lengths of consecutive steps, at most 1. The default is
        0.1. It does not limit the reduction of a step that failed.
    max_factor : float, optional
        Maximum ratio between the lengths of consecutive steps, at least 1. The default is
        7.

    Returns
    -------
    OptimizeResult
        Object with the following fields:

        x : ndarray, shape (n,)
            Solution if `success`, otherwise the last point reached.
        success : bool
            Whether the solution was found.
        status : int
            Reason for termination:

            * 0 : the solution was found.
            * -1 : `maxiter` was reached.
            * -2 : the curve was lost, and `lam` became negative.
            * -3 : the Jacobian of the homotopy map lost full rank.
            * -4 : the corrector iteration did not converge.
            * -5 : `fun` or `jac` returned NaN or Inf.
            * -6 : `callback` raised ``StopIteration``.
        message : str
            Description of `status`.
        lam : float
            Homotopy parameter at `x`; 1, within the tolerances, if `success`.
        arc_length : float
            Length of the curve followed, in the space of ``(lam, x)``.
        nit : int
            Number of steps along the curve.
        nfev : int
            Number of evaluations of `fun`.
        njev : int
            Number of evaluations of `jac`.
        rtol : float
            Relative tolerance in effect at the end of the solve.
        atol : float
            Absolute tolerance in effect at the end of the solve.

    Warns
    -----
    OptimizeWarning
        If the tolerances could not be achieved and were increased.

    See Also
    --------
    fixed_point : Find a fixed point of a function.

    Notes
    -----
    Convergence is guaranteed for almost all starting points inside a ball if `fun` is
    twice continuously differentiable and :math:`x \cdot f(x) \ge 0` on its surface.
    The sign of `fun` therefore matters: if a solve fails, it can be worth trying
    ``-fun(x)``.

    The curve is followed with a predictor-corrector algorithm. The corrector is a
    quasi-Newton iteration that usually evaluates the Jacobian only once per step. This is
    the ``qf`` solver of HOMPACK [1]_ [2]_, as modernized in the library hompack [3]_.

    Convergence is judged by the length of the last correction, not by the value of `fun`.
    If `fun` is noisy, the solution cannot be more accurate than the noise allows, even if
    `rtol` and `atol` are smaller and `success` is true.

    Exceptions raised by `fun`, `jac` or `callback` are propagated.

    References
    ----------
    .. [1] L. T. Watson, S. C. Billups and A. P. Morgan, "Algorithm 652: HOMPACK: a suite
       of codes for globally convergent homotopy algorithms", ACM Trans. Math. Softw.
       13(3), 281-310, 1987. :doi:`10.1145/29380.214343`
    .. [2] L. T. Watson, M. Sosonkina, R. C. Melville, A. P. Morgan and H. F. Walker,
       "Algorithm 777: HOMPACK90: a suite of Fortran 90 codes for globally convergent
       homotopy algorithms", ACM Trans. Math. Softw. 23(4), 514-549, 1997.
       :doi:`10.1145/279232.279235`
    .. [3] https://github.com/HugoMVale/hompack

    Examples
    --------
    >>> import numpy as np
    >>> from homotopylib import root
    >>> def fun(x):
    ...     return [x[0] + 0.5*(x[0] - x[1])**3 - 1.0, 0.5*(x[1] - x[0])**3 + x[1]]
    >>> def jac(x):
    ...     d = 1.5*(x[0] - x[1])**2
    ...     return [[1 + d, -d], [-d, 1 + d]]
    >>> sol = root(fun, [0, 0], jac=jac)
    >>> sol.success
    True
    >>> np.round(sol.x, 7)
    array([0.8411639, 0.1588361])
    """
    return _solve(
        Kind.ROOT,
        fun,
        x0,
        args,
        jac,
        callback,
        rtol=rtol,
        atol=atol,
        maxiter=maxiter,
        track_rtol=track_rtol,
        track_atol=track_atol,
        min_step=min_step,
        max_step=max_step,
        min_factor=min_factor,
        max_factor=max_factor,
    )


def fixed_point(
    fun: Callable[..., ArrayLike],
    x0: ArrayLike,
    args: Any = (),
    *,
    jac: Callable[..., ArrayLike] | None = None,
    rtol: float = 1e-10,
    atol: float = 1e-10,
    maxiter: int = 1000,
    callback: Callable[[OptimizeResult], object] | None = None,
    track_rtol: float | None = None,
    track_atol: float | None = None,
    min_step: float | None = None,
    max_step: float | None = None,
    min_factor: float = 0.1,
    max_factor: float = 7.0,
) -> OptimizeResult:
    r"""Find a fixed point of a function with a homotopy method.

    The solution of :math:`f(x) = x` is found by following the curve of solutions of

    .. math:: \lambda (x - f(x)) + (1 - \lambda)(x - x_0) = 0

    from :math:`x = x_0` at :math:`\lambda = 0` to :math:`\lambda = 1`.

    Parameters
    ----------
    fun : callable
        Function ``fun(x, *args)``, where ``x`` is an array of shape (n,). It must return
        an array of shape (n,).
    x0 : array_like
        Starting point, of shape (n,).
    args : tuple, optional
        Extra arguments of `fun` and `jac`.
    jac : callable
        Jacobian ``jac(x, *args)`` of `fun`, of shape (n, n). It is required in this
        version.
    rtol : float, optional
        Relative tolerance of the solution. The default is 1e-10.
    atol : float, optional
        Absolute tolerance of the solution. The default is 1e-10.
    maxiter : int, optional
        Maximum number of steps along the curve. The default is 1000.
    callback : callable, optional
        Function called after every step along the curve; see `root`.
    track_rtol : float, optional
        Relative tolerance of the points along the curve; see `root`.
    track_atol : float, optional
        Absolute tolerance of the points along the curve; see `root`.
    min_step : float, optional
        Minimum length of a step; see `root`.
    max_step : float, optional
        Maximum length of a step; see `root`.
    min_factor : float, optional
        Minimum ratio between the lengths of consecutive steps; see `root`.
    max_factor : float, optional
        Maximum ratio between the lengths of consecutive steps; see `root`.

    Returns
    -------
    OptimizeResult
        Solution and information about the solve; see `root` for the fields.

    See Also
    --------
    root : Find a root of a function. It describes the method and the result.

    Notes
    -----
    Convergence is guaranteed for almost all starting points inside a ball if `fun` is
    twice continuously differentiable and maps that ball into itself.

    Examples
    --------
    >>> import numpy as np
    >>> from homotopylib import fixed_point
    >>> sol = fixed_point(np.cos, 0.0, jac=lambda x: -np.sin(x))
    >>> np.round(sol.x, 7)
    array([0.7390851])
    """
    return _solve(
        Kind.FIXED_POINT,
        fun,
        x0,
        args,
        jac,
        callback,
        rtol=rtol,
        atol=atol,
        maxiter=maxiter,
        track_rtol=track_rtol,
        track_atol=track_atol,
        min_step=min_step,
        max_step=max_step,
        min_factor=min_factor,
        max_factor=max_factor,
    )
