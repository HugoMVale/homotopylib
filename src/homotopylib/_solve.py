"""Public functions."""

import inspect
import math
import operator
import warnings
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import OptimizeResult, OptimizeWarning

from homotopylib._autodiff import LIBRARIES, differentiate
from homotopylib._dense import DenseCorrector
from homotopylib._homotopy import Homotopy, Kind
from homotopylib._numdiff import METHODS, Sparsity
from homotopylib._numerics import EPS
from homotopylib._result import MESSAGES, Status
from homotopylib._sparse import SparseCorrector, create_linear_solver
from homotopylib._tracker import Settings, Tracker
from homotopylib._typing import F64Array, JacobianMethod, LinearSolverName, SparseLike

_LARGE_GROWTH = 1e6
"""Growth of `x` that suggests that the curve goes to infinity, if the solve fails."""

_OTHER_CURVES = {
    Kind.ROOT: "change the sign of `fun`, or the starting point",
    Kind.FIXED_POINT: "solve `fun(x) - x = 0` with `root`, or change the starting point",
    Kind.CURVE: "it may not reach `lam = 1`",
}
"""What to do if the curve goes to infinity."""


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


def _validate_scale(scale: ArrayLike | None, name: str, n: int) -> F64Array | None:
    """Check a scale, and return one number per element."""
    if scale is None:
        return None
    array = np.asarray(scale, dtype=np.float64)
    if array.shape not in ((), (n,)):
        raise ValueError(
            f"`{name}` must be a number or have shape {(n,)}, but got {array.shape}."
        )
    if not (np.isfinite(array).all() and (array > 0).all()):
        raise ValueError(f"`{name}` must be finite and positive.")
    return np.broadcast_to(array, (n,)).copy()


def _validate_number(value: float, name: str, *, zero: bool = False) -> float:
    value = float(value)
    if not (math.isfinite(value) and (value > 0 or (zero and value == 0))):
        bound = "nonnegative" if zero else "positive"
        raise ValueError(f"`{name}` must be finite and {bound}.")
    return value


def _validate_fun_eps(
    fun_eps: float | None, jac: Callable[..., Any] | JacobianMethod
) -> float:
    """Check the precision of the function, and substitute the default."""
    if fun_eps is None:
        return EPS
    if jac != "2-point" and jac != "3-point":
        raise ValueError("`fun_eps` requires `jac` to be None, '2-point' or '3-point'.")
    fun_eps = float(fun_eps)
    if not 0 < fun_eps < 1:
        raise ValueError("`fun_eps` must be between 0 and 1.")
    # For a function with 16 accurate digits, it can be slightly smaller
    return max(fun_eps, EPS)


def _validate_settings(
    kind: Kind,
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
    # The arc length of similar curves grows with `sqrt(n)`, and with the size of `x`
    usual_max_step = max(1.0, 0.1 * math.sqrt(n))
    max_relative_step = 0.0
    if max_step is None:
        max_step = usual_max_step
        max_relative_step = 0.05
    settings = Settings(
        rtol=rtol,
        atol=atol,
        track_rtol=_validate_number(track_rtol, "track_rtol"),
        track_atol=_validate_number(track_atol, "track_atol", zero=True),
        maxiter=maxiter,
        min_step=_validate_number(min_step, "min_step"),
        max_step=_validate_number(max_step, "max_step"),
        max_relative_step=max_relative_step,
        usual_max_step=usual_max_step,
        min_factor=_validate_number(min_factor, "min_factor"),
        max_factor=_validate_number(max_factor, "max_factor"),
        any_solution=kind is not Kind.CURVE,
    )
    if settings.min_step > settings.max_step:
        raise ValueError("`min_step` must not exceed `max_step`.")
    if settings.min_factor > 1 or settings.max_factor < 1:
        raise ValueError("`min_factor` must be at most 1, and `max_factor` at least 1.")
    return settings


def _takes_keyword(callback: Callable[..., object]) -> bool:
    """Whether a callback must be called with a keyword, as `minimize` does."""
    try:
        parameters = inspect.signature(callback).parameters
    except (TypeError, ValueError):
        # Not available for some functions that are not written in Python
        return False
    return set(parameters) == {"intermediate_result"}


def _result(**fields: Any) -> OptimizeResult:
    result = OptimizeResult()
    result.update(fields)
    return result


def _describe(status: Status, kind: Kind, x0: F64Array, x: F64Array, nit: int) -> str:
    """Return the message of a status, with a hint if the cause is probably known."""
    message = MESSAGES[status]
    if status in (Status.SUCCESS, Status.STOPPED):
        return message
    if status == Status.CORRECTOR_FAILED and kind is Kind.CURVE and nit == 0:
        return (
            f"{message} The first step failed: check that `x0` is a solution at "
            "`lam = 0`."
        )
    if np.abs(x).max() <= _LARGE_GROWTH * max(1.0, np.abs(x0).max()):
        return message
    return (
        f"{message} `x` has become very large, so the curve probably goes to infinity: "
        f"{_OTHER_CURVES[kind]}. If such large values are expected, set `x_scale`."
    )


def _solve(
    kind: Kind,
    fun: Callable[..., ArrayLike],
    x0: ArrayLike,
    args: Any,
    jac: Callable[..., Any] | JacobianMethod | None,
    jac_sparsity: SparseLike | None,
    fun_eps: float | None,
    x_scale: ArrayLike | None,
    fun_scale: ArrayLike | None,
    linear_solver: LinearSolverName,
    linear_solver_options: Mapping[str, Any] | None,
    callback: Callable[..., object] | None,
    **options: Any,
) -> OptimizeResult:
    """Solve a problem. The arguments are those of the public functions."""
    if not callable(fun):
        name = "rho" if kind is Kind.CURVE else "fun"
        raise TypeError(f"`{name}` must be callable.")
    if jac is None:
        jac = "2-point"
    if not callable(jac) and not (isinstance(jac, str) and jac in METHODS + LIBRARIES):
        names = ", ".join(map(repr, METHODS + LIBRARIES))
        raise ValueError(f"`jac` must be callable, None, or one of: {names}.")
    precision = _validate_fun_eps(fun_eps, jac)
    solver = create_linear_solver(linear_solver, linear_solver_options)
    if callback is not None and not callable(callback):
        raise TypeError("`callback` must be callable or None.")
    if not isinstance(args, tuple):
        args = (args,)
    x = _validate_x0(x0)
    settings = _validate_settings(kind, x.size, **options)
    x_scales = _validate_scale(x_scale, "x_scale", x.size)
    fun_scales = _validate_scale(fun_scale, "fun_scale", x.size)
    if kind is Kind.FIXED_POINT:
        # `fun(x)` has the units of `x`
        fun_scales = x_scales
    if x_scales is not None:
        with np.errstate(all="ignore"):
            x = x / x_scales
        if not np.isfinite(x).all():
            raise ValueError("`x0 / x_scale` must be finite.")

    sparsity = None
    if jac_sparsity is not None and not callable(jac):
        sparsity = Sparsity(jac_sparsity, x.size)
    if jac == "jax" or jac == "autograd":
        fun, jac = differentiate(jac, kind, fun, args, x.size, sparsity)
        args = ()

    homotopy = Homotopy(
        kind, fun, jac, x, args, sparsity, x_scales, fun_scales, precision
    )
    if homotopy.sparse:
        corrector = SparseCorrector(homotopy, solver)
    elif linear_solver == "direct":
        corrector = DenseCorrector(homotopy)
    else:
        raise ValueError(f"`linear_solver={linear_solver!r}` requires a sparse Jacobian.")

    def progress(tracker: Tracker) -> dict[str, Any]:
        return {
            "x": homotopy.original(tracker.y),
            "lam": float(tracker.y[0]),
            "arc_length": tracker.arc_length,
            "nit": tracker.nit,
            "nfev": homotopy.nfev,
            "njev": homotopy.njev,
        }

    notify: Callable[..., object] | None = callback
    takes_keyword = callback is not None and _takes_keyword(callback)

    def report(tracker: Tracker) -> bool:
        assert notify is not None
        intermediate_result = _result(**progress(tracker))
        try:
            if takes_keyword:
                notify(intermediate_result=intermediate_result)
            else:
                notify(intermediate_result)
        except StopIteration:
            return True
        return False

    tracker = Tracker(corrector, x, settings, None if callback is None else report)
    status = tracker.run()
    value = homotopy.original_value(tracker.y)

    if homotopy.low_precision:
        name = "rho" if kind is Kind.CURVE else "fun"
        warnings.warn(
            f"`{name}` returns numbers with less than double precision, so the solution "
            "is less accurate than the tolerances. If it uses JAX, enable double "
            "precision with `jax.config.update('jax_enable_x64', True)`.",
            OptimizeWarning,
            stacklevel=3,
        )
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
        message=_describe(status, kind, x, tracker.y[1:], tracker.nit),
        fun=value,
        rtol=tracker.rtol,
        atol=tracker.atol,
    )


def root(
    fun: Callable[..., ArrayLike],
    x0: ArrayLike,
    args: Any = (),
    *,
    jac: Callable[..., SparseLike] | JacobianMethod | None = None,
    jac_sparsity: SparseLike | None = None,
    fun_eps: float | None = None,
    x_scale: ArrayLike | None = None,
    fun_scale: ArrayLike | None = None,
    linear_solver: LinearSolverName = "direct",
    linear_solver_options: Mapping[str, Any] | None = None,
    rtol: float = 1e-10,
    atol: float = 1e-10,
    maxiter: int = 1000,
    callback: Callable[..., object] | None = None,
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
    jac : callable or {'2-point', '3-point', 'cs', 'jax', 'autograd'}, optional
        Jacobian of `fun`, or the way to approximate it:

        * callable : function ``jac(x, *args)`` that returns an array of shape (n, n). Its
          element (i, j) is the derivative of ``fun(x)[i]`` with respect to ``x[j]``. If
          it returns a sparse array, sparse linear algebra is used. The function can come
          from an automatic differentiation library.
        * '2-point' (default) : forward differences, with ``n`` evaluations of `fun` per
          Jacobian.
        * '3-point' : central differences, more accurate, with ``2*n`` evaluations.
        * 'cs' : complex step, as accurate as an analytical Jacobian, with ``n``
          evaluations. `fun` must be analytic, and also work for complex ``x``; for
          example, it must not use ``abs`` or the real part of a number.
        * 'jax' : automatic differentiation with JAX, which must be installed and use
          double precision. `fun` must use ``jax.numpy``. It is compiled, so it must not
          have side effects.
        * 'autograd' : automatic differentiation with autograd, which must be installed.
          `fun` must use ``autograd.numpy``.
    jac_sparsity : {array_like, sparse array}, optional
        Sparsity pattern of the Jacobian, of shape (n, n), used to approximate it with few
        evaluations of `fun`. An element of the Jacobian can be different from zero where
        this matrix has a nonzero or, if it is sparse, a stored element. The solver then
        uses sparse linear algebra. Automatic differentiation uses the pattern too.
        It has no effect if `jac` is callable: what `jac` returns determines whether the
        Jacobian is sparse.
    fun_eps : float, optional
        Relative precision of the values of `fun`, which determines the steps of the
        finite differences. If `fun` contains numerical noise, for example because it
        solves a differential equation or another iterative problem, it is critical to set
        `fun_eps` to about ``10**-n``, where ``n`` is the number of accurate digits in the
        values that it returns, relative to their typical size. Otherwise, the solve can
        fail, or report a wrong solution as a success. The default assumes that `fun` is
        as accurate as double precision allows. Only for '2-point' and '3-point'.
    x_scale : array_like, optional
        Typical size of each unknown, a number or an array of shape (n,). Set it if the
        unknowns have different units, or are far from one. The solver works with
        ``x / x_scale``, so the scale changes the curve, the steps and the meaning of the
        tolerances, but not the solution. The default is 1.
    fun_scale : array_like, optional
        Typical size of the terms of each equation, a number or an array of shape (n,).
        The solver works with ``fun(x) / fun_scale``, which it adds to ``x / x_scale``, so
        both should have similar sizes. The default is 1.
    linear_solver : {'direct', 'iterative'}, optional
        Method that solves the linear systems if the Jacobian is sparse:

        * 'direct' (default) : LU factorization. It is robust, and detects if the Jacobian
          loses rank.
        * 'iterative' : GMRES, with an incomplete factorization as the preconditioner. It
          is for large problems whose factorization takes too much time or memory, such as
          those in three dimensions. It can fail, and may not detect a loss of rank.
    linear_solver_options : dict, optional
        Options of `linear_solver`, for expert users. The defaults may change.

        * ``linear_solver='direct'`` : no options.
        * ``linear_solver='iterative'`` : more fill-in makes the preconditioner better,
          but also slower to compute and to apply. The two options that control it are
          those of `scipy.sparse.linalg.spilu`.

          drop_tol : float
              Threshold below which elements of the incomplete factors are dropped, from 0
              to 1. The default is 0.03.
          fill_factor : float
              Largest ratio between the numbers of nonzeros of the factors and of the
              matrix, at least 1. The default is 2.

              This and `drop_tol` are initial values. If the solver repeatedly fails to
              converge, `fill_factor` is doubled and `drop_tol` is divided by 10, up to
              three times.
          restart : int
              Iterations of GMRES between restarts. More iterations help if the
              convergence is slow, but need more memory. The default is 50.
    rtol : float, optional
        Relative tolerance of the solution. The default is 1e-10. The error of
        ``x / x_scale`` is about ``rtol*norm(x / x_scale) + atol``.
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
        Minimum length of a step that did not fail. The default is
        ``(sqrt(n + 1) + 4)*eps``, where ``eps`` is the machine precision.
    max_step : float, optional
        Maximum length of a step, before the correction that returns to the curve. The
        default is ``max(1, 0.1*sqrt(n), 0.05*norm(y))``, where
        ``y = (lam, x / x_scale)`` is the current point.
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
            * -7 : a sparse linear system could not be solved accurately.
        message : str
            Description of `status`.
        fun : ndarray, shape (n,)
            Value of `fun` at `x`.
        lam : float
            Homotopy parameter at `x`; 1 if `success`.
        arc_length : float
            Length of the curve followed, in the space of ``(lam, x / x_scale)``.
        nit : int
            Number of steps along the curve.
        nfev : int
            Number of evaluations of `fun`, including those that approximate the
            Jacobian.
        njev : int
            Number of evaluations of `jac`, or of the Jacobian by automatic
            differentiation; zero if it is approximated.
        rtol : float
            Relative tolerance in effect at the end of the solve.
        atol : float
            Absolute tolerance in effect at the end of the solve.

    Warns
    -----
    OptimizeWarning
        If the tolerances could not be achieved and were increased, or if `fun` returns
        numbers with less than double precision.

    See Also
    --------
    fixed_point : Find a fixed point of a function.
    track_curve : Follow the curve of solutions of any homotopy map.

    Notes
    -----
    Convergence is guaranteed for almost all starting points inside a ball if `fun` is
    twice continuously differentiable and :math:`x \cdot f(x) \ge 0` on its surface.
    The sign of `fun` therefore matters: if a solve fails, it can be worth trying
    ``-fun(x)``.

    With finite differences, a Jacobian that loses rank may not be detected, and the solve
    may instead end with another status.

    The curve is followed with a predictor-corrector algorithm. If the Jacobian is
    dense, the corrector is a quasi-Newton iteration that usually evaluates the Jacobian
    only once per step. If it is sparse, the corrector is a Newton iteration, which
    evaluates it several times per step. These are the ``qf`` and ``qs`` solvers of
    HOMPACK [1]_ [2]_, as modernized in the library hompack [3]_.

    For large problems, a sparse Jacobian saves much time and memory. By default, the
    linear systems are solved with a sparse LU factorization, whose cost depends on the
    structure of the Jacobian: it is low for problems in one or two dimensions, and high
    in three, where ``linear_solver='iterative'`` can be much faster.

    With ``jac='jax'``, compiling `fun` and its Jacobian takes a fraction of a second at
    every solve. To solve many problems, compile them once and pass the results:
    ``root(jax.jit(fun), x0, jac=jax.jit(jax.jacfwd(fun)))``.

    If the unknowns or the equations have different units, set `x_scale` and `fun_scale`.
    Otherwise, the solve can easily fail.

    The solution is verified with Newton steps at ``lam = 1``. If `fun` is noisy, they
    stop decreasing before the tolerances are reached. The solution is then accepted if
    it is accurate enough, and `rtol` and `atol` are increased. With finite differences,
    this verification is only reliable if `fun_eps` is not much smaller than the noise.

    `fun` can be evaluated far from the curve. If it is not defined there, it must return
    NaN. The solver then tries a shorter step. Exceptions raised by `fun`, `jac` or
    `callback` are propagated.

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

    Without `jac`, the Jacobian is approximated by finite differences:

    >>> np.round(root(fun, [0, 0]).x, 7)
    array([0.8411639, 0.1588361])

    A large problem with a tridiagonal Jacobian, which is approximated with only 3
    evaluations of the function:

    >>> from scipy import sparse
    >>> n = 1000
    >>> A = sparse.diags_array([-1.0, 2.0, -1.0], offsets=[-1, 0, 1], shape=(n, n))
    >>> sol = root(lambda x: x**3 + A @ x - 1.0, np.zeros(n), jac_sparsity=A)
    >>> np.round(sol.x[[0, n // 2]], 6)
    array([0.756937, 1.      ])
    """
    return _solve(
        Kind.ROOT,
        fun,
        x0,
        args,
        jac,
        jac_sparsity,
        fun_eps,
        x_scale,
        fun_scale,
        linear_solver,
        linear_solver_options,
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
    jac: Callable[..., SparseLike] | JacobianMethod | None = None,
    jac_sparsity: SparseLike | None = None,
    fun_eps: float | None = None,
    x_scale: ArrayLike | None = None,
    linear_solver: LinearSolverName = "direct",
    linear_solver_options: Mapping[str, Any] | None = None,
    rtol: float = 1e-10,
    atol: float = 1e-10,
    maxiter: int = 1000,
    callback: Callable[..., object] | None = None,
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
    jac : callable or {'2-point', '3-point', 'cs', 'jax', 'autograd'}, optional
        Jacobian ``jac(x, *args)`` of `fun`, of shape (n, n), or the way to approximate
        it; see `root`. The default is '2-point'.
    jac_sparsity : {array_like, sparse array}, optional
        Sparsity pattern of the Jacobian, to approximate it with few evaluations; see
        `root`.
    fun_eps : float, optional
        Relative precision of the values of `fun`. If they contain numerical noise, it is
        critical to set it to about ``10**-n``, where ``n`` is the number of accurate
        digits; see `root`.
    x_scale : array_like, optional
        Typical size of each unknown; see `root`. It also applies to `fun`.
    linear_solver : {'direct', 'iterative'}, optional
        Method that solves the linear systems if the Jacobian is sparse; see `root`.
    linear_solver_options : dict, optional
        Options of `linear_solver`; see `root`.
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
    track_curve : Follow the curve of solutions of any homotopy map.

    Notes
    -----
    Convergence is guaranteed for almost all starting points inside a ball if `fun` is
    twice continuously differentiable and maps that ball into itself.

    Examples
    --------
    >>> import numpy as np
    >>> from homotopylib import fixed_point
    >>> sol = fixed_point(np.cos, 0.0)
    >>> np.round(sol.x, 7)
    array([0.7390851])
    """
    return _solve(
        Kind.FIXED_POINT,
        fun,
        x0,
        args,
        jac,
        jac_sparsity,
        fun_eps,
        x_scale,
        None,
        linear_solver,
        linear_solver_options,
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


def track_curve(
    rho: Callable[..., ArrayLike],
    x0: ArrayLike,
    args: Any = (),
    *,
    jac: Callable[..., tuple[ArrayLike, SparseLike]] | JacobianMethod | None = None,
    jac_sparsity: SparseLike | None = None,
    fun_eps: float | None = None,
    x_scale: ArrayLike | None = None,
    linear_solver: LinearSolverName = "direct",
    linear_solver_options: Mapping[str, Any] | None = None,
    rtol: float = 1e-10,
    atol: float = 1e-10,
    maxiter: int = 1000,
    callback: Callable[..., object] | None = None,
    track_rtol: float | None = None,
    track_atol: float | None = None,
    min_step: float | None = None,
    max_step: float | None = None,
    min_factor: float = 0.1,
    max_factor: float = 7.0,
) -> OptimizeResult:
    r"""Follow the curve of solutions of a homotopy map.

    The solutions of :math:`\rho(\lambda, x) = 0` are followed from :math:`x = x_0` at
    :math:`\lambda = 0` to :math:`\lambda = 1`. The curve can have turning points, where
    :math:`\lambda` starts to decrease or to increase.

    Parameters
    ----------
    rho : callable
        Homotopy map ``rho(lam, x, *args)``, where ``lam`` is a number and ``x`` an array
        of shape (n,). It must return an array of shape (n,).
    x0 : array_like
        Solution at ``lam = 0``, of shape (n,).
    args : tuple, optional
        Extra arguments of `rho` and `jac`.
    jac : callable or {'2-point', '3-point', 'cs', 'jax', 'autograd'}, optional
        Jacobian of `rho`, or the way to approximate it; see `root`. The function
        ``jac(lam, x, *args)`` must return a tuple ``(drho_dlam, drho_dx)`` with the
        derivatives with respect to ``lam``, of shape (n,), and to ``x``, of shape (n, n),
        which can be sparse.
        The approximations need the evaluations of one more variable, ``lam``. The default
        is '2-point'.
    jac_sparsity : {array_like, sparse array}, optional
        Sparsity pattern of the Jacobian with respect to ``x``, to approximate it with few
        evaluations; see `root`.
    fun_eps : float, optional
        Relative precision of the values of `rho`. If they contain numerical noise, it is
        critical to set it to about ``10**-n``, where ``n`` is the number of accurate
        digits; see `root`.
    x_scale : array_like, optional
        Typical size of each unknown; see `root`. The elements of `rho` need no scale,
        because their size does not change the curve.
    linear_solver : {'direct', 'iterative'}, optional
        Method that solves the linear systems if the Jacobian is sparse; see `root`.
    linear_solver_options : dict, optional
        Options of `linear_solver`; see `root`.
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
        Solution at ``lam = 1`` and information about the solve; see `root` for the
        fields.

    See Also
    --------
    root : Find a root of a function. It describes the method and the result.
    fixed_point : Find a fixed point of a function.

    Notes
    -----
    The map must be twice continuously differentiable, and its Jacobian with respect to
    ``(lam, x)`` must have full rank along the curve. At ``lam = 0``, the Jacobian with
    respect to ``x`` must be nonsingular.

    `x0` must be a solution at ``lam = 0``, which is not checked. A small error is
    corrected by the first step. Otherwise, the solve usually fails, or it can follow
    another curve.

    The last step ends exactly at ``lam = 1``, so `rho` can be undefined beyond it.
    However, the iterations of the corrector can leave the interval from 0 to 1, up to -1
    and 2. Where `rho` is not defined, it must return NaN. The solver then tries a shorter
    step.

    A long step can jump over turning points of the curve. Reduce `max_step` if they are
    of interest.

    Examples
    --------
    Follow the steady states of an exothermic reaction, from no heat release to its full
    value, through two turning points:

    >>> import numpy as np
    >>> from homotopylib import track_curve
    >>> def rho(lam, x, heat):
    ...     return x - lam*heat*np.exp(x/(1 + 0.2*x))
    >>> lams = []
    >>> sol = track_curve(rho, 0.0, args=(0.8,), callback=lambda r: lams.append(r.lam))
    >>> sol.success
    True
    >>> bool(np.min(np.diff(lams)) < 0)
    True
    """
    return _solve(
        Kind.CURVE,
        rho,
        x0,
        args,
        jac,
        jac_sparsity,
        fun_eps,
        x_scale,
        None,
        linear_solver,
        linear_solver_options,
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
