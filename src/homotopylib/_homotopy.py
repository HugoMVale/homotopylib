"""The homotopy map and its derivatives, built from the functions of the user."""

import enum
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import scipy.sparse as sp
from numpy.typing import ArrayLike, NDArray

from homotopylib._numdiff import (
    Sparsity,
    approximate_jacobian,
    approximate_sparse_jacobian,
)
from homotopylib._numerics import is_finite
from homotopylib._result import SolveFailure, Status
from homotopylib._typing import DifferenceMethod, F64Array


class Kind(enum.Enum):
    """Type of problem."""

    ROOT = enum.auto()
    FIXED_POINT = enum.auto()
    CURVE = enum.auto()


class Linearization(NamedTuple):
    """Derivatives of the homotopy map at a point.

    The derivative with respect to `x` is `scale*jac + shift*I`. It is not formed here,
    because the best way to do so depends on how the matrix is stored.
    """

    drho_dlam: F64Array
    jac: Any
    """Dense array or `csc_array`."""
    scale: float
    shift: float


def reshape(array: NDArray[Any], name: str, shape: tuple[int, ...]) -> NDArray[Any]:
    """Check the shape of a value returned by the user."""
    if array.shape == shape:
        return array
    if array.size != 1 or np.prod(shape) != 1:
        raise ValueError(
            f"`{name}` must return an array of shape {shape}, but got {array.shape}."
        )
    return array.reshape(shape)


def as_float_array(value: ArrayLike, name: str, shape: tuple[int, ...]) -> F64Array:
    """Convert a value returned by the user to a real array of the given shape.

    Scalars are accepted where the shape has a single element.
    """
    array = np.asarray(value)
    if not np.can_cast(array.dtype, np.float64, casting="same_kind"):
        raise TypeError(f"`{name}` must return real numbers, but got {array.dtype}.")
    return reshape(array, name, shape).astype(np.float64, copy=False)


def _as_csc(matrix: Any, shape: tuple[int, int]) -> sp.csc_array:
    """Convert a sparse Jacobian returned by the user to canonical format."""
    if not np.can_cast(matrix.dtype, np.float64, casting="same_kind"):
        raise TypeError(f"`jac` must return real numbers, but got {matrix.dtype}.")
    if matrix.shape != shape:
        raise ValueError(
            f"`jac` must return an array of shape {shape}, but got {matrix.shape}."
        )
    jac = sp.csc_array(matrix, dtype=np.float64)
    if not jac.has_canonical_format:
        jac = jac.copy()
        jac.sum_duplicates()
    return jac


def _finite[T](array: T) -> T:
    """Return a dense array, or a `csc_array`, if it is finite."""
    values: Any = array.data if isinstance(array, sp.csc_array) else array
    if not np.isfinite(values).all():
        raise SolveFailure(Status.NONFINITE)
    return array


class Homotopy:
    r"""Homotopy map of a problem.

    Points are vectors `y = (lam, x)`. For roots and fixed points, the map is
    \(\rho(\lambda, x) = \lambda g(x) + (1 - \lambda)(x - x_0)\), with \(g(x) = f(x)\) and
    \(g(x) = x - f(x)\), respectively. For curves, it is the function of the user.

    Parameters
    ----------
    kind : Kind
        Type of problem.
    fun : Callable
        Function `fun(x, *args)`, or `rho(lam, x, *args)` for curves.
    jac : Callable or DifferenceMethod
        Jacobian `jac(x, *args)` of `fun`. For curves, `jac(lam, x, *args)` returns the
        pair `(drho_dlam, drho_dx)`. Otherwise, the way to approximate it.
    x0 : F64Array
        Solution at `lam = 0`.
    args : tuple
        Extra arguments of `fun` and `jac`.
    sparsity : Sparsity or None
        Sparsity pattern of the derivatives with respect to `x`, if they are approximated
        and sparse.

    Attributes
    ----------
    sparse : bool
        Whether the Jacobian is sparse.
    nfev : int
        Number of calls of `fun`, also if they fail, and including those that approximate
        the Jacobian.
    njev : int
        Number of calls of `jac`, also if they fail.
    low_precision : bool
        Whether `fun` has returned numbers with less than double precision.
    """

    def __init__(
        self,
        kind: Kind,
        fun: Callable[..., ArrayLike],
        jac: Callable[..., Any] | DifferenceMethod,
        x0: F64Array,
        args: tuple[Any, ...] = (),
        sparsity: Sparsity | None = None,
    ) -> None:
        self.kind = kind
        self.x0 = x0
        self.n = x0.size
        self.nfev = 0
        self.njev = 0
        self.low_precision = False
        self._fun = fun
        self._jac = jac
        self._args = args
        self._sparsity = sparsity
        self._first_value: F64Array | None = None
        self._first_jacobian: Any = None
        if callable(jac):
            # What the user returns tells whether it is sparse. It is kept, because the
            # solve starts at this point. `fun` comes first, as in SciPy, because some
            # functions store results that `jac` needs
            y0 = np.concatenate(([0.0], x0))
            self._first_value = self.function_value(y0)
            self._first_jacobian = self._call_jacobian(y0)
            self.sparse = sp.issparse(self._derivatives_of(self._first_jacobian))
        else:
            self.sparse = sparsity is not None

    def value(self, y: F64Array) -> F64Array:
        """Evaluate the map.

        Raises
        ------
        SolveFailure
            If the value is not finite.
        """
        value = self.function_value(y)
        if self.kind is Kind.CURVE:
            return _finite(value)
        return self._combine(y, value)[0]

    def function_value(self, y: F64Array) -> F64Array:
        """Return the value of the function of the user, which may not be finite."""
        if self._first_value is not None:
            # Evaluated in advance at the starting point. It is not always needed there
            value, self._first_value = self._first_value, None
            if y[0] == 0 and np.array_equal(y[1:], self.x0):
                return value
        return self._call(y if self.kind is Kind.CURVE else y[1:])

    def linearize(self, y: F64Array) -> tuple[F64Array, Linearization]:
        """Evaluate the map and its derivatives.

        Raises
        ------
        SolveFailure
            If a value is not finite.
        """
        if self.kind is Kind.CURVE:
            rho = self.value(y)
            return rho, self._linearize_curve(y, rho)
        value = self.function_value(y)
        rho, drho_dlam = self._combine(y, value)
        jac = _finite(self._jacobian(y, value))
        lam = float(y[0])
        if self.kind is Kind.FIXED_POINT:
            return rho, Linearization(_finite(drho_dlam), jac, -lam, 1.0)
        return rho, Linearization(_finite(drho_dlam), jac, lam, 1.0 - lam)

    def derivatives(self, y: F64Array) -> Linearization:
        """Evaluate the derivatives of the map, and the map itself only if necessary.

        Raises
        ------
        SolveFailure
            If a value is not finite.
        """
        if self.kind is Kind.CURVE and callable(self._jac):
            return self._linearize_curve(y, None)
        return self.linearize(y)[1]

    def _call(self, point: NDArray[Any]) -> NDArray[Any]:
        """Evaluate the function of the user at `x`, or at `(lam, x)` for curves.

        The function gets a copy of `x`, which it can modify or keep. The array that it
        returns is copied, because it can be reused. The value is complex if `point` is.
        """
        self.nfev += 1
        if self.kind is Kind.CURVE:
            name = "rho"
            value = self._fun(point[0].item(), point[1:].copy(), *self._args)
        else:
            name = "fun"
            value = self._fun(point.copy(), *self._args)

        if point.dtype.kind == "c":
            array = np.asarray(value)
            if array.dtype.kind != "c":
                raise TypeError(
                    f"With `jac='cs'`, `{name}` must return complex numbers if its "
                    f"argument is complex, but got {array.dtype}."
                )
            return reshape(array, name, (self.n,)).astype(np.complex128)
        array = np.asarray(value)
        if array.dtype == np.float64 and array.shape == self.x0.shape:
            return array.copy()
        if array.dtype.kind == "f" and array.dtype.itemsize < 8:
            self.low_precision = True
        return as_float_array(array, name, (self.n,)).copy()

    def _combine(self, y: F64Array, value: F64Array) -> tuple[F64Array, F64Array]:
        """Return the map and its derivative with respect to `lam`, given `fun(x)`."""
        x = y[1:]
        with np.errstate(all="ignore"):
            if self.kind is Kind.FIXED_POINT:
                drho_dlam = self.x0 - value
            else:
                drho_dlam = value - x + self.x0
            if y[0] == 1:
                # The same, but without cancellation, which matters if `value` is small
                rho = x - value if self.kind is Kind.FIXED_POINT else value
            else:
                rho = x - self.x0 + y[0] * drho_dlam
        if not is_finite(rho):
            raise SolveFailure(Status.NONFINITE)
        return rho, drho_dlam

    def _call_jacobian(self, y: F64Array) -> Any:
        """Evaluate the Jacobian function of the user."""
        assert callable(self._jac)
        if self._first_jacobian is not None:
            # Evaluated in advance at the starting point, where this is called first
            value, self._first_jacobian = self._first_jacobian, None
            return value
        self.njev += 1
        x = y[1:].copy()
        if self.kind is not Kind.CURVE:
            return self._jac(x, *self._args)
        pair = self._jac(float(y[0]), x, *self._args)
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise TypeError("`jac` must return a tuple `(drho_dlam, drho_dx)`.")
        return pair

    def _derivatives_of(self, value: Any) -> Any:
        """Return the part with the derivatives with respect to `x`."""
        return value[1] if self.kind is Kind.CURVE else value

    def _convert(self, jac: Any) -> Any:
        """Check a Jacobian returned by the user, and store it as the solver expects."""
        shape = (self.n, self.n)
        if self.sparse:
            if not sp.issparse(jac):
                jac = sp.csc_array(as_float_array(jac, "jac", shape))
            return _as_csc(jac, shape)
        if sp.issparse(jac):
            jac = jac.toarray()
        return as_float_array(jac, "jac", shape)

    def _jacobian(self, y: F64Array, value: F64Array) -> Any:
        """Return the Jacobian of `fun` at `x`, where its value is `value`."""
        if callable(self._jac):
            return self._convert(self._call_jacobian(y))
        x = y[1:]
        if self._sparsity is None:
            return approximate_jacobian(self._call, x, value, self._jac)
        return approximate_sparse_jacobian(
            self._call, x, value, self._jac, self._sparsity
        )[1]

    def _linearize_curve(self, y: F64Array, rho: F64Array | None) -> Linearization:
        """Return the derivatives of the map of the user, whose value is `rho`.

        The value is only necessary to approximate the derivatives.
        """
        if callable(self._jac):
            pair = self._call_jacobian(y)
            drho_dlam = as_float_array(pair[0], "jac", (self.n,))
            jac = self._convert(pair[1])
        else:
            assert rho is not None
            if self._sparsity is None:
                both = approximate_jacobian(
                    self._call, y, rho, self._jac, unit_interval=True
                )
                drho_dlam, jac = both[:, 0], both[:, 1:]
            else:
                drho_dlam, jac = approximate_sparse_jacobian(
                    self._call, y, rho, self._jac, self._sparsity, unit_interval=True
                )
                assert drho_dlam is not None
        return Linearization(_finite(drho_dlam), _finite(jac), 1.0, 0.0)
