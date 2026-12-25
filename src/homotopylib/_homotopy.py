"""The homotopy map and its derivatives, built from the functions of the user."""

import enum
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from homotopylib._numdiff import approximate_jacobian
from homotopylib._result import SolveFailure, Status
from homotopylib._typing import DifferenceMethod, F64Array


class Kind(enum.Enum):
    """Type of problem."""

    ROOT = enum.auto()
    FIXED_POINT = enum.auto()
    CURVE = enum.auto()


class Linearization(NamedTuple):
    """Value and derivatives of the homotopy map at a point.

    The derivative with respect to `x` is `scale*jac + shift*I`. It is not formed here,
    because the best way to do so depends on how the matrix is stored.
    """

    rho: F64Array
    drho_dlam: F64Array
    jac: F64Array
    scale: float
    shift: float


def _reshape(array: NDArray[Any], name: str, shape: tuple[int, ...]) -> NDArray[Any]:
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
    return _reshape(array, name, shape).astype(np.float64, copy=False)


def _finite(array: F64Array) -> F64Array:
    """Return the array, if it is finite."""
    if not np.isfinite(array).all():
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

    Attributes
    ----------
    nfev : int
        Number of calls of `fun`, also if they fail, and including those that approximate
        the Jacobian.
    njev : int
        Number of calls of `jac`, also if they fail.
    """

    def __init__(
        self,
        kind: Kind,
        fun: Callable[..., ArrayLike],
        jac: Callable[..., Any] | DifferenceMethod,
        x0: F64Array,
        args: tuple[Any, ...] = (),
    ) -> None:
        self.kind = kind
        self.x0 = x0
        self.n = x0.size
        self.nfev = 0
        self.njev = 0
        self._fun = fun
        self._jac = jac
        self._args = args

    def value(self, y: F64Array) -> F64Array:
        """Evaluate the map.

        Raises
        ------
        SolveFailure
            If the value is not finite.
        """
        if self.kind is Kind.CURVE:
            return _finite(self._call(y))
        return self._combine(y, self._call(y[1:]))[0]

    def linearize(self, y: F64Array) -> Linearization:
        """Evaluate the map and its derivatives.

        Raises
        ------
        SolveFailure
            If a value is not finite.
        """
        lam = float(y[0])
        if self.kind is Kind.CURVE:
            rho = _finite(self._call(y))
            drho_dlam, jac = self._curve_jacobian(y, rho)
            scale, shift = 1.0, 0.0
        else:
            x = y[1:]
            value = self._call(x)
            rho, drho_dlam = self._combine(y, value)
            jac = self._jacobian(x, value)
            if self.kind is Kind.FIXED_POINT:
                scale, shift = -lam, 1.0
            else:
                scale, shift = lam, 1.0 - lam
        return Linearization(rho, _finite(drho_dlam), _finite(jac), scale, shift)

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
            return _reshape(array, name, (self.n,)).astype(np.complex128)
        return as_float_array(value, name, (self.n,)).copy()

    def _combine(self, y: F64Array, value: F64Array) -> tuple[F64Array, F64Array]:
        """Return the map and its derivative with respect to `lam`, given `fun(x)`."""
        x = y[1:]
        with np.errstate(all="ignore"):
            if self.kind is Kind.FIXED_POINT:
                drho_dlam = self.x0 - value
            else:
                drho_dlam = value - x + self.x0
            rho = x - self.x0 + y[0] * drho_dlam
        return _finite(rho), drho_dlam

    def _jacobian(self, x: F64Array, value: F64Array) -> F64Array:
        """Return the Jacobian of `fun` at `x`, where its value is `value`."""
        if not callable(self._jac):
            return approximate_jacobian(self._call, x, value, self._jac)
        self.njev += 1
        jac = self._jac(x.copy(), *self._args)
        return as_float_array(jac, "jac", (self.n, self.n))

    def _curve_jacobian(self, y: F64Array, rho: F64Array) -> tuple[F64Array, F64Array]:
        """Return the derivatives of the map of the user with respect to `lam` and `x`."""
        if not callable(self._jac):
            jac = approximate_jacobian(self._call, y, rho, self._jac, unit_interval=True)
            return jac[:, 0], jac[:, 1:]
        self.njev += 1
        pair = self._jac(float(y[0]), y[1:].copy(), *self._args)
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise TypeError("`jac` must return a tuple `(drho_dlam, drho_dx)`.")
        return (
            as_float_array(pair[0], "jac", (self.n,)),
            as_float_array(pair[1], "jac", (self.n, self.n)),
        )
