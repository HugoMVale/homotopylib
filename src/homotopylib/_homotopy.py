"""The homotopy map and its derivatives, built from the functions of the user."""

import enum
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from homotopylib._result import SolveFailure, Status
from homotopylib._typing import F64Array


class Kind(enum.Enum):
    """Type of problem."""

    ROOT = enum.auto()
    FIXED_POINT = enum.auto()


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


def as_float_array(value: ArrayLike, name: str, shape: tuple[int, ...]) -> F64Array:
    """Convert a value returned by the user to a real array of the given shape.

    Scalars are accepted where the shape has a single element.
    """
    array = np.asarray(value)
    if not np.can_cast(array.dtype, np.float64, casting="same_kind"):
        raise TypeError(f"`{name}` must return real numbers, but got {array.dtype}.")
    if array.shape != shape:
        if array.size != 1 or np.prod(shape) != 1:
            raise ValueError(
                f"`{name}` must return an array of shape {shape}, but got {array.shape}."
            )
        array = array.reshape(shape)
    return array.astype(np.float64, copy=False)


class Homotopy:
    r"""Homotopy map of a root-finding or fixed-point problem.

    With \(g(x) = f(x)\) for roots, and \(g(x) = x - f(x)\) for fixed points, the map is
    \(\rho(\lambda, x) = \lambda g(x) + (1 - \lambda)(x - x_0)\). Points are vectors
    `y = (lam, x)`.

    Parameters
    ----------
    kind : Kind
        Type of problem.
    fun : Callable
        Function `fun(x, *args)`.
    jac : Callable
        Jacobian `jac(x, *args)` of `fun`.
    x0 : F64Array
        Solution at `lam = 0`.
    args : tuple
        Extra arguments of `fun` and `jac`.

    Attributes
    ----------
    nfev : int
        Number of calls of `fun`, also if they fail.
    njev : int
        Number of calls of `jac`, also if they fail.
    """

    def __init__(
        self,
        kind: Kind,
        fun: Callable[..., ArrayLike],
        jac: Callable[..., ArrayLike],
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

    def _evaluate(self, y: F64Array) -> tuple[F64Array, F64Array]:
        """Return the map and its derivative with respect to `lam`."""
        # The user gets a copy, which can be modified or kept
        x = y[1:].copy()
        self.nfev += 1
        value = as_float_array(self._fun(x, *self._args), "fun", (self.n,))
        x = y[1:]
        with np.errstate(all="ignore"):
            if self.kind is Kind.FIXED_POINT:
                drho_dlam = self.x0 - value
            else:
                drho_dlam = value - x + self.x0
            rho = x - self.x0 + y[0] * drho_dlam
        if not np.isfinite(rho).all():
            raise SolveFailure(Status.NONFINITE)
        return rho, drho_dlam

    def value(self, y: F64Array) -> F64Array:
        """Evaluate the map.

        Raises
        ------
        SolveFailure
            If the value is not finite.
        """
        return self._evaluate(y)[0]

    def linearize(self, y: F64Array) -> Linearization:
        """Evaluate the map and its derivatives.

        Raises
        ------
        SolveFailure
            If a value is not finite.
        """
        rho, drho_dlam = self._evaluate(y)
        self.njev += 1
        jac = self._jac(y[1:].copy(), *self._args)
        jac = as_float_array(jac, "jac", (self.n, self.n))
        if not (np.isfinite(jac).all() and np.isfinite(drho_dlam).all()):
            raise SolveFailure(Status.NONFINITE)
        lam = float(y[0])
        if self.kind is Kind.FIXED_POINT:
            return Linearization(rho, drho_dlam, jac, -lam, 1.0)
        return Linearization(rho, drho_dlam, jac, lam, 1.0 - lam)
