"""Approximation of Jacobians from the values of the function."""

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

from homotopylib._numerics import EPS
from homotopylib._typing import DifferenceMethod, F64Array

METHODS: tuple[DifferenceMethod, ...] = ("2-point", "3-point", "cs")

_COMPLEX_STEP = 1e-20
"""Step of the complex method, which has no roundoff error, so it can be very small."""


def _representable(x: float, h: float) -> float:
    """Adjust `h` so that `x + h` is exact."""
    return (x + h) - x


def approximate_jacobian(
    fun: Callable[[NDArray[Any]], NDArray[Any]],
    x: F64Array,
    f0: F64Array,
    method: DifferenceMethod,
    *,
    unit_interval: bool = False,
) -> F64Array:
    """Approximate the Jacobian of a function, one column at a time.

    Parameters
    ----------
    fun : Callable
        Function of a vector. It must return a new array at every call, which is complex
        if its argument is.
    x : F64Array
        Point where the Jacobian is approximated.
    f0 : F64Array
        Value of `fun` at `x`.
    method : DifferenceMethod
        `"2-point"` for forward differences, with one evaluation of `fun` per element of
        `x`; `"3-point"` for central differences, with two; or `"cs"` for a complex step,
        with one.
    unit_interval : bool
        Whether the first element of `x` is a homotopy parameter, so that the function may
        not be defined if it leaves the interval from 0 to 1. One-sided differences are
        used where necessary to avoid it.

    Returns
    -------
    F64Array
        Jacobian, of shape `(f0.size, x.size)`, stored by columns.
    """
    jac = np.empty((f0.size, x.size), order="F")

    if method == "cs":
        z = x.astype(np.complex128)
        for k in range(x.size):
            z[k] = complex(x[k], _COMPLEX_STEP)
            jac[:, k] = fun(z).imag / _COMPLEX_STEP
            z[k] = x[k]
        return jac

    relative_step = EPS ** (1 / 2 if method == "2-point" else 1 / 3)
    z = x.copy()

    def at(k: int, step: float) -> F64Array:
        z[k] = x[k] + step
        value = fun(z)
        z[k] = x[k]
        return value

    for k in range(x.size):
        xk = float(x[k])
        size = relative_step * max(abs(xk), 1.0)
        h = _representable(xk, size)
        limited = unit_interval and k == 0
        if limited and xk + h > 1:
            h = _representable(xk, -size)

        if method == "2-point":
            column = at(k, h) - f0
        elif limited and (h < 0 or xk < h):
            # One-sided formula of the same order
            h = _representable(xk, 2 * h) / 2
            column = 2 * at(k, h) - 1.5 * f0 - 0.5 * at(k, 2 * h)
        else:
            column = (at(k, h) - at(k, -h)) / 2
        with np.errstate(all="ignore"):
            jac[:, k] = column / h
    return jac
