"""Small numerical helpers."""

import math

import numpy as np
from scipy.linalg.blas import dnrm2

from homotopylib._typing import F64Array

EPS = float(np.finfo(np.float64).eps)


def norm(v: F64Array) -> float:
    """Euclidean norm of a vector, faster than `numpy.linalg.norm` for short ones."""
    return float(dnrm2(v))


def is_finite(v: F64Array) -> bool:
    """Whether all the elements of a vector are finite; fast for short ones."""
    # The norm is not finite if an element is not, or in the rare case that it overflows
    return math.isfinite(dnrm2(v)) or bool(np.isfinite(v).all())


def hermite[T: (float, F64Array)](
    y0: T, dy0: T, y1: T, dy1: T, width: float, s: float
) -> T:
    """Evaluate at `s` the cubic with the given values and slopes at 0 and `width`."""
    d01 = (y1 - y0) / width
    d001 = (d01 - dy0) / width
    d011 = (dy1 - d01) / width
    d0011 = (d011 - d001) / width
    return ((d0011 * (s - width) + d001) * s + dy0) * s + y0


def iteration_limit(rtol: float, atol: float) -> int:
    """Corrector iterations needed for a tolerance, with a modest rate of convergence."""
    return 2 * (int(abs(math.log10(rtol + atol))) + 1)
