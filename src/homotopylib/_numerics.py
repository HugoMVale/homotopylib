"""Small numerical helpers."""

import math

import numpy as np
from numpy.typing import NDArray
from scipy.linalg.blas import dnrm2

EPS = float(np.finfo(np.float64).eps)


def norm(v: NDArray[np.float64]) -> float:
    """Euclidean norm of a vector, faster than `numpy.linalg.norm` for short ones."""
    return float(dnrm2(v))


def hermite[T: (float, NDArray[np.float64])](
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
