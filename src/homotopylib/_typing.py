"""Type aliases."""

from typing import Literal

import numpy as np
import scipy.sparse as sp
from numpy.typing import ArrayLike, NDArray

type F64Array = NDArray[np.float64]
"""Array of double-precision numbers."""

type DifferenceMethod = Literal["2-point", "3-point", "cs"]
"""Way of approximating a Jacobian from the values of a function."""

type AutodiffLibrary = Literal["jax", "autograd"]
"""Library for automatic differentiation."""

type JacobianMethod = DifferenceMethod | AutodiffLibrary
"""Way of obtaining a Jacobian without a function of the user."""

type LinearSolverName = Literal["direct", "iterative"]
"""Method that solves sparse linear systems."""

type SparseMatrix = sp.sparray | sp.spmatrix
"""Any sparse array or matrix of SciPy."""

type SparseLike = ArrayLike | SparseMatrix
"""Dense or sparse matrix."""
