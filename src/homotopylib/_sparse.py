"""Sparse linear algebra and Newton corrector (the `qs` solver of hompack)."""

from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy.sparse.linalg import splu

from homotopylib._homotopy import Homotopy, Linearization
from homotopylib._numerics import EPS, norm
from homotopylib._result import SolveFailure, Status
from homotopylib._typing import F64Array

_MAX_NEWTON = 4
"""Newton iterations allowed in a step before the step size is reduced."""

_DIAGONAL_PIVOT = 1e-3
"""Smallest diagonal element accepted as a pivot, relative to the largest candidate."""

_MAX_CONDITION = 0.01 / EPS
"""Condition number above which a matrix is considered singular."""

_MAX_ERROR_FAST = 1e-12
"""Largest backward error that does not require a factorization with full pivoting."""

_MAX_ERROR = 1e-8
"""Largest backward error of an acceptable solution."""

_MAX_REFINEMENTS = 5


class AugmentedPattern:
    r"""Structure of the Jacobian with an additional dense column and a dense row.

    The matrix is

    \[ M = \begin{bmatrix} \partial\rho/\partial x & \partial\rho/\partial\lambda \\
    c_x^T & c_\lambda \end{bmatrix} \]

    Its rows and columns are permuted to reduce the fill-in of the LU factorization. The
    order is found for \(\partial\rho/\partial x\) alone; the dense row and column stay at
    the end, where they cause little fill-in. This is much faster than letting SuperLU
    order the complete matrix at every factorization.

    Parameters
    ----------
    jac : csc_array
        Matrix with the pattern of the Jacobian, in canonical format.

    Attributes
    ----------
    order : ndarray
        Row and column of the Jacobian at each position of the permuted matrix.
    """

    def __init__(self, jac: sp.csc_array) -> None:
        n = jac.shape[0]
        # Copies, because the user may change the matrix
        self._jac_indptr = jac.indptr.copy()
        self._jac_indices = jac.indices.copy()
        rows = jac.indices.astype(np.int64)
        columns = np.repeat(np.arange(n), np.diff(jac.indptr))
        self.order = _fill_reducing_order(n, rows, columns)

        # Position of each element, after sorting them by columns and merging the diagonal
        position = np.empty(n + 1, dtype=np.int64)
        position[self.order] = np.arange(n)
        position[n] = n
        every, last = np.arange(n), np.full(n, n)
        all_rows = np.concatenate((rows, every, every, last, [n]))
        all_columns = np.concatenate((columns, every, last, every, [n]))
        keys = position[all_columns] * (n + 1) + position[all_rows]
        unique, entry = np.unique(keys, return_inverse=True)
        self._n = n
        self._indices = (unique % (n + 1)).astype(np.intc)
        self._indptr = np.searchsorted(unique, np.arange(n + 2) * (n + 1)).astype(np.intc)
        nnz = rows.size
        self._jac_entry = entry[:nnz]
        self._diagonal_entry = entry[nnz : nnz + n]
        self._column_entry = entry[nnz + n : nnz + 2 * n]
        self._row_entry = entry[nnz + 2 * n :]

    def matches(self, jac: sp.csc_array) -> bool:
        """Whether a matrix has the same pattern."""
        return (
            jac.indices.size == self._jac_indices.size
            and np.array_equal(jac.indptr, self._jac_indptr)
            and np.array_equal(jac.indices, self._jac_indices)
        )

    def assemble(
        self, linearization: Linearization, last_row: F64Array
    ) -> tuple[sp.csc_array, float]:
        """Create the permuted matrix.

        Parameters
        ----------
        linearization : Linearization
            Derivatives of the homotopy map, with the pattern of this object.
        last_row : F64Array
            Last row of the matrix, in the order `(lam, x)`. It is multiplied by the size
            of the Jacobian, so that the accuracy does not depend on the scale of the map.

        Returns
        -------
        matrix : csc_array
            Permuted matrix.
        size : float
            Size of the Jacobian.
        """
        drho_dlam, jac, scale, shift = linearization
        data = np.zeros(self._indices.size)
        data[self._jac_entry] = scale * jac.data
        data[self._diagonal_entry] += shift
        data[self._column_entry] = drho_dlam
        size = float(np.abs(data).max())
        data[self._row_entry[:-1]] = size * last_row[1:]
        data[self._row_entry[-1]] = size * last_row[0]
        shape = (self._n + 1, self._n + 1)
        return sp.csc_array((data, self._indices, self._indptr), shape=shape), size


def _fill_reducing_order(
    n: int, rows: NDArray[Any], columns: NDArray[Any]
) -> NDArray[Any]:
    """Find an order of the rows and columns of a matrix that reduces its fill-in.

    SuperLU only gives its order together with a factorization. The one of a matrix with a
    dominant diagonal cannot fail, and follows that order.
    """
    diagonal = np.arange(n)
    values = np.concatenate((np.ones(rows.size), np.full(n, n + 1.0)))
    index = (np.concatenate((rows, diagonal)), np.concatenate((columns, diagonal)))
    matrix = sp.csc_array((values, index), shape=(n, n))
    lu = splu(
        matrix,
        permc_spec="MMD_AT_PLUS_A",
        diag_pivot_thresh=0.0,
        options={"SymmetricMode": True},
    )
    return np.argsort(lu.perm_c)


class LinearSystem:
    """LU factorization of a sparse matrix, with safeguards.

    The pivots are chosen on the diagonal if possible, which keeps the factors sparse, but
    does not bound their growth. If the result is not accurate, the matrix is factorized
    again with the largest element as the pivot.

    Parameters
    ----------
    matrix : csc_array
        Square matrix, already ordered to reduce the fill-in.

    Raises
    ------
    SolveFailure
        If the matrix is singular to working precision.
    """

    def __init__(self, matrix: sp.csc_array) -> None:
        # The largest element of each row is brought to one, so that the pivots and the
        # condition do not depend on the scale of the equations
        self._row_size = np.zeros(matrix.shape[0])
        np.maximum.at(self._row_size, matrix.indices, np.abs(matrix.data))
        if self._row_size.min() <= 0:
            raise SolveFailure(Status.RANK_LOSS)
        data = matrix.data / self._row_size[matrix.indices]
        structure = (matrix.indices, matrix.indptr)
        self._matrix = sp.csc_array((data, *structure), shape=matrix.shape)
        self._absolute = sp.csc_array((np.abs(data), *structure), shape=matrix.shape)
        self._row_norm = self._absolute @ np.ones(matrix.shape[0])
        self._full_pivoting = False
        self._lu: Any = None
        # A matrix that is not singular can look so if the factors have grown
        if not (self._factorize() or self._factorize(full_pivoting=True)):
            raise SolveFailure(Status.RANK_LOSS)

    def solve(self, b: F64Array) -> F64Array:
        """Solve the system, with iterative refinement.

        Raises
        ------
        SolveFailure
            If the solution is not accurate.
        """
        b = b / self._row_size
        x, error = self._refine(b)
        if not error <= _MAX_ERROR_FAST and not self._full_pivoting:
            if not self._factorize(full_pivoting=True):
                raise SolveFailure(Status.RANK_LOSS)
            x, error = self._refine(b)
        if not error <= _MAX_ERROR:
            raise SolveFailure(Status.LINEAR_FAILED)
        return x

    def _factorize(self, full_pivoting: bool = False) -> bool:
        """Compute the factors, and return whether the matrix is regular."""
        self._full_pivoting = full_pivoting
        try:
            self._lu = splu(
                self._matrix,
                permc_spec="NATURAL",
                diag_pivot_thresh=1.0 if full_pivoting else _DIAGONAL_PIVOT,
                options={"SymmetricMode": not full_pivoting},
            )
        except RuntimeError:
            # Exactly singular
            return False
        # The solution for a right-hand side without any structure is very large if the
        # matrix is nearly singular. This does not depend on the scale of the unknowns
        i = np.arange(1.0, self._row_size.size + 1)
        probe = (1 + 0.5 * np.sin(i**2)) * np.where(i % 2 == 0, -1.0, 1.0)
        with np.errstate(all="ignore"):
            size = self._absolute @ np.abs(self._lu.solve(probe))
        return bool(np.all(size <= _MAX_CONDITION))

    def _refine(self, b: F64Array) -> tuple[F64Array, float]:
        """Return a solution and its backward error."""
        with np.errstate(all="ignore"):
            x = self._lu.solve(b)
            residual, error = self._residual(b, x)
            for _ in range(_MAX_REFINEMENTS):
                if error <= 4 * EPS:
                    break
                refined = x + self._lu.solve(residual)
                new_residual, new_error = self._residual(b, refined)
                if not new_error < error:
                    break
                stalled = new_error > error / 2
                x, residual, error = refined, new_residual, new_error
                if stalled:
                    break
        return x, error

    def _residual(self, b: F64Array, x: F64Array) -> tuple[F64Array, float]:
        """Return the residual and the backward error of a solution.

        The error is the smallest relative change of the elements of the matrix and of `b`
        for which the solution is exact. In equations whose terms are all negligible, it
        is relative to a small multiple of the size of `x` (Arioli, Demmel and Duff,
        1989).
        """
        residual = b - self._matrix @ x
        size = np.abs(x)
        terms = np.abs(b) + self._absolute @ size
        smallest = x.size * EPS * self._row_norm * size.max()
        terms = np.maximum(np.maximum(terms, smallest), np.finfo(np.float64).tiny)
        return residual, float((np.abs(residual) / terms).max())


class SparseCorrector:
    """Newton corrector with a sparse LU factorization.

    Parameters
    ----------
    homotopy : Homotopy
        Homotopy map, whose Jacobian is sparse.
    """

    def __init__(self, homotopy: Homotopy) -> None:
        self._homotopy = homotopy
        self._n = homotopy.n
        self._pattern: AugmentedPattern | None = None

    def tangent(self, y: F64Array, previous: F64Array) -> F64Array:
        """Compute the unit tangent at `y`, at an acute angle with `previous`."""
        linearization = self._homotopy.derivatives(y)
        try:
            yp = self._kernel(linearization, previous)
        except SolveFailure:
            # The kernel may be orthogonal to `previous`. Use a vector without any
            # structure, which it is not orthogonal to, unless the rank is really lost
            vector = 1 + np.sin(np.arange(1.0, self._n + 2))
            yp = self._kernel(linearization, vector / norm(vector))
        yp /= norm(yp)
        return yp if yp @ previous >= 0 else -yp

    def correct_prediction(
        self,
        y: F64Array,
        yp: F64Array,
        z: F64Array,
        rtol: float,
        atol: float,
        rebuild: bool,
    ) -> F64Array | None:
        """Return the predicted point `z` to the curve, or None without convergence."""
        try:
            for _ in range(_MAX_NEWTON):
                dz = self.correct(z, yp)
                z = z + dz
                if norm(dz) <= rtol * norm(z) + atol:
                    return z
        except SolveFailure as failure:
            if failure.status is Status.RANK_LOSS:
                # The system is also singular if the curve has turned by 90 degrees
                raise SolveFailure(Status.RANK_LOSS, avoidable=True) from None
            raise
        return None

    def begin_final_search(self, y: F64Array, yp: F64Array) -> None:
        """Do nothing, because `correct` does not depend on the previous points."""

    def correct(self, z: F64Array, yp: F64Array) -> F64Array:
        """Compute the Newton step at `z`, in the hyperplane normal to `yp`."""
        rho, linearization = self._homotopy.linearize(z)
        pattern, matrix, _ = self._assemble(linearization, yp)
        rhs = np.zeros(self._n + 1)
        rhs[:-1] = -rho[pattern.order]
        return self._solve(pattern, matrix, rhs)

    def _kernel(self, linearization: Linearization, vector: F64Array) -> F64Array:
        """Find the vector in the kernel whose scalar product with `vector` is one."""
        pattern, matrix, size = self._assemble(linearization, vector)
        rhs = np.zeros(self._n + 1)
        rhs[-1] = size
        return self._solve(pattern, matrix, rhs)

    def _assemble(
        self, linearization: Linearization, last_row: F64Array
    ) -> tuple[AugmentedPattern, sp.csc_array, float]:
        jac: Any = linearization.jac
        if self._pattern is None or not self._pattern.matches(jac):
            self._pattern = AugmentedPattern(jac)
        return self._pattern, *self._pattern.assemble(linearization, last_row)

    def _solve(
        self, pattern: AugmentedPattern, matrix: sp.csc_array, rhs: F64Array
    ) -> F64Array:
        """Solve a system, and return the solution in the order `(lam, x)`."""
        solution = LinearSystem(matrix).solve(rhs)
        z = np.empty(self._n + 1)
        z[0] = solution[-1]
        z[1:][pattern.order] = solution[:-1]
        return z
