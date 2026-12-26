"""Sparse linear algebra and Newton corrector (the `qs` solver of hompack)."""

import math
import operator
from collections.abc import Callable, Mapping
from typing import Any, Protocol

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy.sparse.csgraph import reverse_cuthill_mckee
from scipy.sparse.linalg import LinearOperator, gmres, spilu, splu

from homotopylib._homotopy import Homotopy, Linearization
from homotopylib._numerics import EPS, norm
from homotopylib._result import SolveFailure, Status
from homotopylib._typing import F64Array, LinearSolverName

_MAX_NEWTON = 4
"""Newton iterations allowed in a step before the step size is reduced."""

_DIAGONAL_PIVOT = 1e-3
"""Smallest diagonal element accepted as a pivot, relative to the largest candidate."""

_MAX_CONDITION = 0.01 / EPS
"""Condition number above which a matrix is considered singular."""

_LAST_ROW_SIZE = 1e-8
"""Size of the last row relative to the others, in the direct solver.

This row is dense. If it became a pivot early, the factors would be dense too, so it must
only be chosen if the Jacobian is nearly singular, as at the folds of the curve. The
errors due to other small pivots are removed by the iterative refinement.
"""

_MAX_ERROR_FAST = 1e-12
"""Largest backward error that does not require a factorization with full pivoting."""

_MAX_ERROR = 1e-8
"""Largest backward error of an acceptable solution."""

_MAX_REFINEMENTS = 5

type _Order = Callable[[int, NDArray[Any], NDArray[Any]], NDArray[Any]]
"""Function that finds an order for the elements `(rows, columns)` of a matrix."""


class AugmentedPattern:
    r"""Structure of the Jacobian with an additional dense column and a dense row.

    The matrix is

    \[ M = \begin{bmatrix} \partial\rho/\partial x & \partial\rho/\partial\lambda \\
    c_x^T & c_\lambda \end{bmatrix} \]

    Its rows and columns are permuted to suit the factorization. The order is found for
    \(\partial\rho/\partial x\) alone; the dense row and column stay at the end, where
    they cause little fill-in. This is much faster than letting SuperLU order the complete
    matrix at every factorization.

    Parameters
    ----------
    jac : csc_array
        Matrix with the pattern of the Jacobian, in canonical format.
    find_order : Callable
        Function that finds the order.

    Attributes
    ----------
    order : ndarray
        Row and column of the Jacobian at each position of the permuted matrix.
    """

    def __init__(self, jac: sp.csc_array, find_order: _Order) -> None:
        n = jac.shape[0]
        # Copies, because the user may change the matrix
        self._jac_indptr = jac.indptr.copy()
        self._jac_indices = jac.indices.copy()
        rows = jac.indices.astype(np.int64)
        columns = np.repeat(np.arange(n), np.diff(jac.indptr))
        self.order = find_order(n, rows, columns)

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


def _dominant_matrix(n: int, rows: NDArray[Any], columns: NDArray[Any]) -> sp.csc_array:
    """Create a matrix with the given elements and a dominant diagonal."""
    diagonal = np.arange(n)
    values = np.concatenate((np.ones(rows.size), np.full(n, n + 1.0)))
    index = (np.concatenate((rows, diagonal)), np.concatenate((columns, diagonal)))
    return sp.csc_array((values, index), shape=(n, n))


def minimum_degree_order(
    n: int, rows: NDArray[Any], columns: NDArray[Any]
) -> NDArray[Any]:
    """Find an order that reduces the fill-in of a complete factorization.

    SuperLU only gives its order together with a factorization. An incomplete one, without
    any fill-in, uses the same order and is much cheaper. It cannot fail, because the
    diagonal is dominant.
    """
    ilu = spilu(
        _dominant_matrix(n, rows, columns),
        drop_tol=1.0,
        fill_factor=1.0,
        permc_spec="MMD_AT_PLUS_A",
        diag_pivot_thresh=0.0,
        options={"SymmetricMode": True},
    )
    return np.argsort(ilu.perm_c)


def bandwidth_order(n: int, rows: NDArray[Any], columns: NDArray[Any]) -> NDArray[Any]:
    """Find an order that reduces the bandwidth, which suits incomplete factorizations."""
    matrix = sp.csr_array(_dominant_matrix(n, rows, columns))
    return reverse_cuthill_mckee(matrix, symmetric_mode=False).astype(np.int64)


def _scale_rows(matrix: sp.csc_array) -> tuple[sp.csc_array, F64Array]:
    """Bring the largest element of each row to one, and return the previous ones.

    The pivots and the condition then do not depend on the scale of the equations.
    """
    size = np.zeros(matrix.shape[0])
    np.maximum.at(size, matrix.indices, np.abs(matrix.data))
    if size.min() <= 0:
        raise SolveFailure(Status.RANK_LOSS)
    data = matrix.data / size[matrix.indices]
    scaled = sp.csc_array((data, matrix.indices, matrix.indptr), shape=matrix.shape)
    return scaled, size


class LinearSystem:
    """LU factorization of a sparse matrix whose last row is dense, with safeguards.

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
        self._matrix, self._row_size = _scale_rows(matrix)
        last = self._matrix.indices == matrix.shape[0] - 1
        self._matrix.data[last] *= _LAST_ROW_SIZE
        self._row_size[-1] /= _LAST_ROW_SIZE
        self._absolute = abs(self._matrix)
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
        probe[-1] *= _LAST_ROW_SIZE
        with np.errstate(all="ignore"):
            size = self._absolute @ np.abs(self._lu.solve(probe))
            size[-1] /= _LAST_ROW_SIZE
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


class LinearSolver(Protocol):
    """Method that solves the linear systems of the corrector."""

    @property
    def find_order(self) -> _Order:
        """Function that finds the best order of the rows and columns."""
        ...

    def solve(
        self, matrix: sp.csc_array, b: F64Array, guess: F64Array | None = None
    ) -> F64Array:
        """Solve a system.

        `guess` is an approximate solution. It is only given for the systems that define
        the tangent, which must be solved more accurately than those of the corrector.
        Failures are raised as `SolveFailure`.
        """
        ...

    def forget(self) -> None:
        """Discard what was kept, because the pattern of the matrix has changed."""
        ...


class DirectSolver:
    """Complete factorization of every matrix."""

    find_order = staticmethod(minimum_degree_order)

    def solve(
        self, matrix: sp.csc_array, b: F64Array, guess: F64Array | None = None
    ) -> F64Array:
        """Solve a system."""
        return LinearSystem(matrix).solve(b)

    def forget(self) -> None:
        """Do nothing."""


class IterativeSolver:
    """GMRES method, preconditioned with an incomplete LU factorization.

    It needs little memory, but it can fail, and does not notice if the matrix is nearly
    singular. The factorization is reused for the next matrices, while they are similar
    enough for the method to converge fast.

    If the predictor goes too far, the matrix there can be strongly indefinite. The method
    would then need thousands of iterations, while a shorter step needs about as many as
    the last point of the curve. Therefore, the systems of the corrector are only allowed
    a few times this number, and the step size is reduced if they need more. The limit
    increases after each failure, so that it adapts to problems that always need many
    iterations.

    If this does not help, the factorization is not accurate enough for the problem. It is
    then replaced by a more accurate one, with smaller elements and twice the size. After
    a few such changes, the solve fails.

    Parameters
    ----------
    drop_tol : float, optional
        Elements of the incomplete factors that are smaller than this, relative to those
        of the matrix, are dropped. The default has enough fill-in for problems in three
        dimensions, where more would take too much time.
    fill_factor : float, optional
        Largest ratio between the numbers of nonzeros of the factors and of the matrix.
        Both this and `drop_tol` are the initial values.
    restart : int, optional
        Iterations of GMRES between restarts.
    """

    find_order = staticmethod(bandwidth_order)

    TANGENT_TOL = 1e-8
    # Since the corrector iterates, more accurate steps would not change its result
    STEP_TOL = 1e-6

    MIN_LIMIT = 100
    MAX_LIMIT = 1000

    MAX_CHANGES = 3
    """Times that the factorization can be made more accurate."""

    def __init__(
        self, *, drop_tol: float = 3e-2, fill_factor: float = 2.0, restart: int = 50
    ) -> None:
        self._drop_tol = float(drop_tol)
        if not 0 <= self._drop_tol <= 1:
            raise ValueError("The option `drop_tol` must be between 0 and 1.")
        self._fill_factor = float(fill_factor)
        if not 1 <= self._fill_factor < math.inf:
            raise ValueError("The option `fill_factor` must be finite and at least 1.")
        self._restart = operator.index(restart)
        if self._restart < 1:
            raise ValueError("The option `restart` must be positive.")

        self._ilu: Any = None
        # Iterations of the first corrector step with the present factorization
        self._reference: int | None = None
        self._last_step = 0
        self._limit = self.MIN_LIMIT
        self._changes = 0

    def forget(self) -> None:
        """Discard the factorization."""
        self._ilu = None

    def solve(
        self, matrix: sp.csc_array, b: F64Array, guess: F64Array | None = None
    ) -> F64Array:
        """Solve a system."""
        # `spilu` drops elements that are small, which must not depend on the units of the
        # equations and of the unknowns. The size of a column only has a meaning if the
        # equations have the same scale
        matrix, first_row_size = _scale_rows(matrix)
        size = np.maximum.reduceat(np.abs(matrix.data), matrix.indptr[:-1])
        if size.min() <= 0:
            raise SolveFailure(Status.RANK_LOSS)
        columns = np.repeat(size, np.diff(matrix.indptr))
        structure = (matrix.indices, matrix.indptr)
        matrix = sp.csc_array((matrix.data / columns, *structure), shape=matrix.shape)
        scaled, row_size = _scale_rows(matrix)
        rows = sp.csr_array(scaled)
        b = b / first_row_size / row_size
        if guess is not None:
            guess = guess * size
        is_step = guess is None
        limit = self._limit if is_step else self.MAX_LIMIT
        is_new = self._ilu is None
        if is_new:
            self._factorize(scaled)
        solution, iterations = self._iterate(rows, b, guess, limit)
        if solution is None and not is_new:
            self._factorize(scaled)
            solution, iterations = self._iterate(rows, b, guess, limit)
        if solution is None:
            avoidable = True
            if limit < self.MAX_LIMIT:
                self._limit = min(2 * limit, self.MAX_LIMIT)
            elif self._changes < self.MAX_CHANGES:
                self._changes += 1
                self._drop_tol /= 10
                self._fill_factor *= 2
                self._limit = self.MIN_LIMIT
                self.forget()
            else:
                avoidable = False
            raise SolveFailure(Status.LINEAR_FAILED, avoidable)

        if is_step:
            self._last_step = iterations
            if self._reference is None:
                self._reference = iterations
            elif iterations > 1.5 * self._reference + 10:
                self.forget()
        else:
            # A new point of the curve
            needed = max(iterations, self._last_step)
            self._limit = min(max(self.MIN_LIMIT, 5 * needed), self.MAX_LIMIT)
        return solution / size

    def _factorize(self, matrix: sp.csc_array) -> None:
        self._reference = None
        try:
            self._ilu = spilu(
                matrix,
                drop_tol=self._drop_tol,
                fill_factor=self._fill_factor,
                permc_spec="NATURAL",
                diag_pivot_thresh=0.0,
                options={"SymmetricMode": True},
            )
        except RuntimeError:
            raise SolveFailure(Status.LINEAR_FAILED) from None

    def _iterate(
        self, matrix: sp.csr_array, b: F64Array, guess: F64Array | None, limit: int
    ) -> tuple[F64Array | None, int]:
        """Return the solution, or None without convergence, and the iterations."""
        precondition = self._ilu.solve
        iterations = 0

        def count(_: object) -> None:
            nonlocal iterations
            iterations += 1

        with np.errstate(all="ignore"):
            tolerance = self.STEP_TOL if guess is None else self.TANGENT_TOL
            tolerance *= norm(b)
            start = np.zeros(b.size) if guess is None else guess
            residual = b - matrix @ start
            if norm(residual) <= tolerance:
                return start, 0
            # Preconditioned from the right, so that the residual is the true one
            operator = LinearOperator(
                matrix.shape, matvec=lambda v: matrix @ precondition(v), dtype=np.float64
            )
            restart = min(self._restart, b.size, limit)
            y, _ = gmres(
                operator,
                residual,
                rtol=0.0,
                atol=tolerance,
                restart=restart,
                maxiter=math.ceil(limit / restart),
                callback=count,
                callback_type="pr_norm",
            )
            solution = start + precondition(y)
            converged = norm(b - matrix @ solution) <= 10 * tolerance
        return (solution if converged else None), iterations


SOLVERS: tuple[LinearSolverName, ...] = ("direct", "iterative")

_ITERATIVE_OPTIONS = ("drop_tol", "fill_factor", "restart")


def create_linear_solver(
    name: LinearSolverName, options: Mapping[str, Any] | None
) -> LinearSolver:
    """Create a linear solver from the arguments of the user."""
    if name not in SOLVERS:
        names = ", ".join(map(repr, SOLVERS))
        raise ValueError(f"`linear_solver` must be one of: {names}.")
    if options is None:
        options = {}
    if not isinstance(options, Mapping):
        raise TypeError("`linear_solver_options` must be a dictionary or None.")
    if name == "direct":
        if options:
            raise ValueError("`linear_solver='direct'` has no options.")
        return DirectSolver()
    unknown = [key for key in options if key not in _ITERATIVE_OPTIONS]
    if unknown:
        raise ValueError(
            f"Unknown options in `linear_solver_options`: {unknown}. Those of "
            f"`linear_solver='iterative'` are: {', '.join(_ITERATIVE_OPTIONS)}."
        )
    return IterativeSolver(**options)


class SparseCorrector:
    """Newton corrector with a sparse Jacobian.

    Parameters
    ----------
    homotopy : Homotopy
        Homotopy map, whose Jacobian is sparse.
    solver : LinearSolver
        Method that solves the linear systems.
    """

    def __init__(self, homotopy: Homotopy, solver: LinearSolver) -> None:
        self._homotopy = homotopy
        self._solver = solver
        self._n = homotopy.n
        self._pattern: AugmentedPattern | None = None

    def tangent(self, y: F64Array, previous: F64Array) -> F64Array:
        """Compute the unit tangent at `y`, at an acute angle with `previous`."""
        linearization = self._homotopy.derivatives(y)
        try:
            yp = self._kernel(linearization, previous, guess=previous)
        except SolveFailure:
            # The kernel may be orthogonal to `previous`. Use a vector without any
            # structure, which it is not orthogonal to, unless the rank is really lost
            vector = 1 + np.sin(np.arange(1.0, self._n + 2))
            vector /= norm(vector)
            yp = self._kernel(linearization, vector, guess=np.zeros(self._n + 1))
        yp /= norm(yp)
        return yp if yp @ previous >= 0 else -yp

    def distance_to_curve(self) -> float:
        """Return zero: Newton steps are only short near the curve."""
        return 0.0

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

    def correct_at_end(self, z: F64Array) -> F64Array:
        """Compute the Newton step at `z` that keeps `lam`."""
        rho, linearization = self._homotopy.linearize(z)
        # The size of the derivatives with respect to `lam` must not matter
        linearization = linearization._replace(drho_dlam=np.zeros(self._n))
        fixed = np.zeros(self._n + 1)
        fixed[0] = 1.0
        pattern, matrix, _ = self._assemble(linearization, fixed)
        return self._solve(pattern, matrix, np.append(-rho[pattern.order], 0.0))

    def _kernel(
        self, linearization: Linearization, vector: F64Array, guess: F64Array
    ) -> F64Array:
        """Find the vector in the kernel whose scalar product with `vector` is one."""
        pattern, matrix, size = self._assemble(linearization, vector)
        rhs = np.zeros(self._n + 1)
        rhs[-1] = size
        ordered = np.append(guess[1:][pattern.order], guess[0])
        return self._solve(pattern, matrix, rhs, ordered)

    def _assemble(
        self, linearization: Linearization, last_row: F64Array
    ) -> tuple[AugmentedPattern, sp.csc_array, float]:
        jac: Any = linearization.jac
        if self._pattern is None or not self._pattern.matches(jac):
            self._pattern = AugmentedPattern(jac, self._solver.find_order)
            self._solver.forget()
        return self._pattern, *self._pattern.assemble(linearization, last_row)

    def _solve(
        self,
        pattern: AugmentedPattern,
        matrix: sp.csc_array,
        rhs: F64Array,
        guess: F64Array | None = None,
    ) -> F64Array:
        """Solve a system, and return the solution in the order `(lam, x)`."""
        solution = self._solver.solve(matrix, rhs, guess)
        z = np.empty(self._n + 1)
        z[0] = solution[-1]
        z[1:][pattern.order] = solution[:-1]
        return z
