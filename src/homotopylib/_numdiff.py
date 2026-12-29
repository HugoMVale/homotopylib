"""Approximation of Jacobians from the values of the function."""

from collections.abc import Callable
from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from homotopylib._numerics import EPS
from homotopylib._typing import DifferenceMethod, F64Array, SparseLike

METHODS: tuple[DifferenceMethod, ...] = ("2-point", "3-point", "cs")

_COMPLEX_STEP = 1e-20
"""Step of the complex method, which has no roundoff error, so it can be very small."""

_MAX_LAM_STEP = 0.25
"""Largest step of `lam`, so that one-sided differences stay between 0 and 1."""

type _Function = Callable[[NDArray[Any]], NDArray[Any]]


class Sparsity:
    """Sparsity pattern of a square Jacobian, with its columns sorted in groups.

    The columns of a group have no nonzeros in common rows, so that all their derivatives
    can be found from a single difference (Curtis, Powell and Reid, 1974).

    Parameters
    ----------
    pattern : array_like or sparse array
        Matrix whose nonzeros are the elements of the Jacobian that can be different from
        zero. If it is sparse, these are all the elements that it stores.
    n : int
        Required order of the matrix.

    Attributes
    ----------
    indptr : ndarray
        Position in `indices` of the first element of each column.
    indices : ndarray
        Row of each element.
    columns : ndarray
        Column of each element.
    group : ndarray
        Group of each column.
    members : list of ndarray
        Positions of the elements of each group.
    """

    def __init__(self, pattern: SparseLike, n: int) -> None:
        stored: Any = pattern
        if not sp.issparse(pattern):
            stored = np.atleast_2d(np.asarray(pattern)) != 0
        elif stored.format == "dia":
            # The conversion of SciPy would drop the zeros
            stored = _pattern_of_diagonals(stored)
        matrix = sp.csc_array(stored, copy=True)
        if matrix.shape != (n, n):
            raise ValueError(
                f"`jac_sparsity` must have shape {(n, n)}, but got {matrix.shape}."
            )
        matrix.sum_duplicates()
        self.shape = (n, n)
        self.indptr = matrix.indptr
        self.indices = matrix.indices
        self.columns = np.repeat(np.arange(n), np.diff(self.indptr))
        self.group = _group_columns(self.indptr, self.indices)
        order = np.argsort(self.group[self.columns], kind="stable")
        sizes = np.bincount(self.group[self.columns], minlength=self.group.max() + 1)
        self.members = np.split(order, np.cumsum(sizes)[:-1])


def _pattern_of_diagonals(matrix: Any) -> sp.coo_array:
    """Return the elements that a matrix in DIA format stores, as ones."""
    rows, columns = matrix.shape
    width = min(matrix.data.shape[1], columns)
    column = np.tile(np.arange(width), matrix.offsets.size)
    row = column - np.repeat(matrix.offsets, width)
    inside = (row >= 0) & (row < rows)
    row, column = row[inside], column[inside]
    return sp.coo_array((np.ones(row.size), (row, column)), shape=(rows, columns))


def _group_columns(indptr: NDArray[Any], indices: NDArray[Any]) -> NDArray[np.intp]:
    """Assign each column, in order, to the first group where it fits."""
    starts, rows = indptr.tolist(), indices.tolist()
    # Groups that have an element in each row, as the bits of an integer
    used = [0] * (len(starts) - 1)
    groups = []
    for start, stop in zip(starts[:-1], starts[1:], strict=True):
        taken = 0
        for row in rows[start:stop]:
            taken |= used[row]
        # Lowest bit that is not set
        bit = ~taken & (taken + 1)
        for row in rows[start:stop]:
            used[row] |= bit
        groups.append(bit.bit_length() - 1)
    return np.array(groups)


class _Differences:
    """Differences of a function around a point.

    `h` are the steps of the variables. The difference for a set of variables, divided by
    the step of one of them, is its derivative, if no other affects the same element.
    """

    def __init__(
        self,
        fun: _Function,
        x: F64Array,
        f0: F64Array,
        method: DifferenceMethod,
        fun_eps: float,
        unit_interval: bool,
    ) -> None:
        self._fun = fun
        self._x = x
        self._f0 = f0
        self._method = method
        self._one_sided = False
        if method == "cs":
            self.h = np.full(x.size, _COMPLEX_STEP)
            return

        # Balances the error of `fun`, divided by the step, with that of the formula
        size = fun_eps ** (1 / 2 if method == "2-point" else 1 / 3)
        h = size * np.maximum(np.abs(x), 1.0)
        if unit_interval:
            h[0] = min(h[0], _MAX_LAM_STEP)
        # Make `x + h` exact
        self.h = (x + h) - x
        if unit_interval:
            lam, step = float(x[0]), float(self.h[0])
            if lam + step > 1:
                step = (lam - float(h[0])) - lam
            if method == "3-point" and (step < 0 or lam < step):
                self._one_sided = True
                step = ((lam + 2 * step) - lam) / 2
            self.h[0] = step

    def __call__(self, variables: Any) -> F64Array:
        """Compute the difference for the variables with the given indices."""
        fun, x, f0 = self._fun, self._x, self._f0
        step = np.zeros(x.size)
        step[variables] = self.h[variables]
        if self._method == "cs":
            return fun(x + 1j * step).imag
        # The warnings of the user's function must not be silenced
        forward = fun(x + step)
        if self._method == "2-point":
            with np.errstate(all="ignore"):
                return forward - f0
        if self._one_sided and step[0] != 0:
            # Formula of the same order
            second = fun(x + 2 * step)
            with np.errstate(all="ignore"):
                return 2 * forward - 1.5 * f0 - 0.5 * second
        backward = fun(x - step)
        with np.errstate(all="ignore"):
            return (forward - backward) / 2


def approximate_jacobian(
    fun: _Function,
    x: F64Array,
    f0: F64Array,
    method: DifferenceMethod,
    *,
    fun_eps: float = EPS,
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
    fun_eps : float
        Relative precision of the values of `fun`, which determines the steps. It has no
        effect on the complex step.
    unit_interval : bool
        Whether the first element of `x` is a homotopy parameter, so that the function may
        not be defined if it leaves the interval from 0 to 1. One-sided differences are
        used where necessary to avoid it.

    Returns
    -------
    F64Array
        Jacobian, of shape `(f0.size, x.size)`, stored by columns.
    """
    differences = _Differences(fun, x, f0, method, fun_eps, unit_interval)
    jac = np.empty((f0.size, x.size), order="F")
    for k in range(x.size):
        difference = differences(k)
        with np.errstate(all="ignore"):
            jac[:, k] = difference / differences.h[k]
    return jac


def approximate_sparse_jacobian(
    fun: _Function,
    x: F64Array,
    f0: F64Array,
    method: DifferenceMethod,
    sparsity: Sparsity,
    *,
    fun_eps: float = EPS,
    unit_interval: bool = False,
) -> tuple[F64Array | None, sp.csc_array]:
    """Approximate a sparse Jacobian, one group of columns at a time.

    Parameters
    ----------
    fun : Callable
        See `approximate_jacobian`.
    x : F64Array
        See `approximate_jacobian`.
    f0 : F64Array
        See `approximate_jacobian`.
    method : DifferenceMethod
        See `approximate_jacobian`.
    sparsity : Sparsity
        Sparsity pattern, without the column of the homotopy parameter.
    fun_eps : float
        See `approximate_jacobian`.
    unit_interval : bool
        Whether `x` has a homotopy parameter as an additional first element; see
        `approximate_jacobian`.

    Returns
    -------
    column : F64Array or None
        Derivative with respect to the homotopy parameter, if there is one.
    jac : csc_array
        Derivatives with respect to the other variables.
    """
    differences = _Differences(fun, x, f0, method, fun_eps, unit_interval)
    first = int(unit_interval)
    column = None
    if unit_interval:
        difference = differences(0)
        with np.errstate(all="ignore"):
            column = difference / differences.h[0]

    h = differences.h[first:]
    data = np.empty(sparsity.indices.size)
    for group, members in enumerate(sparsity.members):
        difference = differences(first + np.flatnonzero(sparsity.group == group))
        with np.errstate(all="ignore"):
            data[members] = (
                difference[sparsity.indices[members]] / h[sparsity.columns[members]]
            )
    jac = sp.csc_array((data, sparsity.indices, sparsity.indptr), shape=sparsity.shape)
    return column, jac
