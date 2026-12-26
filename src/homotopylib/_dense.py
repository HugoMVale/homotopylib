"""Dense linear algebra and quasi-Newton corrector (the `qf` solver of hompack)."""

import numpy as np
from scipy.linalg import qr, qr_update
from scipy.linalg.lapack import dtrtrs

from homotopylib._homotopy import Homotopy
from homotopylib._numerics import EPS, is_finite, iteration_limit, norm
from homotopylib._result import SolveFailure, Status
from homotopylib._typing import F64Array

_NOISE = 100 * EPS
"""Relative size below which a Broyden correction is considered to be roundoff."""


class DenseCorrector:
    """Quasi-Newton corrector with a QR factorization.

    The factorized matrix is the Jacobian of the homotopy map with one more row, a tangent
    vector `yp`. The row stands for the equation `yp @ dy = 0`, which keeps the iterates
    in a hyperplane. The other rows are divided by their largest element, so that neither
    the accuracy nor the detection of rank loss depend on the units of the equations.

    Parameters
    ----------
    homotopy : Homotopy
        Homotopy map.
    """

    def __init__(self, homotopy: Homotopy) -> None:
        n = homotopy.n
        self._homotopy = homotopy
        self._n = n
        self._q = np.empty((n + 1, n + 1))
        self._r = np.empty((n + 1, n + 1))
        self._row_size = np.ones(n)
        # Scaled map where the Jacobian was last evaluated
        self._rho = np.empty(n)
        # Last point of the quasi-Newton iteration, and the augmented map there
        self._z = np.empty(n + 1)
        self._f = np.empty(n + 1)
        self._last = np.zeros(n + 1)
        self._last[n] = 1.0

    def tangent(self, y: F64Array, previous: F64Array) -> F64Array:
        """Compute the unit tangent at `y`, at an acute angle with `previous`."""
        self._factorize(y, previous)
        # The solution is in the kernel of the Jacobian
        yp = self._solve(self._last)
        yp /= norm(yp)
        # Replace the last row, `previous`, by `yp`
        self._update(self._last.copy(), yp - previous)
        return yp

    def distance_to_curve(self) -> float:
        """Estimate how far from the curve is the point where `tangent` was computed.

        The corrector stops when its steps are short. Since they are found with an
        approximate Jacobian, this can happen far from the curve. The Jacobian used by
        `tangent` is new, so the length of the step that it gives is reliable.
        """
        return norm(self._solve(np.append(-self._rho, 0.0)))

    def correct_prediction(
        self,
        y: F64Array,
        yp: F64Array,
        z: F64Array,
        rtol: float,
        atol: float,
        rebuild: bool,
    ) -> F64Array | None:
        """Return the predicted point `z` to the curve, or None if it does not converge.

        `y` is the current point, where the last Jacobian was evaluated and `yp` is the
        tangent. If `rebuild`, a new Jacobian at `z` is used instead of that one.
        """
        if rebuild:
            try:
                self._factorize(z, yp)
            except SolveFailure as failure:
                # The matrix is also singular if the curve has turned by 90 degrees
                raise SolveFailure(failure.status, avoidable=True) from None
            self._restart_at(z, yp)
        else:
            self._restart_at(y, yp)
        try:
            if rebuild:
                z = z + self._step()
            for _ in range(iteration_limit(rtol, atol)):
                dz = self.correct(z, yp)
                z = z + dz
                if norm(dz) <= rtol * norm(z) + atol:
                    return z
        except SolveFailure as failure:
            # An approximate Jacobian that became singular is not a loss of rank
            if failure.status is not Status.RANK_LOSS:
                raise
        return None

    def begin_final_search(self, y: F64Array, yp: F64Array) -> None:
        """Prepare `correct` for the search of the point at `lam = 1`, from `y`."""
        self._restart_at(y, yp)

    def correct(self, z: F64Array, yp: F64Array) -> F64Array:
        """Update the Jacobian with the map at `z`, and compute the step from there."""
        with np.errstate(all="ignore"):
            rho = self._homotopy.value(z) / self._row_size
        f = self._augmented(rho, z, yp)
        step = z - self._z
        length = norm(step)
        if length > 0:
            with np.errstate(all="ignore"):
                w = f - self._f - self._q @ (self._r @ step)
                w[np.abs(w) <= _NOISE * (np.abs(f) + np.abs(self._f))] = 0.0
                if w.any():
                    # Dividing both factors avoids the underflow of `length**2`
                    self._update(w / length, step / length)
        self._z = z
        self._f = f
        return self._step()

    def correct_at_end(self, z: F64Array) -> F64Array:
        """Compute the Newton step at `z` that keeps `lam`, with a new Jacobian."""
        fixed = np.zeros(self._n + 1)
        fixed[0] = 1.0
        self._factorize(z, fixed, fixed_lam=True)
        return self._solve(np.append(-self._rho, 0.0))

    def _augmented(self, rho: F64Array, z: F64Array, yp: F64Array) -> F64Array:
        f = np.empty(self._n + 1)
        f[:-1] = rho
        f[-1] = yp @ z
        return f

    def _restart_at(self, z: F64Array, yp: F64Array) -> None:
        """Start the iteration at `z`, where the Jacobian was last evaluated."""
        self._z = z
        self._f = self._augmented(self._rho, z, yp)

    def _factorize(
        self, z: F64Array, last_row: F64Array, fixed_lam: bool = False
    ) -> None:
        """Evaluate and factorize the augmented Jacobian at `z`.

        If `fixed_lam`, the derivatives with respect to `lam` are taken as zero, so that
        their size does not matter.
        """
        n = self._n
        rho, (drho_dlam, jac, scale, shift) = self._homotopy.linearize(z)
        matrix = np.empty((n + 1, n + 1), order="F")
        matrix[:n, 0] = 0.0 if fixed_lam else drho_dlam
        np.multiply(jac, scale, out=matrix[:n, 1:])
        # Elements (i, i + 1)
        matrix.ravel(order="F")[n + 1 :: n + 2] += shift
        self._row_size = np.maximum(matrix[:n].max(axis=1), -matrix[:n].min(axis=1))
        if self._row_size.min() == 0:
            raise SolveFailure(Status.RANK_LOSS)
        matrix[:n] /= self._row_size[:, None]
        matrix[n] = last_row
        self._rho = rho / self._row_size
        # Each column is compared with its own size, which depends on the unit of `x`
        column_size = np.sqrt(np.einsum("ij,ij->j", matrix, matrix))
        self._q, self._r = qr(matrix, overwrite_a=True, check_finite=False)
        if np.any(np.abs(self._r.diagonal()) <= EPS * column_size):
            raise SolveFailure(Status.RANK_LOSS)

    def _update(self, u: F64Array, v: F64Array) -> None:
        """Add the matrix `outer(u, v)`. The arguments are overwritten."""
        self._q, self._r = qr_update(
            self._q, self._r, u, v, overwrite_qruv=True, check_finite=False
        )

    def _step(self) -> F64Array:
        """Compute the step that cancels the map, in the hyperplane."""
        rhs = -self._f
        rhs[-1] = 0.0
        return self._solve(rhs)

    def _solve(self, b: F64Array) -> F64Array:
        x, info = dtrtrs(self._r, b @ self._q)
        if info != 0 or not is_finite(x):
            raise SolveFailure(Status.RANK_LOSS)
        return x
