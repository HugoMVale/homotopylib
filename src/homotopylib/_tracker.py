"""Predictor-corrector algorithm that follows the zero curve of a homotopy map.

It does not depend on how the Jacobian is stored, nor on how the corrector works: see
`Corrector`. Points of the curve are vectors `y = (lam, x)`.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.optimize import brentq

from homotopylib._numerics import EPS, hermite, iteration_limit, norm
from homotopylib._result import SolveFailure, Status
from homotopylib._typing import F64Array

_FIRST_STEP = 0.1
_MIN_CURVATURE = 0.01
_MIN_COS_TURN = 0.5


class Corrector(Protocol):
    """What the tracker needs from a method. Failures are raised as `SolveFailure`."""

    def tangent(self, y: F64Array, previous: F64Array) -> F64Array:
        """Compute the unit tangent at `y`, at an acute angle with `previous`."""
        ...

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

        `y` is the current point and `yp` its tangent. `rebuild` tells that a previous
        attempt of the same step failed, so nothing kept from `y` should be relied on.
        """
        ...

    def begin_final_search(self, y: F64Array, yp: F64Array) -> None:
        """Prepare `correct` for the search of the point at `lam = 1`, from `y`."""
        ...

    def correct(self, z: F64Array, yp: F64Array) -> F64Array:
        """Compute the step that brings `z` closer to the curve."""
        ...


@dataclass(frozen=True)
class Settings:
    """Settings of the tracker, with the defaults already substituted."""

    rtol: float
    atol: float
    track_rtol: float
    track_atol: float
    maxiter: int
    min_step: float
    max_step: float
    min_factor: float
    max_factor: float


class Tracker:
    """Follows a zero curve from `lam = 0` to `lam = 1`.

    Parameters
    ----------
    corrector : Corrector
        Method that returns points to the curve.
    x0 : F64Array
        Point of the curve at `lam = 0`.
    settings : Settings
        Settings.
    report : Callable[[Tracker], bool] or None
        Called after every step. The solve stops if it returns True.

    Attributes
    ----------
    y : F64Array
        Current point of the curve.
    arc_length : float
        Length of the curve up to `y`.
    nit : int
        Number of steps taken.
    rtol : float
        Relative tolerance of the solution, after any increase.
    atol : float
        Absolute tolerance of the solution, after any increase.
    """

    def __init__(
        self,
        corrector: Corrector,
        x0: F64Array,
        settings: Settings,
        report: Callable[["Tracker"], bool] | None = None,
    ) -> None:
        self._corrector = corrector
        self._settings = settings
        self._report = report

        self.y = np.concatenate(([0.0], x0))
        self.arc_length = 0.0
        self.nit = 0
        self.rtol = settings.rtol
        self.atol = settings.atol

        # Direction of increasing `lam`, which orients the first tangent
        self._yp = np.zeros_like(self.y)
        self._yp[0] = 1.0
        self._y_old = self.y
        self._yp_old = self._yp
        self._h = _FIRST_STEP
        self._h_old = 1.0
        self._curvature = 0.0
        self._track_rtol = settings.track_rtol
        self._track_atol = settings.track_atol

    def run(self) -> Status:
        """Follow the curve, and return the outcome."""
        try:
            for _ in range(self._settings.maxiter):
                if self.y[0] < 0:
                    return Status.LOST_CURVE
                self._ensure_possible_step()
                self._take_step()
                if self._report is not None and self._report(self):
                    return Status.STOPPED
                if self.y[0] >= 1:
                    self._find_end_point()
                    return Status.SUCCESS
        except SolveFailure as failure:
            return failure.status
        return Status.STEP_LIMIT

    @property
    def _min_h(self) -> float:
        """Smallest meaningful step at the current arc length."""
        return 4 * EPS * (1 + self.arc_length)

    def _ensure_possible_step(self) -> None:
        """Increase the step size and the tolerances that roundoff makes meaningless."""
        self._h = max(self._h, self._min_h)
        size = norm(self.y) + 1
        if self._track_rtol * size + self._track_atol < 4 * EPS * size:
            self._track_rtol = 4 * EPS * (1 + 4 * EPS)
            # What cannot be achieved along the curve cannot be achieved at its end
            self.rtol = max(self.rtol, self._track_rtol)
            self.atol = max(self.atol, self._track_atol)

    def _take_step(self) -> None:
        """Take one step along the curve, and choose the size of the next one."""
        settings = self._settings
        first = self.nit == 0
        if first:
            self._yp = self._corrector.tangent(self.y, self._yp)
            self._h = min(max(self._h, settings.min_step), settings.max_step)

        y, yp, h_old = self.y, self._yp, self._h_old
        h_failed = math.inf
        while True:
            h = self._h
            if first:
                z = y + h * yp
            else:
                z = hermite(self._y_old, self._yp_old, y, yp, h_old, h_old + h)
            accepted = self._try_step(z, rebuild=h_failed < math.inf)
            if accepted is not None:
                break
            h_failed = h
            self._h = h / 2

        self.y, self._yp, cos_turn = accepted
        self._y_old, self._yp_old = y, yp
        self._h_old = length = norm(self.y - y)
        self.arc_length += length
        self.nit += 1

        # Size of the next step, from the ideal error of the predictor and an estimate of
        # the curvature
        tolerance = self._track_atol + self._track_rtol * norm(self.y)
        error = min(length / 2, tolerance**0.25)
        curvature_old = self._curvature
        turn = math.acos(min(cos_turn, 1))
        self._curvature = curvature = 2 * math.sin(turn / 2) / length
        if not first:
            curvature += length / (length + h_old) * (curvature - curvature_old)
        h = math.sqrt(2 * error / max(curvature, _MIN_CURVATURE))
        h = max(h, settings.min_factor * length, settings.min_step)
        self._h = min(h, settings.max_factor * length, settings.max_step, h_failed)

    def _try_step(
        self, z: F64Array, rebuild: bool
    ) -> tuple[F64Array, F64Array, float] | None:
        """Correct a predicted point.

        Returns
        -------
        tuple or None
            New point, its tangent, and the cosine of the angle with the previous tangent.
            None if a smaller step should be tried.
        """
        status = Status.CORRECTOR_FAILED
        try:
            corrected = self._corrector.correct_prediction(
                self.y, self._yp, z, self._track_rtol, self._track_atol, rebuild
            )
            if corrected is not None:
                yp = self._corrector.tangent(corrected, self._yp)
                cos_turn = float(yp @ self._yp)
                if cos_turn >= _MIN_COS_TURN:
                    return corrected, yp, cos_turn
        except SolveFailure as failure:
            if failure.status is not Status.NONFINITE:
                raise
            status = failure.status
        if self._h <= self._min_h:
            raise SolveFailure(status)
        return None

    def _find_end_point(self) -> None:
        """Find the point at `lam = 1`, which is between the last two points.

        Secant estimates of the point alternate with corrector steps.
        """
        rtol, atol = max(self.rtol, EPS), self.atol
        y_old, y, yp = self._y_old, self.y, self._yp
        start = y_old
        length = norm(y - y_old)

        s = self._interpolate_end(length, rtol, atol)
        w = hermite(y_old, self._yp_old, y, yp, length, s)
        self._corrector.begin_final_search(y, yp)

        # Last point on the other side of `lam = 1` from `y`
        opposite = y_old
        try:
            for _ in range(iteration_limit(rtol, atol)):
                dw = self._corrector.correct(w, yp)
                w = w + dw
                if abs(w[0] - 1) <= rtol + atol:
                    if norm(dw) <= rtol * norm(w[1:]) + atol:
                        y = w
                        return
                    # Correct it again, without a new estimate
                    continue

                y_old, y = y, w
                bracketed = (y[0] - 1) * (y_old[0] - 1) <= 0
                if bracketed:
                    opposite = y_old
                # The estimate must not be farther from `y` than the opposite point
                dw = None
                if y_old[0] != y[0]:
                    dw = (1 - y[0]) / (y_old[0] - y[0]) * (y_old - y)
                if dw is None or not (bracketed or norm(dw) <= norm(y - opposite)):
                    dw = (1 - y[0]) / (opposite[0] - y[0]) * (opposite - y)
                w = w + dw
        finally:
            self.y = y
            self.arc_length += norm(y - start) - length
        raise SolveFailure(Status.CORRECTOR_FAILED)

    def _interpolate_end(self, length: float, rtol: float, atol: float) -> float:
        """Find where the interpolant of the last step crosses `lam = 1`."""
        ends = [float(v[0]) for v in (self._y_old, self._yp_old, self.y, self._yp)]

        def excess(s: float) -> float:
            return hermite(ends[0], ends[1], ends[2], ends[3], length, s) - 1

        # Not bracketed, by roundoff, if the last point is at `lam = 1`
        if excess(length) <= 0:
            return length
        xtol, rtol = 2 * atol + EPS, 2 * rtol + 4 * EPS
        return float(brentq(excess, 0.0, length, xtol=xtol, rtol=rtol))
