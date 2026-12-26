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

_MAX_DISTANCE = 10.0
"""Largest distance to the curve of an accepted point, relative to the tolerance."""

_MAX_FINAL_CORRECTIONS = 50
"""Newton steps at `lam = 1`. One or two are enough, unless the Jacobian is singular."""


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

    def distance_to_curve(self) -> float:
        """Estimate how far from the curve is the point where `tangent` was computed."""
        ...

    def begin_final_search(self, y: F64Array, yp: F64Array) -> None:
        """Prepare `correct` for the search of the point at `lam = 1`, from `y`."""
        ...

    def correct(self, z: F64Array, yp: F64Array) -> F64Array:
        """Compute the step that brings `z` closer to the curve."""
        ...

    def correct_at_end(self, z: F64Array) -> F64Array:
        """Compute the Newton step at `z` that keeps `lam`, with a new Jacobian."""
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
    max_relative_step: float
    """Longest step relative to the norm of the current point, if above `max_step`."""
    usual_max_step: float
    """Longest step along a curve with unknowns of the order of one."""
    min_factor: float
    max_factor: float
    any_solution: bool
    """Whether any solution at `lam = 1` will do, even if it is not on the curve."""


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
        Current point of the curve, or the solution at the end.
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
        # Solution, once the curve has reached `lam = 1`
        self._end: F64Array | None = None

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
                if self._end is not None:
                    self.arc_length += norm(self._end - self._y_old) - self._h_old
                    self.y = self._end
                    return Status.SUCCESS
        except SolveFailure as failure:
            return failure.status
        return Status.STEP_LIMIT

    @property
    def _min_h(self) -> float:
        """Smallest meaningful step at the current point."""
        return 4 * EPS * (1 + self.arc_length + norm(self.y))

    @property
    def _max_h(self) -> float:
        """Longest step allowed at the current point."""
        settings = self._settings
        relative = settings.max_relative_step * norm(self.y)
        # A long step must not be spent on `lam`, whose range does not depend on `x`
        slope = abs(float(self._yp[0]))
        if relative * slope > settings.max_step:
            relative = settings.max_step / slope
        return max(settings.max_step, relative)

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
            self._h = min(max(self._h, settings.min_step), self._max_h)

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

        self.y, self._yp, cos_turn, self._end = accepted
        self._y_old, self._yp_old = y, yp
        self._h_old = length = norm(self.y - y)
        self.arc_length += length
        self.nit += 1

        # Size of the next step, from the ideal error of the predictor and an estimate of
        # the curvature. Both depend on the scale of the curve, judged by the longest step
        scale = max(1.0, self._max_h / settings.usual_max_step)
        tolerance = self._track_atol + self._track_rtol * norm(self.y)
        error = min(length / 2, scale * (tolerance / scale) ** 0.25)
        curvature_old = self._curvature
        turn = math.acos(min(cos_turn, 1))
        self._curvature = curvature = 2 * math.sin(turn / 2) / length
        if not first:
            curvature += length / (length + h_old) * (curvature - curvature_old)
        h = math.sqrt(2 * error / max(curvature, _MIN_CURVATURE / scale))
        h = max(h, settings.min_factor * length, settings.min_step)
        self._h = min(h, settings.max_factor * length, self._max_h, h_failed)

    def _try_step(
        self, z: F64Array, rebuild: bool
    ) -> tuple[F64Array, F64Array, float, F64Array | None] | None:
        """Correct a predicted point, and find the solution if it passes `lam = 1`.

        Returns
        -------
        tuple or None
            New point, its tangent, the cosine of the angle with the previous tangent, and
            the solution, or None if `lam = 1` has not been reached. None instead of the
            tuple if a smaller step should be tried.
        """
        status = Status.CORRECTOR_FAILED
        rtol, atol = self._track_rtol, self._track_atol
        try:
            corrected = self._corrector.correct_prediction(
                self.y, self._yp, z, rtol, atol, rebuild
            )
            if corrected is not None and self._is_ahead(corrected):
                yp = self._corrector.tangent(corrected, self._yp)
                cos_turn = float(yp @ self._yp)
                max_distance = _MAX_DISTANCE * (rtol * norm(corrected) + atol)
                # The curve can only cross `lam = 0` if `lam` was decreasing. Otherwise,
                # the step was too long, and a shorter one will not cross it
                is_possible = corrected[0] >= 0 or (self._yp[0] < 0 and yp[0] < 0)
                if (
                    is_possible
                    and cos_turn >= _MIN_COS_TURN
                    and self._corrector.distance_to_curve() <= max_distance
                ):
                    end = None
                    if corrected[0] >= 1:
                        end = self._find_end_point(corrected, yp)
                    return corrected, yp, cos_turn, end
        except SolveFailure as failure:
            if not failure.avoidable:
                raise
            status = failure.status
        if self._h <= self._min_h:
            raise SolveFailure(status)
        return None

    def _is_ahead(self, new: F64Array) -> bool:
        """Tell if a new point can be reached without turning more than what is allowed.

        If the tangent never deviates from the current one by more than an angle, neither
        does the line between the two points.
        """
        chord = new - self.y
        return float(chord @ self._yp) >= _MIN_COS_TURN * norm(chord)

    def _find_end_point(self, new: F64Array, yp: F64Array) -> F64Array:
        """Find the solution at `lam = 1`, between the current point and a new one.

        `yp` is the tangent at `new`. A failure is always avoidable, because the solution
        may be found after a smaller step.
        """
        # A smaller tolerance has no meaning
        self.rtol = max(self.rtol, EPS)
        try:
            point = self._search_end_point(new, yp)
            return self._verify_end_point(point, norm(new - self.y))
        except SolveFailure as failure:
            if failure.status is Status.LINEAR_FAILED:
                raise
            raise SolveFailure(failure.status, avoidable=True) from None

    def _search_end_point(self, y: F64Array, yp: F64Array) -> F64Array:
        """Find a point of the curve close to `lam = 1`.

        Secant estimates of the point alternate with corrector steps.
        """
        rtol, atol = self.rtol, self.atol
        y_old, yp_old = self.y, self._yp
        length = norm(y - y_old)

        s = _interpolate_end(y_old, yp_old, y, yp, length, rtol, atol)
        w = hermite(y_old, yp_old, y, yp, length, s)
        self._corrector.begin_final_search(y, yp)

        # Last point on the other side of `lam = 1` from `y`
        opposite = y_old
        for _ in range(iteration_limit(rtol, atol)):
            dw = self._corrector.correct(w, yp)
            w = w + dw
            if abs(w[0] - 1) <= rtol + atol:
                if norm(dw) <= rtol * norm(w[1:]) + atol:
                    return w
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
        raise SolveFailure(Status.CORRECTOR_FAILED)

    def _verify_end_point(self, point: F64Array, length: float) -> F64Array:
        """Correct a point at exactly `lam = 1` with Newton steps, until they converge.

        A point that is close to the curve and to `lam = 1` can still be far from the
        solution, if the curve is steep there. This also detects points that are not on
        the curve. The solution must not be farther from `point` than `length`, the length
        of the last step, unless any solution will do.

        If the steps stop decreasing, roundoff or noise limits the accuracy. The solution
        is accepted if it is at least as accurate as the points of the curve, and the
        tolerances are increased accordingly.
        """
        max_distance = math.inf if self._settings.any_solution else length
        z = point.copy()
        z[0] = 1.0
        best, best_size = z, math.inf
        # Longest step since the best point. The shortest one can be short by chance
        error = math.inf
        increases = 0
        for _ in range(_MAX_FINAL_CORRECTIONS):
            step = self._corrector.correct_at_end(z)
            z = z + step
            z[0] = 1.0
            if norm(z - point) > max_distance:
                break
            size = norm(step[1:])
            if size <= self.rtol * norm(z[1:]) + self.atol:
                return z
            if size < best_size:
                best, best_size, error = z, size, size
            else:
                error = max(error, size)
                increases += 1
                if increases == 2:
                    break

        x_size = norm(best[1:])
        if error > self._track_rtol * x_size + self._track_atol:
            raise SolveFailure(Status.CORRECTOR_FAILED)
        increase = error / (self.rtol * x_size + self.atol)
        self.rtol *= increase
        self.atol *= increase
        return best


def _interpolate_end(
    y_old: F64Array,
    yp_old: F64Array,
    y: F64Array,
    yp: F64Array,
    length: float,
    rtol: float,
    atol: float,
) -> float:
    """Find where the interpolant of a step crosses `lam = 1`."""
    ends = [float(v[0]) for v in (y_old, yp_old, y, yp)]

    def excess(s: float) -> float:
        return hermite(ends[0], ends[1], ends[2], ends[3], length, s) - 1

    # Not bracketed, by roundoff, if the last point is at `lam = 1`
    if excess(length) <= 0:
        return length
    xtol, rtol = 2 * atol + EPS, 2 * rtol + 4 * EPS
    return float(brentq(excess, 0.0, length, xtol=xtol, rtol=rtol))
