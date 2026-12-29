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

from homotopylib._numerics import EPS, hermite, norm
from homotopylib._result import SolveFailure, Status
from homotopylib._typing import F64Array

_FIRST_STEP = 0.1
_MIN_CURVATURE = 0.01
_MIN_COS_TURN = 0.5

_MAX_DISTANCE = 10.0
"""Largest distance to the curve of an accepted point, relative to the tolerance."""

_MAX_FINAL_CORRECTIONS = 50
"""Newton steps at `lam = 1`. One or two are enough, unless the Jacobian is singular."""

_MAX_FINAL_RATE = 0.95
"""Ratio of Newton steps at `lam = 1` above which an acceptable solution is final."""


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
                if self.y[0] == 1:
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

    @property
    def _spread(self) -> float:
        """How much longer the curve is because many unknowns change together.

        If `m` elements of the unit tangent are equal, they are `1/sqrt(m)`. Thus, this is
        `0.1*sqrt(m)`, like the usual maximum step, but without the unknowns that do not
        change. They do not make the curve longer.
        """
        return max(1.0, 0.1 / float(np.abs(self._yp).max()))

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
            accepted = self._try_step(rebuild=h_failed < math.inf)
            if accepted is not None:
                break
            h_failed = self._h
            self._h /= 2

        self.y, self._yp, cos_turn = accepted
        self._y_old, self._yp_old = y, yp
        self._h_old = length = norm(self.y - y)
        self.arc_length += length
        self.nit += 1

        # Size of the next step, from the ideal error of the predictor and an estimate of
        # the curvature. Both depend on the scale of the curve, which grows with the size
        # of `x`, judged by the longest step, and with the number of unknowns that change
        relative = self._max_h / settings.usual_max_step
        scale = max(1.0, relative * self._spread)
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

    def _predict(self, s: float, part: slice = slice(None)) -> F64Array:
        """Extrapolate the curve, or part of its variables, to a distance `s`."""
        y, yp = self.y[part], self._yp[part]
        if self.nit == 0:
            return y + s * yp
        h = self._h_old
        return hermite(self._y_old[part], self._yp_old[part], y, yp, h, h + s)

    def _try_step(self, rebuild: bool) -> tuple[F64Array, F64Array, float] | None:
        """Try a step of the current size, or shorter if it would cross `lam = 1`.

        Returns
        -------
        tuple or None
            New point, its tangent, and the cosine of the angle with the previous tangent.
            None if a smaller step should be tried.
        """
        status = Status.CORRECTOR_FAILED
        try:
            z = self._predict(self._h)
            if z[0] < 1:
                new = self._corrector.correct_prediction(
                    self.y, self._yp, z, self._track_rtol, self._track_atol, rebuild
                )
            else:
                new = self._predict(self._distance_to_end())
                new[0] = 1.0
            if new is not None:
                accepted = self._accept(new) if new[0] < 1 else self._accept_end(new)
                if accepted is not None:
                    return accepted
        except SolveFailure as failure:
            if not failure.avoidable:
                raise
            status = failure.status
        if self._h <= self._min_h:
            raise SolveFailure(status)
        return None

    def _distance_to_end(self) -> float:
        """Find the step whose prediction has `lam = 1`. The current one goes beyond."""
        lam = slice(1)
        return float(brentq(lambda s: self._predict(s, lam)[0] - 1, 0.0, self._h))

    def _accept(self, new: F64Array) -> tuple[F64Array, F64Array, float] | None:
        """Complete a step to a new point, or return None if it is not on the curve."""
        if not self._is_ahead(new):
            return None
        yp = self._corrector.tangent(new, self._yp)
        cos_turn = float(yp @ self._yp)
        max_distance = _MAX_DISTANCE * (self._track_rtol * norm(new) + self._track_atol)
        # The curve can only cross `lam = 0` if `lam` was decreasing. Otherwise, the step
        # was too long, and a shorter one will not cross it
        is_possible = new[0] >= 0 or (self._yp[0] < 0 and yp[0] < 0)
        if (
            is_possible
            and cos_turn >= _MIN_COS_TURN
            and self._corrector.distance_to_curve() <= max_distance
        ):
            return new, yp, cos_turn
        return None

    def _accept_end(self, point: F64Array) -> tuple[F64Array, F64Array, float] | None:
        """Complete the last step, from an estimate of the solution.

        A failure is always avoidable, because the solution may be found after a smaller
        step.
        """
        # A smaller tolerance has no meaning
        self.rtol = max(self.rtol, EPS)
        try:
            new = self._solve_at_end(point, norm(point - self.y))
            if self._settings.any_solution:
                return new, self._yp, 1.0
            if not self._is_ahead(new):
                return None
            yp = self._corrector.tangent(new, self._yp)
        except SolveFailure as failure:
            if failure.status is Status.LINEAR_FAILED:
                raise
            raise SolveFailure(failure.status, avoidable=True) from None
        cos_turn = float(yp @ self._yp)
        # The curve reaches `lam = 1` from below. Otherwise, the step was too long
        if cos_turn < _MIN_COS_TURN or yp[0] < 0:
            return None
        return new, yp, cos_turn

    def _is_ahead(self, new: F64Array) -> bool:
        """Tell if a new point can be reached without turning more than what is allowed.

        If the tangent never deviates from the current one by more than an angle, neither
        does the line between the two points.
        """
        chord = new - self.y
        return float(chord @ self._yp) >= _MIN_COS_TURN * norm(chord)

    def _solve_at_end(self, point: F64Array, length: float) -> F64Array:
        """Correct a point at exactly `lam = 1` with Newton steps, until they converge.

        A point that is close to the curve and to `lam = 1` can still be far from the
        solution, if the curve is steep there. The solution must not be farther from
        `point` than `length`, the length of the last step, unless any solution will do.

        The error is the sum of the steps that would follow, if they decrease at the same
        rate as the last one. It is longer than the last step if the convergence is slow,
        as at a multiple root, where the Jacobian is singular.

        If the steps stop decreasing, or nearly, roundoff, noise or a singular Jacobian
        limits the accuracy. The solution is accepted if it is at least as accurate as the
        points of the curve, and the tolerances are increased accordingly.
        """
        max_distance = math.inf if self._settings.any_solution else length
        z = point.copy()
        z[0] = 1.0
        best, best_size = z, math.inf
        # Error of the best point, or the longest step since then if it is longer. The
        # shortest step can be short by chance
        error = math.inf
        previous_size = math.inf
        increases = 0
        for _ in range(_MAX_FINAL_CORRECTIONS):
            step = self._corrector.correct_at_end(z)
            z = z + step
            z[0] = 1.0
            if norm(z - point) > max_distance:
                break
            size = norm(step[1:])
            if size < best_size:
                rate = size / previous_size
                best, best_size = z, size
                error = size * max(1.0, rate / (1 - rate))
                if error <= self.rtol * norm(z[1:]) + self.atol:
                    return z
                # If the error is still large, the convergence may become faster, for
                # example after passing close to another solution
                curve_error = self._track_rtol * norm(z[1:]) + self._track_atol
                if rate > _MAX_FINAL_RATE and error <= curve_error:
                    break
            else:
                error = max(error, size)
                increases += 1
                if increases == 2:
                    break
            previous_size = size

        x_size = norm(best[1:])
        if error > self._track_rtol * x_size + self._track_atol:
            raise SolveFailure(Status.CORRECTOR_FAILED)
        increase = error / (self.rtol * x_size + self.atol)
        self.rtol *= increase
        self.atol *= increase
        return best
