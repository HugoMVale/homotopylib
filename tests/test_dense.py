"""Tests of the solver with dense Jacobians."""

import dataclasses
import itertools
import json
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp
from numpy.testing import assert_allclose, assert_array_equal
from problems import PROBLEMS, assert_same_path, brown_f, brown_jac, solve_and_record
from scipy.optimize import OptimizeResult, OptimizeWarning

import homotopylib
from homotopylib import _solve, fixed_point, root, track_curve
from homotopylib._dense import DenseCorrector
from homotopylib._homotopy import Homotopy, Kind
from homotopylib._numerics import is_finite
from homotopylib._result import MESSAGES, SolveFailure, Status
from homotopylib._tracker import Settings, Tracker

REFERENCE = json.loads((Path(__file__).parent / "reference" / "hompack.json").read_text())
DENSE = [problem for problem in PROBLEMS.values() if problem.sparsity is None]
EPS = np.finfo(float).eps


def solver(problem):
    """Public function that solves a test problem."""
    return track_curve if problem.kind == "curve" else getattr(homotopylib, problem.kind)


ZERO = np.zeros(1)


def cubic(x):
    """Scalar function with a root at 2."""
    return x**3 - 8.0


def cubic_jac(x):
    """Jacobian of `cubic`."""
    return np.diag(3 * x**2)


# Comparison with hompack


@pytest.mark.parametrize("problem", DENSE, ids=lambda problem: problem.name)
def test_same_path_as_hompack(problem):
    """The steps and the curve are those of the Fortran library."""
    reference = REFERENCE["problems"][problem.name]["analytical"]
    result, last = solve_and_record(
        solver(problem), problem.fun, problem.x0, jac=problem.jac, **problem.tolerances
    )
    assert result.success
    # Its 273 steps accumulate roundoff, which depends on the processor
    arc_rtol = 1e-7 if problem.name == "watson_10" else 1e-8
    assert_same_path(result, last, reference, arc_rtol=arc_rtol)
    assert_allclose(result.x, reference["x"], rtol=1e-9)
    assert result.lam == 1.0


@pytest.mark.parametrize("n", [1, 2, 30])
def test_solution_is_accurate(n):
    """The residual is small, also for a Jacobian that is not symmetric."""
    matrix = np.random.default_rng(n).normal(size=(n, n)) / np.sqrt(n)

    def fun(x):
        return x + 0.5 * np.tanh(matrix @ x) - 1.0

    def jac(x):
        return np.eye(n) + 0.5 * matrix / np.cosh(matrix @ x)[:, None] ** 2

    result = root(fun, np.zeros(n), jac=jac)
    assert result.success
    assert_allclose(fun(result.x), 0.0, atol=1e-9)


# Failures of `root` and `fixed_point`


def test_step_limit():
    """The point reached is returned if `maxiter` is too small."""
    result = root(cubic, 0.0, jac=cubic_jac, maxiter=2)
    assert (result.success, result.status, result.nit) == (False, -1, 2)
    assert 0 < result.lam < 1
    assert "maximum number of steps" in result.message


def test_nonfinite_at_start():
    """A NaN at the starting point is reported at once."""
    result = root(lambda x: x * np.nan, np.zeros(2), jac=lambda x: np.eye(2))
    assert (result.status, result.nit, result.nfev) == (-5, 0, 2)


def test_nonfinite_jacobian():
    """A NaN in the Jacobian is reported."""
    result = root(cubic, 0.0, jac=lambda x: [[np.nan]])
    assert (result.status, result.nit) == (-5, 0)


def test_nonfinite_along_the_curve():
    """The step is reduced, and the solve ends where the function is still defined."""

    def fun(x):
        return np.where(x > 0.3, np.nan, cubic(x))

    result = root(fun, 0.0, jac=cubic_jac)
    assert result.status == -5
    assert result.nit > 0
    assert_allclose(result.x, 0.3, atol=1e-6)
    assert result.x[0] <= 0.3


def test_nonfinite_values_can_be_avoided():
    """The solve goes on if a smaller step avoids a non-finite value."""
    calls = []

    def fun(x):
        calls.append(x)
        return cubic(x) * (np.inf if len(calls) == 4 else 1.0)

    result = root(fun, 0.0, jac=cubic_jac)
    assert result.success
    assert_allclose(result.x, 2.0)


@pytest.mark.parametrize("kwargs", [{"rtol": 1e-30, "atol": 0.0}, {"rtol": 1e-33}])
def test_unattainable_tolerances(kwargs):
    """Tolerances that are too small are increased, with a warning."""
    kwargs: dict[str, Any] = {"track_atol": 0.0, **kwargs}
    with pytest.warns(OptimizeWarning, match="increased") as record:
        result = root(brown_f, np.zeros(5), jac=brown_jac, **kwargs)
    assert record[0].filename == __file__
    assert result.rtol > kwargs["rtol"]
    assert_allclose(result.x, 1.0, rtol=1e-8)


# Failures and difficulties of curves


@pytest.mark.parametrize(
    ("rho", "jac", "status"),
    [
        (lambda lam, x: x, lambda lam, x: (1.0, 1.0) if lam == 0 else (0.0, 0.0), -3),
        (lambda lam, x: 1.0, lambda lam, x: (0.0, 1.0), -4),
        (lambda lam, x: lam - x + 2 * x**2, lambda lam, x: (1.0, 4 * x - 1.0), -2),
    ],
    ids=["rank loss", "corrector failure", "lost curve"],
)
def test_terminal_failures(rho, jac, status):
    """The failures of the Fortran tests of hompack have the same outcome."""
    result = track_curve(rho, 0.0, jac=jac)
    assert (result.success, result.status) == (False, status)
    assert result.nfev > 0


def test_curve_with_folds():
    """Follow a curve where `lam` decreases for a while."""

    def rho(lam, x):
        return lam - (2 * x**3 - 3 * x**2 + 1.2 * x) / 0.7

    def jac(lam, x):
        return 1.0, -(6 * x**2 - 6 * x + 1.2) / 0.7

    lams = []
    result = track_curve(rho, 0.0, jac=jac, callback=lambda r: lams.append(r.lam))
    assert result.success
    assert np.min(np.diff(lams)) < 0
    assert_allclose(rho(1.0, result.x), 0.0, atol=1e-9)


def test_curve_arguments():
    """The Jacobian is not transposed, and extra arguments are passed on."""
    matrix = np.array([[2.0, 1.0, 0.0], [0.0, 3.0, -1.0], [0.5, 0.0, 2.0]])

    def rho(lam, x, a, b):
        assert isinstance(lam, float | complex)
        return a @ x + 0.1 * x**3 - lam * b

    def jac(lam, x, a, b):
        return -b, a + np.diag(0.3 * x**2)

    args = (matrix, np.array([1.0, 2.0, 3.0]))
    result = track_curve(rho, np.zeros(3), args, jac=jac)
    assert_allclose(rho(1.0, result.x, *args), 0.0, atol=1e-9)
    # A wrong Jacobian would need more evaluations
    expected = track_curve(rho, np.zeros(3), args, jac="cs")
    assert result.nit == expected.nit
    assert result.nfev == expected.nfev - 4 * result.njev


def test_rank_loss_does_not_depend_on_scale():
    """A regular but very small or large Jacobian is not a loss of rank."""

    def corrector(scale):
        def jac(lam, x):
            return scale, 2 * scale

        homotopy = Homotopy(Kind.CURVE, lambda lam, x: 0.0, jac, np.zeros(1))
        return DenseCorrector(homotopy)

    y, previous = np.zeros(2), np.array([1.0, 0.0])
    for scale in (1e-100, 1e100):
        yp = corrector(scale).tangent(y, previous)
        assert_allclose(yp, np.array([2.0, -1.0]) / np.sqrt(5))
    with pytest.raises(SolveFailure):
        corrector(0.0).tangent(y, previous)


def test_end_point_without_overshoot():
    """The last step can end exactly at `lam = 1`."""
    steps = []
    result = root(
        lambda x: x - 1.0,
        1.0,
        jac=lambda x: 1.0,
        min_step=0.25,
        max_step=0.25,
        callback=steps.append,
    )
    assert [step.lam for step in steps] == [0.25, 0.5, 0.75, 1.0]
    assert (result.success, result.lam, result.arc_length) == (True, 1.0, 1.0)


SCRIPTED_SETTINGS = Settings(
    rtol=1e-10,
    atol=1e-10,
    track_rtol=5e-6,
    track_atol=5e-6,
    maxiter=1000,
    min_step=0.4,
    max_step=0.4,
    max_relative_step=0.0,
    usual_max_step=1.0,
    min_factor=0.1,
    max_factor=7.0,
    any_solution=True,
)


class ScriptedCorrector:
    """Corrector of a straight curve, where every prediction is right."""

    def tangent(self, y, previous):
        """Keep the direction."""
        return previous

    def correct_prediction(self, y, yp, z, rtol, atol, rebuild):
        """Accept the prediction."""
        return z

    def distance_to_curve(self):
        """Accept every point."""
        return 0.0

    def correct_at_end(self, z):
        """Accept the end point."""
        return np.zeros_like(z)


class NeverConverges(ScriptedCorrector):
    """Corrector that keeps moving the solution."""

    def correct_at_end(self, z):
        """Move forever."""
        return np.array([0.0, 1.0])


def test_end_point_failure():
    """The solve fails if the solution is not found, even after shorter steps."""
    tracker = Tracker(NeverConverges(), np.zeros(1), SCRIPTED_SETTINGS)
    assert tracker.run() is Status.CORRECTOR_FAILED
    # The last point is still the one before the failed step
    assert tracker.y[0] < 1
    assert_allclose(tracker.y, (1.0, 0.0), atol=1e-14)


def noisy_cubic(noise):
    """Return `cubic` with random errors."""
    rng = np.random.default_rng(0)
    return lambda x: cubic(x) + rng.uniform(-noise, noise)


class FinalCorrector(ScriptedCorrector):
    """Corrector that makes given steps at `lam = 1`."""

    def __init__(self, steps):
        self._steps = itertools.chain(steps, itertools.repeat(1e3))
        self.points = []

    def correct_at_end(self, z):
        """Make the next step, or a long one if there are no more."""
        step = next(self._steps)
        self.points.append(z[1] + step)
        return np.array([0.0, step])


def run_final_corrections(steps, **settings):
    """Return the outcome with given steps at `lam = 1`."""
    tracker = Tracker(
        FinalCorrector(steps),
        np.zeros(1),
        dataclasses.replace(SCRIPTED_SETTINGS, **settings),
    )
    return tracker, tracker.run()


def test_last_corrections_that_converge():
    """The steps can increase once, and the last one must be short."""
    tracker, status = run_final_corrections([1e-3, 1e-6, 1e-5, 1e-12])
    assert status is Status.SUCCESS
    assert_allclose(tracker.y, [1.0, 1e-3 + 1.1e-5 + 1e-12], rtol=1e-12)
    assert (tracker.rtol, tracker.atol) == (1e-10, 1e-10)


def test_last_corrections_that_stagnate():
    """The best point is returned, and the longest step after it is its error."""
    tracker, status = run_final_corrections([1e-3, 1e-7, 3e-7, 2e-7])
    assert status is Status.SUCCESS
    assert_allclose(tracker.y, [1.0, 1e-3 + 1e-7], rtol=1e-12)
    assert_allclose((tracker.rtol, tracker.atol), 3e-7, rtol=2e-3)


def test_last_corrections_that_are_not_accurate():
    """The solution must be at least as accurate as the curve."""
    for steps in ([1e-3, 1e-7, 1e-4, 1e-7], [1e-3, 1e-4, 1e-3, 1e-3]):
        _, status = run_final_corrections(steps * 100)
        assert status is Status.CORRECTOR_FAILED


class DistantSolution(ScriptedCorrector):
    """Corrector that always finds the same solution at `lam = 1`."""

    def __init__(self, solution):
        self._solution = solution

    def correct_at_end(self, z):
        """Go to the solution."""
        return np.array([0.0, self._solution - z[1]])


@pytest.mark.parametrize("any_solution", [False, True])
@pytest.mark.parametrize("solution", [0.1, 0.3])
def test_distance_to_the_last_solution(solution, any_solution):
    """A solution farther than the last step, 0.2, can be on another curve."""
    settings = dataclasses.replace(SCRIPTED_SETTINGS, any_solution=any_solution)
    tracker = Tracker(DistantSolution(solution), np.zeros(1), settings)
    status = tracker.run()
    if any_solution or solution < 0.2:
        assert status is Status.SUCCESS
        assert_allclose(tracker.y, [1.0, solution])
    else:
        assert status is Status.CORRECTOR_FAILED


class FinalSteps(ScriptedCorrector):
    """Corrector whose Newton steps at `lam = 1` have given lengths."""

    def __init__(self, sizes):
        self._sizes = sizes
        self.used = 0

    def correct_at_end(self, z):
        """Move by the next length, or by the first one if the search starts again."""
        if z[1] == 0:
            self.used = 0
        self.used += 1
        return np.array([0.0, self._sizes[self.used - 1]])


@pytest.mark.parametrize(
    ("rate", "used", "error"),
    [
        # The tolerance is reached with an error of `size * rate / (1 - rate)`
        (0.5, 15, None),
        (0.8, 49, None),
        # The convergence is so slow that the second step is the last one
        (0.96, 2, 1e-6 * 0.96 * 0.96 / 0.04),
    ],
)
def test_error_from_the_rate_of_convergence(rate, used, error):
    """The error includes the steps that would follow the last one."""
    settings = dataclasses.replace(SCRIPTED_SETTINGS, track_atol=1e-4)
    corrector = FinalSteps(1e-6 * rate ** np.arange(60))
    tracker = Tracker(corrector, np.zeros(1), settings)
    assert tracker.run() is Status.SUCCESS
    assert corrector.used == used
    # The solution is almost zero, so only `atol` matters
    assert_allclose(tracker.atol, 1e-10 if error is None else error, rtol=1e-4)


def test_error_after_an_irregular_step():
    """The rate is that of consecutive steps, and the longest last step is the error."""
    settings = dataclasses.replace(SCRIPTED_SETTINGS, track_atol=1e-4)
    corrector = FinalSteps([1e-6, 1.9e-6, 0.97e-6, 1.5e-6])
    tracker = Tracker(corrector, np.zeros(1), settings)
    assert tracker.run() is Status.SUCCESS
    assert_allclose(tracker.atol, 1.5e-6, rtol=1e-4)


def test_convergence_that_is_slow_for_a_while():
    """The search does not stop early if the solution is not accurate enough yet."""
    corrector = FinalSteps([1e-3, 0.97e-3, 1e-5, 1e-11])
    settings = dataclasses.replace(SCRIPTED_SETTINGS, track_atol=1e-4)
    tracker = Tracker(corrector, np.zeros(1), settings)
    assert tracker.run() is Status.SUCCESS
    assert (corrector.used, tracker.atol) == (4, 1e-10)


class LastPoint(ScriptedCorrector):
    """Corrector with a given tangent along the curve, and another at `lam = 1`."""

    def __init__(self, along, at_end, solution):
        self._along = along
        self._at_end = at_end
        self._solution = solution

    def tangent(self, y, previous):
        """Return the tangent of the place."""
        angle = np.radians(self._at_end if y[0] == 1 else self._along)
        return np.array([np.cos(angle), np.sin(angle)])

    def correct_at_end(self, z):
        """Go to the solution."""
        return np.array([0.0, self._solution - z[1]])


@pytest.mark.parametrize("any_solution", [False, True])
@pytest.mark.parametrize(
    ("along", "at_end", "solution", "on_curve"),
    [
        (80, 85, 5.67, True),
        # `lam` decreases at the solution
        (80, 95, 5.67, False),
        # The tangent turns too much
        (0, 70, 0.0, False),
        # The last step, from (0.97, 5.51) to (1, 5.52), is not along the tangent
        (80, 80, 5.52, False),
    ],
)
def test_solution_must_be_on_the_curve(along, at_end, solution, on_curve, any_solution):
    """The solution is checked like any other point, unless any solution is good."""
    settings = dataclasses.replace(SCRIPTED_SETTINGS, any_solution=any_solution)
    tracker = Tracker(LastPoint(along, at_end, solution), np.zeros(1), settings)
    expected = Status.SUCCESS if on_curve or any_solution else Status.CORRECTOR_FAILED
    assert tracker.run() is expected
    assert (tracker.y[0] == 1) == (expected is Status.SUCCESS)


class Overshoot(ScriptedCorrector):
    """Corrector that moves points close to `lam = 1` beyond it."""

    def correct_prediction(self, y, yp, z, rtol, atol, rebuild):
        """Move the point."""
        return z + np.array([0.3, 0.0]) if z[0] > 0.75 else z


def test_corrector_that_goes_beyond_one():
    """The solution is then searched from the corrected point."""
    points = []

    def report(tracker):
        points.append(tracker.y[0])
        return False

    tracker = Tracker(Overshoot(), np.zeros(1), SCRIPTED_SETTINGS, report)
    assert tracker.run() is Status.SUCCESS
    assert_allclose(points, [0.4, 1.0])


class Rejected(ScriptedCorrector):
    """Corrector whose points are only good if the steps are short."""

    def __init__(self, reason):
        self._reason = reason
        self._length = 0.0

    def correct_prediction(self, y, yp, z, rtol, atol, rebuild):
        """Move the prediction sideways if the step is long."""
        self._length = np.linalg.norm(z - y)
        is_far = self._reason == "direction" and self._length > 0.05
        return z + (np.array([0.0, 2 * self._length]) if is_far else 0.0)

    def distance_to_curve(self):
        """Return a distance above the tolerance if the step is long."""
        # The largest one is about 10 times 5e-6*(norm(y) + 1)
        is_far = self._reason == "distance" and self._length > 0.05
        return 2e-4 if is_far else 2e-5


@pytest.mark.parametrize("reason", ["direction", "distance"])
def test_points_that_are_not_on_the_curve(reason):
    """Steps are shortened until the new point is ahead, and on the curve."""
    points = []

    def report(tracker):
        points.append(tracker.y)
        return False

    tracker = Tracker(Rejected(reason), np.zeros(1), SCRIPTED_SETTINGS, report)
    assert tracker.run() is Status.SUCCESS
    assert len(points) > 10
    # The last step is not a prediction that has to be corrected
    assert np.linalg.norm(np.diff(points[:-1], axis=0), axis=1).max() <= 0.05
    assert_allclose([point[1] for point in points], 0.0)


def test_noisy_function():
    """The tolerances increase to the accuracy that the function allows."""
    with pytest.warns(OptimizeWarning, match="tolerances could not be achieved"):
        result = root(noisy_cubic(1e-7), 0.0, jac=cubic_jac, rtol=1e-13, atol=0.0)
    assert result.success
    assert_allclose(result.x, 2.0, atol=1e-7)
    assert 1e-13 < result.rtol < 1e-7


def test_function_that_is_too_noisy():
    """The accuracy of the solution must not be worse than that of the curve."""
    result = root(noisy_cubic(1e-3), 0.0, jac=cubic_jac, track_rtol=1e-6)
    assert not result.success


@pytest.mark.parametrize(
    ("solve", "fun", "advice"),
    [
        (root, lambda x: 3 - x, "change the sign of `fun`"),
        (root, lambda x: np.tanh(x) + 2, "change the sign of `fun`"),
        (fixed_point, lambda x: 2 * x - 3, "with `root`"),
        (track_curve, lambda lam, x: (0.5 - lam) * x - lam, "may not reach `lam = 1`"),
    ],
    ids=["pole", "no solution", "fixed point", "curve"],
)
def test_hint_if_the_curve_goes_to_infinity(solve, fun, advice):
    """The message tells that `x` is very large, whatever the status."""
    result = solve(fun, 0.0)
    assert not result.success
    assert result.message.startswith(MESSAGES[result.status])
    assert "`x` has become very large" in result.message
    assert advice in result.message


def test_advice_if_the_curve_goes_to_infinity():
    """The advice of the hint gives the solution."""
    assert_allclose(root(lambda x: x - 3, 0.0).x, 3.0)
    assert_allclose(root(lambda x: (2 * x - 3) - x, 0.0).x, 3.0)


@pytest.mark.parametrize("sparsity", [None, np.eye(1)], ids=["dense", "sparse"])
def test_wrong_start_of_a_curve(sparsity):
    """A small error of `x0` does not matter, and a large one is suggested."""

    def solve(error):
        return track_curve(lambda lam, x: x - lam - error, 0.0, jac_sparsity=sparsity)

    result = solve(1e-3)
    assert result.success
    assert_allclose(result.x, 1.001)
    result = solve(1.0)
    assert (result.status, result.nit) == (Status.CORRECTOR_FAILED, 0)
    assert result.message.startswith(MESSAGES[Status.CORRECTOR_FAILED])
    assert "check that `x0` is a solution" in result.message


@pytest.mark.parametrize(
    ("status", "kind", "nit"),
    [
        # The start was good enough for a step
        (Status.CORRECTOR_FAILED, Kind.CURVE, 1),
        # Every `x0` is a solution at `lam = 0`
        (Status.CORRECTOR_FAILED, Kind.ROOT, 0),
        (Status.CORRECTOR_FAILED, Kind.FIXED_POINT, 0),
        # The message already explains the cause
        (Status.NONFINITE, Kind.CURVE, 0),
        (Status.RANK_LOSS, Kind.CURVE, 0),
    ],
)
def test_no_hint_about_the_start(status, kind, nit):
    """There is no hint if `x0` is probably not the cause."""
    x = np.zeros(1)
    assert _solve._describe(status, kind, x, x, nit) == MESSAGES[status]


def test_no_hint_about_infinity():
    """There is no hint if `x` is not large, compared to its start and its scale."""

    def stop(result):
        if result.x[0] < -1e7:
            raise StopIteration

    def fun(x):
        return 3e9 - x

    results = [
        # The start is large
        root(fun, 1e9, maxiter=5),
        root(fun, 0.0, x_scale=1e9, fun_scale=1e9, maxiter=5),
        # The equations are repeated
        root(lambda x: [x[0] + x[1] - 1] * 2, [0.0, 0.0]),
        # The user has stopped it
        root(fun, 0.0, callback=stop),
        # It is a solution
        root(lambda x: x - 3e7, 0.0),
    ]
    # The third status depends on roundoff
    assert [result.success for result in results] == [False] * 4 + [True]
    assert results[3].status == Status.STOPPED
    for result in results:
        assert result.message == MESSAGES[result.status]


def test_every_status_has_a_message():
    """Every status is described."""
    assert MESSAGES.keys() == set(Status)


# Interface


@pytest.mark.parametrize("solve", [root, fixed_point])
def test_scalars_lists_and_args(solve):
    """Scalars, lists and extra arguments are accepted."""
    shift = 1.0 if solve is root else 0.0

    def fun(x, a, b):
        return [a * x[0] + b + shift]

    def jac(x, a, b):
        return a

    a = 0.5
    result = solve(fun, 0, (a, 3.0), jac=jac)
    assert result.x.shape == (1,)
    assert_allclose(result.x, -4.0 / a if solve is root else 3.0 / (1 - a))


def test_single_argument_without_tuple():
    """As in SciPy, `args` can be a single value."""
    result = root(lambda x, a: x - a, 0.0, 3.0, jac=lambda x, a: 1.0)
    assert_allclose(result.x, 3.0)


def test_evaluation_counts():
    """`nfev` and `njev` are the numbers of calls."""
    calls = {"fun": 0, "jac": 0}

    def fun(x):
        calls["fun"] += 1
        return brown_f(x)

    def jac(x):
        calls["jac"] += 1
        return brown_jac(x)

    result = root(fun, np.zeros(4), jac=jac)
    assert {"fun": result.nfev, "jac": result.njev} == calls


def test_arguments_are_copies():
    """Functions can keep or modify `x`, and reuse the array that they return."""
    x0 = np.zeros(5)
    out = np.empty(5)
    points = []

    def fun(x):
        out[:] = brown_f(x)
        points.append(x)
        x[:] = np.nan
        return out

    def jac(x):
        value = brown_jac(x)
        x[:] = np.nan
        return value

    expected = root(brown_f, x0, jac=brown_jac)
    result = root(fun, x0, jac=jac)
    assert_array_equal(result.x, expected.x)
    assert_array_equal(x0, np.zeros(5))
    assert len({id(point) for point in points}) == result.nfev


@pytest.mark.parametrize("solve", [root, fixed_point])
def test_value_of_the_function(solve):
    """The result has the value of the function at `x`, also after a failure."""
    for maxiter in (2, 1000):
        result = solve(np.cos, [0.1, 0.2], maxiter=maxiter)
        assert result.success == (maxiter > 2)
        assert_array_equal(result.fun, np.cos(result.x))


def test_value_of_the_curve():
    """For a curve, it is the value of the map at `(lam, x)`."""

    def rho(lam, x):
        return x**3 + x - 3 * lam

    for maxiter in (2, 1000):
        result = track_curve(rho, 0.0, maxiter=maxiter)
        assert_array_equal(result.fun, rho(result.lam, result.x))


# Correct results where hompack fails


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("scale", [1e-5, 1e-10, 1e-16])
def test_small_values(scale, sparse):
    """The solution is accurate, however small the function is."""

    def jac(x):
        value = np.diag(scale * (3 * x**2 + 1))
        return sp.csc_array(value) if sparse else value

    result = root(lambda x: scale * (x**3 + x - 3), 1.0, jac=jac)
    assert result.success
    assert_allclose(result.x, 1.2134116627622296, rtol=1e-12)


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("scale", [1e-1, 1e-2, 1e-3, 1e-4])
def test_equation_in_other_units(scale, sparse):
    """The step to the solution is repeated with half the size if it is not found."""
    rng = np.random.default_rng(0)
    matrix, b = 0.3 * rng.normal(size=(5, 5)), rng.normal(size=5)
    scales = np.array([scale, 1, 1, 1, 1])

    def fun(x):
        return scales * (x + matrix @ np.tanh(x) - b)

    def jac(x):
        value = scales[:, None] * (np.eye(5) + matrix / np.cosh(x) ** 2)
        return sp.csc_array(value) if sparse else value

    result = root(fun, np.zeros(5), jac=jac)
    assert result.success
    assert_allclose(result.fun / scales, 0.0, atol=1e-10)


def diodes(lam, u):
    """Balances of two connected parts with an exponential source, and its derivative."""
    source = lam * np.array([0.55, 0.79]) * np.exp(u / (1 + 0.2 * u))
    return np.array([[1.1, 0.09], [0.09, 1.1]]) @ u - source, source


UNITS = np.array([0.8, 2.5e-3])


def test_points_are_on_the_curve():
    """Points are not accepted only because the steps of the corrector are short."""
    scales = np.array([2.4e-3, 1e-2])

    def rho(lam, x):
        return scales * diodes(lam, x / UNITS)[0]

    def jac(lam, x):
        u = x / UNITS
        source = diodes(lam, u)[1]
        dx = np.array([[1.1, 0.09], [0.09, 1.1]]) - np.diag(source / (1 + 0.2 * u) ** 2)
        return -scales * source / lam if lam else -scales * diodes(1.0, u)[1], (
            scales[:, None] * dx / UNITS
        )

    steps = []
    # The exponential can overflow at points that are then rejected
    with np.errstate(all="ignore"):
        track_curve(rho, np.zeros(2), jac=jac, max_step=3.0, callback=steps.append)
    assert len(steps) > 5
    for step in steps:
        assert_allclose(rho(step.lam, step.x), 0.0, atol=1e-6)


SPARSITIES = [None, np.ones((1, 1))]


@pytest.mark.parametrize("sparsity", SPARSITIES, ids=["dense", "sparse"])
@pytest.mark.parametrize("distance", [1e4, 1e10, 1e20])
def test_distant_solution(distance, sparsity):
    """The steps become longer as the unknowns grow."""
    result = root(lambda x: x - distance, 0.0, jac_sparsity=sparsity)
    assert result.success
    assert_allclose(result.x, distance, rtol=1e-9)


@pytest.mark.parametrize("sparsity", SPARSITIES, ids=["dense", "sparse"])
def test_large_unknowns(sparsity):
    """Unknowns that make `lam` negligible do not cause errors."""
    size = 6e23
    result = root(lambda x: x - 1.1 * size, size, jac_sparsity=sparsity)
    assert result.success
    assert_allclose(result.x, 1.1 * size, rtol=1e-9)
    result = track_curve(lambda lam, x: x / size - 1 - lam, size, jac_sparsity=sparsity)
    assert result.success
    assert_allclose(result.x, 2 * size, rtol=1e-9)


def test_explicit_max_step_does_not_grow():
    """Only the default maximum step depends on `x`."""
    lengths = {}
    for max_step in (None, 1.0):
        steps = []
        root(lambda x: x - 500, 100.0, max_step=max_step, callback=steps.append)
        lengths[max_step] = np.diff([step.arc_length for step in steps]).max()
    assert_allclose(lengths[1.0], 1.0, rtol=1e-6)
    assert 5 < lengths[None] < 0.05 * 500 * 1.001


@pytest.mark.parametrize("scale", [20.0, 1e2, 1e4, 1e6])
def test_large_values(scale):
    """A step that lands at a negative `lam` is not a turn of the curve."""
    steps = []
    result = root(lambda x: scale * (x**3 + x - 3), 1.0, callback=steps.append)
    assert result.success
    assert_allclose(result.x, 1.2134116627622296, rtol=1e-12)
    assert all(step.lam >= 0 for step in steps)


def test_curve_that_returns_to_the_start():
    """The curve is lost if `lam` was decreasing before it became negative."""
    result = track_curve(lambda lam, x: lam - x * (1 - x), 0.0, max_step=0.1)
    assert result.status == Status.LOST_CURVE
    assert_allclose(result.x, 1.0, atol=0.2)


def test_different_units():
    """The accuracy and the rank do not depend on the units of `rho` and `x`."""
    matrix = np.array([[2.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]])
    b = np.array([1.0, 2.0, 4.0])
    equations = np.array([1e20, 1e-20, 1.0])
    unknowns = np.array([1.0, 1e8, 1e-8])

    def rho(lam, x):
        return equations * (matrix @ (x / unknowns) - lam * b)

    def jac(lam, x):
        return -equations * b, equations[:, None] * matrix / unknowns

    corrector = DenseCorrector(Homotopy(Kind.CURVE, rho, jac, np.zeros(3)))
    yp = corrector.tangent(np.zeros(4), np.array([1.0, 0.0, 0.0, 0.0]))
    assert_allclose(yp[1:] / yp[0], unknowns * np.linalg.solve(matrix, b), rtol=1e-7)


def test_right_angle():
    """A prediction where the curve is normal to the tangent is tried again closer."""
    corrector = DenseCorrector(
        Homotopy(Kind.CURVE, lambda lam, x: lam - x, lambda lam, x: ([1], [[-1]]), ZERO)
    )
    normal = np.array([1.0, -1.0]) / np.sqrt(2)
    with pytest.raises(SolveFailure) as failure:
        corrector.correct_prediction(np.zeros(2), normal, np.ones(2), 1e-6, 1e-6, True)
    assert failure.value.status is Status.RANK_LOSS
    assert failure.value.avoidable


def test_no_warnings_with_huge_values():
    """Finite values that are close to the largest number do not overflow."""
    size = 1e307
    result = track_curve(
        lambda lam, x: size * (x - 100 - lam),
        100.0,
        jac=lambda lam, x: ([-size], [[size]]),
    )
    assert result.success
    assert_allclose(result.x, 101.0)


def test_function_is_called_before_the_jacobian():
    """The Jacobian can use what the function has stored, also at the start."""
    stored = {}

    def fun(x):
        stored["jac"] = cubic_jac(x)
        return cubic(x)

    result = root(fun, 1.0, jac=lambda x: stored["jac"])
    assert result.success


def test_callback_with_keyword():
    """The callback can require the keyword, as in `minimize`."""
    steps = []

    def callback(*, intermediate_result):
        steps.append(intermediate_result)

    result = root(cubic, 0.0, callback=callback)
    assert len(steps) == result.nit


def test_callback():
    """The callback gets every point of the curve, which it can keep."""
    steps: list[OptimizeResult] = []
    result = root(cubic, 0.0, jac=cubic_jac, callback=steps.append)
    assert [step.nit for step in steps] == list(range(1, result.nit + 1))
    assert np.all(np.diff([step.arc_length for step in steps]) > 0)
    assert steps[-1].lam >= 1 > steps[-2].lam
    assert steps[0].x[0] != steps[1].x[0]
    for step in steps:
        assert_allclose(step.lam * cubic(step.x) + (1 - step.lam) * step.x, 0, atol=1e-4)


def test_callback_stops():
    """`StopIteration` stops the solve at the current point."""
    steps = []

    def callback(step):
        steps.append(step)
        if step.nit == 2:
            raise StopIteration

    result = root(cubic, 0.0, jac=cubic_jac, callback=callback)
    assert (result.success, result.status, result.nit) == (False, -6, 2)
    assert_array_equal(result.x, steps[-1].x)


@pytest.mark.parametrize("name", ["fun", "jac", "callback"])
@pytest.mark.parametrize("error", [ValueError, StopIteration, KeyboardInterrupt])
def test_exceptions_are_propagated(name, error):
    """Exceptions of the functions of the user are not changed."""
    if name == "callback" and error is StopIteration:
        pytest.skip("stops the solve")

    def fail(x):
        raise error("mine")

    functions: dict[str, Any] = {
        "fun": cubic,
        "jac": cubic_jac,
        "callback": None,
        name: fail,
    }
    with pytest.raises(error, match="mine"):
        root(functions["fun"], 0.0, jac=functions["jac"], callback=functions["callback"])


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"fun": 1}, TypeError, "`fun`"),
        ({"jac": 1}, ValueError, "`jac`"),
        ({"callback": 1}, TypeError, "`callback`"),
        ({"jac": "4-point"}, ValueError, "`jac`"),
        ({"x0": []}, ValueError, "`x0`"),
        ({"x0": np.zeros((2, 2))}, ValueError, "`x0`"),
        ({"x0": np.nan}, ValueError, "`x0`"),
        ({"x0": 1j}, TypeError, "`x0`"),
        ({"rtol": 0.0}, ValueError, "`rtol`"),
        ({"atol": -1.0}, ValueError, "`atol`"),
        ({"atol": np.inf}, ValueError, "`atol`"),
        ({"maxiter": 0}, ValueError, "`maxiter`"),
        ({"maxiter": 1.5}, TypeError, "integer"),
        ({"track_rtol": 0.0}, ValueError, "`track_rtol`"),
        ({"track_atol": -1.0}, ValueError, "`track_atol`"),
        ({"min_step": 2.0}, ValueError, "`min_step`"),
        ({"max_step": np.nan}, ValueError, "`max_step`"),
        ({"min_factor": 1.1}, ValueError, "`min_factor`"),
        ({"max_factor": 0.9}, ValueError, "`max_factor`"),
        ({"fun": lambda x: [1.0, 2.0]}, ValueError, "`fun` must return"),
        ({"fun": lambda x: x * 1j}, TypeError, "`fun` must return"),
        ({"jac": lambda x: [1.0, 2.0]}, ValueError, "`jac` must return"),
    ],
)
def test_invalid_arguments(kwargs, error, match):
    """Invalid arguments and return values are rejected."""
    kwargs: dict[str, Any] = {"fun": cubic, "x0": 0.0, "jac": cubic_jac, **kwargs}
    with pytest.raises(error, match=match):
        root(**kwargs)


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"rho": 1}, TypeError, "`rho` must be callable"),
        ({"rho": lambda lam, x: [1.0, 2.0]}, ValueError, "`rho` must return"),
        ({"jac": lambda lam, x: 1.0}, TypeError, "tuple"),
        ({"jac": lambda lam, x: (1.0, 1.0, 1.0)}, TypeError, "tuple"),
        ({"jac": lambda lam, x: ([1.0, 2.0], 1.0)}, ValueError, "`jac` must return"),
        ({"jac": lambda lam, x: (1.0, [1.0, 2.0])}, ValueError, "`jac` must return"),
    ],
)
def test_invalid_curve_arguments(kwargs, error, match):
    """Invalid arguments and return values of curves are rejected."""
    kwargs = {"rho": lambda lam, x: x - lam, "jac": lambda lam, x: (-1.0, 1.0), **kwargs}
    with pytest.raises(error, match=match):
        track_curve(kwargs["rho"], 0.0, jac=kwargs["jac"])


def test_step_settings():
    """The length of the steps is bounded."""
    arcs = [0.0]
    root(
        cubic,
        0.0,
        jac=cubic_jac,
        max_step=0.05,
        callback=lambda step: arcs.append(step.arc_length),
    )
    # The corrector moves the point a little
    assert np.max(np.diff(arcs)) < 0.06


def test_nested_solves():
    """A function can itself solve a problem."""

    def fun(x):
        return x - root(cubic, 0.0, jac=cubic_jac).x

    assert_allclose(root(fun, 0.0, jac=lambda x: 1.0).x, 2.0)


def test_threads():
    """Problems can be solved concurrently."""
    results = {}

    def work(n):
        results[n] = root(brown_f, np.zeros(n), jac=brown_jac)

    threads = [threading.Thread(target=work, args=(n,)) for n in range(2, 10)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for n, result in results.items():
        assert_array_equal(result.x, root(brown_f, np.zeros(n), jac=brown_jac).x)
    assert len(results) == 8


# Details


@pytest.mark.parametrize("n", [2, 6])
def test_nearly_singular_jacobian(n):
    """An equation that depends on others is detected in spite of rounding errors."""
    matrix = np.random.default_rng(3).normal(size=(n, n + 1))
    matrix[-1] = matrix[:-1].sum(axis=0) / 3
    homotopy = Homotopy(
        Kind.CURVE,
        lambda lam, x: x,
        lambda lam, x: (matrix[:, 0], matrix[:, 1:]),
        np.zeros(n),
    )
    previous = np.zeros(n + 1)
    previous[0] = 1.0
    with pytest.raises(SolveFailure) as failure:
        DenseCorrector(homotopy).tangent(np.zeros(n + 1), previous)
    assert failure.value.status is Status.RANK_LOSS


def test_singular_triangular_factor():
    """A zero pivot after an update is a loss of rank, not infinite numbers."""
    homotopy = Homotopy(Kind.CURVE, lambda lam, x: x - lam, lambda lam, x: (-1, 1), ZERO)
    corrector = DenseCorrector(homotopy)
    corrector._r = np.zeros((2, 2))
    corrector._q = np.eye(2)
    with pytest.raises(SolveFailure) as failure:
        corrector._solve(np.ones(2))
    assert failure.value.status is Status.RANK_LOSS


def test_curves_get_copies_of_x():
    """`rho` can modify `x`."""

    def rho(lam, x):
        value = x**3 + x - lam
        x[:] = np.nan
        return value

    def jac(lam, x):
        return -np.ones(2), np.diag(3 * x**2 + 1)

    result = track_curve(rho, np.zeros(2), jac=jac)
    assert_allclose(result.x, 0.6823278038280193)


def test_reused_array_with_another_shape():
    """The value is copied, also if its shape has to change."""
    out = np.empty((1, 1))

    def fun(x):
        out[0, 0] = cubic(x[0])
        return out

    result, expected = root(fun, 0.0), root(cubic, 0.0)
    assert (result.x, result.nfev) == (expected.x, expected.nfev)


@pytest.mark.parametrize("bad", ["rho", "drho_dlam", "drho_dx"])
@pytest.mark.parametrize("sparse", [False, True])
def test_nonfinite_curves(bad, sparse):
    """The solve ends where any of the values or derivatives becomes NaN."""

    def factor(name, lam):
        return np.nan if name == bad and lam > 0.3 else 1.0

    def jac(lam, x):
        drho_dx = np.eye(2) * factor("drho_dx", lam)
        drho_dlam = -np.ones(2) * factor("drho_dlam", lam)
        return drho_dlam, sp.csc_array(drho_dx) if sparse else drho_dx

    result = track_curve(
        lambda lam, x: (x - lam) * factor("rho", lam), np.zeros(2), jac=jac
    )
    assert result.status == Status.NONFINITE
    assert_allclose(result.lam, 0.3, atol=1e-6)


def test_norm_that_overflows():
    """Large numbers are finite, even if their norm is not."""
    assert is_finite(np.full(4, 1.5e308))
    assert not is_finite(np.array([1.0, np.inf]))


def test_distance_to_the_curve():
    """The distance is that along the normal, in any units of the map."""
    homotopy = Homotopy(
        Kind.CURVE, lambda lam, x: 1e6 * (x - lam), lambda lam, x: (-1e6, 1e6), ZERO
    )
    corrector = DenseCorrector(homotopy)
    corrector.tangent(np.array([1.0, 3.0]), np.array([1.0, 0.0]))
    assert_allclose(corrector.distance_to_curve(), np.sqrt(2))


@pytest.mark.parametrize("kind", Kind)
def test_values_must_be_finite(kind):
    """The map is not used if it is not finite."""

    def fun(*args):
        return np.nan * args[-1]

    homotopy = Homotopy(kind, fun, "2-point", np.ones(1))
    with pytest.raises(SolveFailure) as failure:
        homotopy.value(np.array([0.5, 1.0]))
    assert failure.value.status is Status.NONFINITE
