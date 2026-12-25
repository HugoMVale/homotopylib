"""Tests of the solver with dense Jacobians."""

import json
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from problems import PROBLEMS, brown_f, brown_jac
from scipy.optimize import OptimizeResult, OptimizeWarning

import homotopylib
from homotopylib import fixed_point, root, track_curve
from homotopylib._dense import DenseCorrector
from homotopylib._homotopy import Homotopy, Kind
from homotopylib._result import MESSAGES, SolveFailure, Status
from homotopylib._tracker import Settings, Tracker

REFERENCE = json.loads((Path(__file__).parent / "reference" / "hompack.json").read_text())
DENSE = [problem for problem in PROBLEMS.values() if problem.sparsity is None]
EPS = np.finfo(float).eps


def solver(problem):
    """Public function that solves a test problem."""
    return track_curve if problem.kind == "curve" else getattr(homotopylib, problem.kind)


def cubic(x):
    """Scalar function with a root at 2."""
    return x**3 - 8.0


def cubic_jac(x):
    """Jacobian of `cubic`."""
    return np.diag(3 * x**2)


# Comparison with hompack


@pytest.mark.parametrize("problem", DENSE, ids=lambda problem: problem.name)
def test_same_path_as_hompack(problem):
    """The steps, the evaluations and the curve are those of the Fortran library."""
    reference = REFERENCE["problems"][problem.name]["analytical"]
    result = solver(problem)(
        problem.fun, problem.x0, jac=problem.jac, **problem.tolerances
    )
    assert result.success
    assert (result.nit, result.nfev, result.njev) == (
        reference["nit"],
        reference["nfev"],
        reference["njev"],
    )
    assert_allclose(result.arc_length, reference["arc_length"], rtol=1e-8)
    assert_allclose(result.x, reference["x"], rtol=1e-9)
    assert_allclose(result.lam, 1.0, atol=1e-9)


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
    assert (result.status, result.nit, result.nfev) == (-5, 0, 1)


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


class ScriptedCorrector:
    """Corrector that moves the estimates of the end point to given points."""

    def __init__(self, points):
        self._points = [np.array(point) for point in points]
        self.estimates = []

    def tangent(self, y, previous):
        """Keep the direction."""
        return previous

    def correct_prediction(self, y, yp, z, rtol, atol, rebuild):
        """Accept the prediction."""
        return z

    def begin_final_search(self, y, yp):
        """Do nothing."""

    def correct(self, z, yp):
        """Move to the next point."""
        self.estimates.append(z)
        return self._points.pop(0) - z


@pytest.mark.parametrize(
    ("points", "estimate"),
    [
        # From (0.8, 0) and (1.2, 0). The secant through the points on the same side goes
        # too far, so the point on the other side is used
        ([(1.15, 5.0), (1.0, 5.0)], (1.0, 5.0 * 4 / 7)),
        # The secant is not defined
        ([(1.2, 3.0), (1.0, 3.0)], (1.0, 1.5)),
        # The secant between points on both sides
        ([(0.9, 3.0), (1.0, 3.0)], (1.0, 2.0)),
    ],
)
def test_estimates_of_the_end_point(points, estimate):
    """The estimates stay between the points on both sides of `lam = 1`."""
    corrector = ScriptedCorrector([*points, estimate, estimate])
    settings = Settings(1e-10, 1e-10, 5e-6, 5e-6, 1000, 0.4, 0.4, 0.1, 7.0)
    tracker = Tracker(corrector, np.zeros(1), settings)
    tracker.run()
    assert_allclose(corrector.estimates[0], (1.0, 0.0))
    assert_allclose(corrector.estimates[1], estimate)


def test_end_point_failure():
    """The solve fails if the corrector keeps moving the end point."""
    corrector = ScriptedCorrector([(1.0, float(i)) for i in range(1, 1000)])
    settings = Settings(1e-10, 1e-10, 5e-6, 5e-6, 1000, 0.4, 0.4, 0.1, 7.0)
    tracker = Tracker(corrector, np.zeros(1), settings)
    assert tracker.run() is Status.CORRECTOR_FAILED
    assert len(corrector.estimates) < 100


def test_noisy_function():
    """The accuracy is limited by that of the function, whatever the tolerances."""
    rng = np.random.default_rng(0)
    result = root(
        lambda x: cubic(x) + rng.uniform(-1e-7, 1e-7),
        0.0,
        jac=cubic_jac,
        rtol=1e-13,
        track_rtol=1e-4,
    )
    assert result.success
    assert_allclose(result.x, 2.0, atol=1e-7)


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
