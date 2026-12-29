"""Tests of the settings, and of the length of the steps."""

import inspect
import warnings
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp
from numpy.testing import assert_allclose, assert_array_equal
from problems import brown_f, brown_jac
from scipy.optimize import OptimizeWarning

from homotopylib import _solve, fixed_point, root, track_curve
from homotopylib._homotopy import Kind
from homotopylib._numdiff import METHODS
from homotopylib._result import Status
from homotopylib._tracker import Tracker

FUNCTIONS = [root, fixed_point, track_curve]

DEFAULTS = {
    name: parameter.default
    for name, parameter in inspect.signature(root).parameters.items()
    if name.startswith(("min_", "max_", "track_")) or name in ("rtol", "atol", "maxiter")
}


def cubic(x):
    """Scalar function with a root at 2."""
    return x**3 - 8.0


def cubic_jac(x):
    """Jacobian of `cubic`."""
    return np.diag(3 * x**2)


def step_lengths(fun, x0, jac, **kwargs):
    """Return the lengths of the steps of a solve, except the last."""
    arc_lengths = [0.0]
    result = root(
        fun,
        x0,
        jac=jac,
        callback=lambda step: arc_lengths.append(step.arc_length),
        **kwargs,
    )
    assert result.success
    return np.diff(arc_lengths)[:-1]


# Settings


def test_functions_have_the_same_defaults():
    """The defaults of the settings are those of the documentation."""
    expected = {
        "rtol": 1e-10,
        "atol": 1e-10,
        "maxiter": 1000,
        "track_rtol": None,
        "track_atol": None,
        "min_step": None,
        "max_step": None,
        "min_factor": 0.1,
        "max_factor": 7.0,
    }
    for function in FUNCTIONS:
        parameters = inspect.signature(function).parameters
        assert {name: parameters[name].default for name in expected} == expected


@pytest.mark.parametrize("function", FUNCTIONS)
def test_every_argument_is_forwarded(function, monkeypatch):
    """No argument of the public functions is lost or exchanged with another."""
    received = {}
    names = list(inspect.signature(_solve._solve).parameters)[1:]

    def record(kind, *args, **kwargs):
        received.update(zip(names, args, strict=False), **kwargs)

    monkeypatch.setattr(_solve, "_solve", record)
    parameters = list(inspect.signature(function).parameters)
    values = {name: object() for name in parameters}
    function(*[values.pop(name) for name in parameters[:3]], **values)
    first = {id(received[name]) for name in ("fun", "x0", "args")}
    assert len(first) == 3
    for name, value in values.items():
        assert received[name] is value, name


def test_default_settings():
    """The defaults that depend on the size of the problem."""
    settings = _solve._validate_settings(Kind.ROOT, 400, **DEFAULTS)
    assert settings.max_step == 2.0
    assert settings.track_rtol == settings.track_atol == 0.5e-5
    assert_allclose(settings.min_step, 24 * 2.2e-16, rtol=0.02)


def test_increased_atol():
    """Each tolerance is increased only as much as necessary."""
    options = {"track_rtol": 1e-17, "track_atol": 0.0}
    with pytest.warns(OptimizeWarning, match="increased"):
        result = root(cubic, 0.0, jac=cubic_jac, rtol=3e-16, atol=1e-10, **options)
    # The smallest useful tolerance of the points along the curve
    assert_allclose((result.rtol, result.atol), (4 * 2.22e-16, 1e-10), rtol=1e-2)
    with pytest.warns(OptimizeWarning, match="increased"):
        result = root(
            cubic, 0.0, jac=cubic_jac, atol=1e-30, track_rtol=1e-17, track_atol=1e-20
        )
    assert (result.rtol, result.atol) == (1e-10, 1e-20)


@pytest.mark.parametrize(
    ("fun", "jac", "n"), [(cubic, cubic_jac, 1), (brown_f, brown_jac, 5)]
)
def test_rtol_below_the_precision(fun, jac, n):
    """Tolerances that are too small do not prevent the solution."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = root(fun, np.zeros(n), jac=jac, rtol=1e-17, atol=0.0)
    assert result.success
    assert result.rtol >= 2.2e-16


# Length of the steps


class Turning:
    """Corrector of a curve that makes a sharp turn after the first step."""

    def __init__(self):
        self._calls = 0

    def tangent(self, y, previous):
        """Turn, except at the start."""
        self._calls += 1
        angle = 0.8 if self._calls > 1 else 0.0
        return np.array([np.cos(angle), np.sin(angle)])

    def correct_prediction(self, y, yp, z, rtol, atol, rebuild):
        """Accept the prediction."""
        return z

    def distance_to_curve(self):
        """Accept every point."""
        return 0.0

    correct_at_end = None


@pytest.mark.parametrize("min_factor", [0.1, 0.5])
def test_min_factor(min_factor):
    """After a sharp turn, the next step is not much shorter."""
    options: dict[str, Any] = {
        **DEFAULTS,
        "track_rtol": 1e-14,
        "track_atol": 1e-14,
        "min_factor": min_factor,
    }
    settings = _solve._validate_settings(Kind.CURVE, 1, **options)
    tracker = Tracker(Turning(), np.zeros(1), settings)  # pyrefly: ignore[bad-argument-type]
    tracker._take_step()
    assert_allclose(tracker._h / tracker._h_old, min_factor)


def test_min_step():
    """Steps that do not fail are not shorter than the minimum."""
    options = {"track_rtol": 1e-12, "track_atol": 1e-12}
    assert step_lengths(cubic, 0.0, cubic_jac, **options).min() < 0.1
    lengths = step_lengths(cubic, 0.0, cubic_jac, min_step=0.2, **options)
    # The corrected point can be closer than the predicted one
    assert lengths.min() > 0.15


def test_failed_steps_can_be_shorter_than_the_minimum():
    """The step is reduced as much as necessary where the function is not defined."""

    def fun(x):
        return np.where(x > 0.3, np.nan, cubic(x))

    result = root(fun, 0.0, jac=cubic_jac, min_step=0.05)
    assert result.status == Status.NONFINITE
    assert_allclose(result.x, 0.3, atol=1e-6)


def test_max_step_of_large_problems():
    """The default maximum step grows with the number of unknowns."""
    n = 400
    lengths = step_lengths(lambda x: x - 1.0, np.zeros(n), lambda x: np.eye(n))
    assert_allclose(lengths.max(), 2.0, rtol=0.05)


def test_steps_do_not_depend_on_the_number_of_unknowns():
    """If all the unknowns change together, the curve is only longer."""
    steps = []
    for n in (100, 1_000, 10_000, 100_000):
        result = root(
            lambda x: x**3 + x - 10,
            np.zeros(n),
            jac=lambda x: sp.diags_array(3 * x**2 + 1),
        )
        assert result.success
        assert_allclose(result.x, 2.0, rtol=1e-9)
        steps.append(result.nit)
    assert max(steps) <= min(steps) + 2


@pytest.mark.parametrize("n", [1, 100, 10_000])
def test_spread(n):
    """Only the unknowns that change make the curve longer."""
    settings = _solve._validate_settings(Kind.CURVE, n, **DEFAULTS)
    tracker = Tracker(Turning(), np.zeros(n), settings)  # pyrefly: ignore[bad-argument-type]
    for moving in {1, n // 4 + 1, n}:
        # The unknowns can also decrease
        for sign in (1, -1):
            size = sign / np.sqrt(moving)
            tracker._yp = np.where(np.arange(n + 1) < moving, size, 0.0)
            assert_allclose(tracker._spread, max(1.0, 0.1 * np.sqrt(moving)))


def test_steps_along_a_straight_line():
    """Without curvature, the steps have a length that depends on the tolerances."""
    lengths = step_lengths(
        lambda x: x - 100, np.zeros(1), lambda x: np.eye(1), max_step=1.0, max_factor=1e3
    )
    assert_allclose(lengths[3:], 1.0, rtol=1e-6)

    # The formula for the ideal length, with the smallest curvature
    max_step, track_tol = 1e3, 1e-14
    lengths = step_lengths(
        lambda x: x - 1e4,
        np.zeros(1),
        lambda x: np.eye(1),
        max_step=max_step,
        track_rtol=track_tol,
        track_atol=track_tol,
    )
    tolerance = track_tol * (1 + lengths[:-1].sum())
    error = max_step * (tolerance / max_step) ** 0.25
    assert_allclose(lengths[-1], np.sqrt(2 * error / (0.01 / max_step)), rtol=0.02)


def test_curve_is_lost_at_once():
    """The solve ends at the first point with a negative `lam`."""
    lams = []
    result = track_curve(
        lambda lam, x: lam - x + 2 * x**2,
        0.0,
        jac=lambda lam, x: (1.0, 4 * x - 1.0),
        max_step=0.05,
        callback=lambda step: lams.append(step.lam),
    )
    assert result.status == Status.LOST_CURVE
    assert all(lam >= 0 for lam in lams[:-1])
    assert lams[-1] < 0


def test_rank_loss_ends_the_solve():
    """A smaller step is not tried if the Jacobian is singular everywhere."""
    result = track_curve(
        lambda lam, x: x, 0.0, jac=lambda lam, x: (1.0, 1.0) if lam == 0 else (0.0, 0.0)
    )
    assert result.status == Status.RANK_LOSS
    assert result.nfev <= 10


def test_callback_can_modify_the_point():
    """The callback gets copies."""

    def callback(step):
        step.x[:] = np.nan

    expected = root(cubic, 0.0, jac=cubic_jac)
    result = root(cubic, 0.0, jac=cubic_jac, callback=callback)
    assert_array_equal(result.x, expected.x)


def test_x0_can_change_during_the_solve():
    """The starting point is copied before the function is called."""
    x0 = np.zeros(2)

    def fun(x):
        x0[:] = 5.0
        return x**3 + x - 3

    result = root(fun, x0)
    expected = root(lambda x: x**3 + x - 3, np.zeros(2))
    assert_array_equal(result.x, expected.x)


# Range of `lam`


@pytest.mark.parametrize("scale", [1.0, 25.0])
def test_map_is_not_evaluated_far_from_the_interval(scale):
    """`lam` stays between -1 and 2, also in the iterations of the corrector."""
    lams = []

    def rho(lam, x):
        lams.append(lam)
        return x - scale * (20 + 0.8 * np.tanh(20 * (lam - 0.5)))

    result = track_curve(rho, scale * 19.2, x_scale=1.0)
    assert result.success
    assert min(lams) >= -1
    assert max(lams) <= 2


def test_long_steps_are_not_spent_on_lam():
    """Large unknowns do not make the steps in `lam` longer."""
    lams = [0.0]
    result = track_curve(
        lambda lam, x: x - 1e4 - lam, 1e4, callback=lambda step: lams.append(step.lam)
    )
    assert result.success
    assert max(np.diff(lams)) <= 1.0 + 1e-9


# Last step


def defined_until_one(rho):
    """Return a map that is NaN for `lam` outside [0, 1]."""

    def limited(lam, x):
        return rho(lam, x) if 0 <= lam <= 1 else np.full_like(x, np.nan)

    return limited


LIMITED_MAPS = {
    "line": (lambda lam, x: x - lam, 0.0, 1.0),
    "decreasing": (lambda lam, x: x + 0.3 * lam, 0.0, -0.3),
    "cubic": (lambda lam, x: x**3 + x - 10 * lam, 0.0, 2.0),
    "fraction": (lambda lam, x: x - (1 + 2 * lam) / (1 + lam), 1.0, 1.5),
    "steep": (lambda lam, x: x - np.exp(8 * (lam - 1)), np.exp(-8), 1.0),
}


@pytest.mark.parametrize("sparsity", [None, np.eye(1)], ids=["dense", "sparse"])
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("name", LIMITED_MAPS)
def test_map_that_is_not_defined_beyond_one(name, method, sparsity):
    """The map is not needed beyond `lam = 1`."""
    rho, x0, expected = LIMITED_MAPS[name]
    if method != "cs":
        rho = defined_until_one(rho)
    result = track_curve(rho, x0, jac=method, jac_sparsity=sparsity)
    assert result.success
    assert_allclose(result.x, expected, rtol=1e-9)
    assert result.nit < 25


@pytest.mark.parametrize("sparse", [False, True])
def test_limited_map_with_its_jacobian(sparse):
    """The Jacobian is not evaluated beyond `lam = 1` either."""

    def jac(lam, x):
        assert lam <= 1
        drho_dx = np.diag(3 * x**2 + 1)
        return np.full(2, -10.0), sp.csc_array(drho_dx) if sparse else drho_dx

    rho = defined_until_one(lambda lam, x: x**3 + x - 10 * lam)
    result = track_curve(rho, np.zeros(2), jac=jac)
    assert result.success
    assert_allclose(result.x, 2.0, rtol=1e-9)


@pytest.mark.parametrize("solve", [root, track_curve])
def test_last_point_of_the_callback(solve):
    """The last step ends exactly at the solution."""
    steps: list[Any] = []

    def fun(*args):
        return args[-1] ** 3 + args[-1] - (10 * args[0] if len(args) == 2 else 10)

    result = solve(fun, 0.0, callback=steps.append)
    assert result.success
    assert (steps[-1].lam, steps[-1].x) == (1.0, result.x)
    assert steps[-1].arc_length == result.arc_length
    assert all(step.lam < 1 for step in steps[:-1])


# The error can be underestimated by these factors, because finite differences do not see
# details that are smaller than their step
UNDERESTIMATED = {"2-point": 40.0, "3-point": 5.0, "cs": 1.5}


@pytest.mark.filterwarnings("ignore:The requested tolerances")
@pytest.mark.parametrize("sparsity", [None, np.eye(1)], ids=["dense", "sparse"])
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("order", [3, 5])
@pytest.mark.parametrize("solution", [0.0, 2.0])
def test_error_at_a_multiple_root(solution, order, method, sparsity):
    """The tolerances in the result are realistic if the Jacobian is singular."""
    for x0 in (-1.3, -0.4, 0.6, 1.7, 3.1):
        result = root(
            lambda x: (x - solution) ** order, x0, jac=method, jac_sparsity=sparsity
        )
        assert result.success
        error = abs(result.x[0] - solution)
        claimed = result.rtol * abs(result.x[0]) + result.atol
        assert error <= UNDERESTIMATED[method] * claimed
