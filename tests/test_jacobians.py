"""Tests of the approximation of dense Jacobians."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp
from numpy.testing import assert_allclose, assert_array_equal
from problems import PROBLEMS, assert_same_path, brown_f, brown_jac, solve_and_record

import homotopylib
from homotopylib import fixed_point, root, track_curve
from homotopylib._numdiff import METHODS, Sparsity, approximate_jacobian
from homotopylib._numerics import EPS

REFERENCE = json.loads((Path(__file__).parent / "reference" / "hompack.json").read_text())
DENSE = [problem for problem in PROBLEMS.values() if problem.sparsity is None]

ACCURACY = {"2-point": 1e-6, "3-point": 1e-8, "cs": 1e-14}
"""Relative accuracy that can be expected from each method."""

EVALUATIONS = {"2-point": 1, "3-point": 2, "cs": 1}
"""Number of evaluations per variable."""


def roundoff(problem) -> float:
    """Relative difference in the number of steps that roundoff can explain.

    The curve of `watson_10` is long and winding. With finite differences, hompack
    itself takes 273 or 275 steps if the starting point changes by 1e-16, and its arc
    length changes by 1e-4. The numbers are exact for the other problems, and for all of
    them with the analytical Jacobian.
    """
    return 0.01 if problem.name == "watson_10" else 0.0


def solve(problem, jac, **kwargs):
    """Solve a test problem."""
    solver = (
        track_curve if problem.kind == "curve" else getattr(homotopylib, problem.kind)
    )
    return solver(problem.fun, problem.x0, jac=jac, **problem.tolerances, **kwargs)


@pytest.mark.parametrize("problem", DENSE, ids=lambda problem: problem.name)
def test_same_path_as_hompack(problem):
    """With forward differences, the steps are those of the Fortran library."""
    reference = REFERENCE["problems"][problem.name]["2-point"]
    result, last = solve_and_record(solve, problem, None)
    assert result.success
    if roundoff(problem):
        assert_allclose(result.nit, reference["nit"], rtol=roundoff(problem))
        assert_allclose(result.nfev, reference["nfev"], rtol=2 * roundoff(problem))
        assert_allclose(result.arc_length, reference["arc_length"], rtol=1e-3)
    else:
        group = problem.x0.size + 1
        assert_same_path(result, last, reference, group=group, arc_rtol=1e-6)
    assert_allclose(result.x, reference["x"], rtol=1e-8)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("problem", DENSE, ids=lambda problem: problem.name)
def test_same_steps_as_analytical(problem, method):
    """Every approximation takes the steps of the analytical Jacobian."""
    expected = solve(problem, problem.jac)
    result = solve(problem, method)
    assert result.success
    assert_allclose(result.nit, expected.nit, rtol=roundoff(problem))
    assert_allclose(result.x, expected.x, rtol=1e-8)
    if method == "cs" and roundoff(problem) == 0:
        variables = problem.x0.size + (problem.kind == "curve")
        assert result.nfev == expected.nfev + variables * expected.njev


@pytest.mark.parametrize("method", METHODS)
def test_accuracy(method):
    """The error of each method is the expected one, and the point is not modified."""

    def fun(x):
        a, b, c = x
        return np.array([a**2 * c, np.exp(b) - c, np.sin(a) * b, c])

    x = np.array([0.7, -1.3, 10.0])
    expected = [
        [2 * x[0] * x[2], 0.0, x[0] ** 2],
        [0.0, np.exp(x[1]), -1.0],
        [np.cos(x[0]) * x[1], np.sin(x[0]), 0.0],
        [0.0, 0.0, 1.0],
    ]
    kept = x.copy()
    jac = approximate_jacobian(fun, x, fun(x), method)
    assert_allclose(jac, expected, rtol=ACCURACY[method], atol=ACCURACY[method])
    assert_array_equal(x, kept)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("lam", [0.0, 1e-7, 0.5, 1 - 1e-7, 1.0, 1.05])
def test_homotopy_parameter_stays_in_the_interval(method, lam):
    """The map is not evaluated outside the interval, or farther from it."""
    lams = []

    def fun(y):
        lams.append(y[0].real)
        return np.array([np.exp(2 * y[0]) * y[1]])

    y = np.array([lam, 3.0])
    f0 = fun(y)
    lams.clear()
    jac = approximate_jacobian(fun, y, f0, method, unit_interval=True)
    expected = np.exp(2 * lam) * np.array([[6.0, 1.0]])
    assert_allclose(jac, expected, rtol=10 * ACCURACY[method])
    assert min(lams) >= 0
    assert max(lams) <= max(lam, 1.0)
    assert len(lams) == 2 * EVALUATIONS[method]


@pytest.mark.parametrize("method", METHODS)
def test_reused_arrays(method):
    """Functions can keep or modify `x`, and reuse the array that they return."""
    out: dict[type, Any] = {float: np.empty(5), complex: np.empty(5, dtype=complex)}

    def fun(x):
        value = out[complex if np.iscomplexobj(x) else float]
        value[:] = brown_f(x)
        x[:] = np.nan
        return value

    expected = root(brown_f, np.zeros(5), jac=method)
    result = root(fun, np.zeros(5), jac=method)
    assert_array_equal(result.x, expected.x)
    assert result.nfev == expected.nfev


@pytest.mark.parametrize("method", METHODS)
def test_evaluation_counts(method):
    """`nfev` is the number of calls, and `njev` is zero."""
    calls = []

    def fun(x):
        calls.append(1)
        return brown_f(x)

    result = root(fun, np.zeros(5), jac=method)
    assert (result.nfev, result.njev) == (len(calls), 0)


def test_default_method():
    """Forward differences are used by default."""
    default = root(brown_f, np.zeros(5))
    result = root(brown_f, np.zeros(5), jac="2-point")
    assert_array_equal(default.x, result.x)
    assert default.nfev == result.nfev


@pytest.mark.parametrize("fun", [lambda x: x.real, np.abs, lambda x: 1.0])
def test_complex_step_needs_complex_values(fun):
    """A function that discards the imaginary part is rejected, instead of misused."""
    with pytest.raises(TypeError, match="complex"):
        root(fun, 0.5, jac="cs")


def test_complex_step_checks_the_shape():
    """The shape of complex values is checked too."""
    with pytest.raises(ValueError, match="shape"):
        root(lambda x: x if x.dtype == float else np.append(x, x), 0.5, jac="cs")


@pytest.mark.parametrize("method", METHODS)
def test_nonfinite_differences(method):
    """The solve ends if the function is not finite next to the starting point."""

    def fun(x):
        return x + 1.0 if x == 0.0 else x * np.nan

    result = root(fun, 0.0, jac=method)
    assert (result.status, result.nit) == (-5, 0)


@pytest.mark.parametrize("method", METHODS)
def test_exceptions_are_propagated(method):
    """Exceptions raised during the approximation are not changed."""
    calls = []

    def fun(x):
        calls.append(1)
        if len(calls) == 2:
            raise ValueError("mine")
        return x - 1.0

    with pytest.raises(ValueError, match="mine"):
        root(fun, 0.0, jac=method)
    assert len(calls) == 2


def test_representable_step():
    """The steps of the variables are exact."""
    points = []

    def fun(x):
        points.append(x.copy())
        return x.copy()

    x = np.array([np.pi, 1e5 / 3])
    jac = approximate_jacobian(fun, x, x, "2-point")
    assert_array_equal(jac, np.eye(2))
    assert_allclose(points[0][0] - x[0], np.sqrt(EPS) * np.pi, rtol=1e-6)


def test_analytical_jacobian_is_used():
    """A callable `jac` replaces the approximation."""
    result = root(brown_f, np.zeros(5), jac=brown_jac)
    assert result.njev > 0


@pytest.mark.parametrize("format", ["dia", "csc", "coo"])
def test_stored_zeros_of_a_pattern(format):
    """All the elements that a sparse pattern stores count, in every format."""
    n = 6

    def fun(x):
        product = x[1:] * x[:-1]
        return 2 * x - 3 + np.append(0, product) + np.append(product, 0)

    # The products have no derivatives at zero
    diagonals = [np.zeros(n - 1), np.full(n, 2.0), np.zeros(n - 1)]
    pattern = sp.diags_array(diagonals, offsets=[-1, 0, 1])
    if format != "dia":
        i, j = np.nonzero(np.abs(np.subtract.outer(np.arange(n), np.arange(n))) <= 1)
        coo = sp.coo_array((pattern.toarray()[i, j], (i, j)), shape=(n, n))
        pattern = coo.asformat(format)
    sparsity = Sparsity(pattern, n)
    assert sparsity.indices.size == 3 * n - 2
    result = root(fun, np.zeros(n), jac_sparsity=pattern)
    assert result.success


@pytest.mark.parametrize("offsets", [[-2], [3], [-1, 0, 2]])
def test_pattern_of_diagonals(offsets):
    """The elements are those of the matrix."""
    n = 5
    pattern = sp.dia_array((np.ones((len(offsets), n)), offsets), shape=(n, n))
    sparsity = Sparsity(pattern, n)
    matrix = np.zeros((n, n))
    matrix[sparsity.indices, sparsity.columns] = 1
    assert_array_equal(matrix, pattern.toarray())


def test_pattern_is_not_modified():
    """Sorting the pattern does not change the array of the user."""
    pattern = sp.csc_array((np.ones(3), [1, 0, 1], [0, 2, 3]), shape=(2, 2))
    Sparsity(pattern, 2)
    assert_array_equal(pattern.indices, [1, 0, 1])


def test_three_point_accuracy():
    """The step of central differences balances both kinds of error."""

    def fun(x):
        return np.array([np.exp(x[0]), np.sin(x[1])])

    x = np.array([0.7, 0.4])
    jac = approximate_jacobian(fun, x, fun(x), "3-point")
    assert_allclose(np.diag(jac), [np.exp(0.7), np.cos(0.4)], rtol=5e-10)


def test_lam_is_not_negative():
    """Central differences at the start of a dense curve are one-sided."""
    lams = []

    def rho(lam, x):
        lams.append(lam)
        return x - np.exp(lam) + 1

    assert track_curve(rho, 0.0, jac="3-point").success
    assert min(lams) >= 0


def test_pattern_with_long_diagonals():
    """The format allows elements to the right of the last column."""
    pattern = sp.dia_array((np.zeros((2, 7)), [0, 1]), shape=(5, 5))
    assert Sparsity(pattern, 5).indices.size == 5 + 4


# Precision of the function


@pytest.mark.parametrize(("method", "power"), [("2-point", 1 / 2), ("3-point", 1 / 3)])
def test_steps_from_the_precision(method, power):
    """The relative step is the expected power of the precision."""
    points = []

    def fun(x):
        points.append(x[0])
        return x.copy()

    x = np.array([5.0])
    approximate_jacobian(fun, x, x, method, fun_eps=1e-6)
    assert_allclose(np.abs(np.array(points) - 5.0), 5.0 * 1e-6**power, rtol=1e-12)


NOISE = 1e-4


def noisy(fun, seed):
    """Add noise to a function, whose terms have a size of about 10."""
    rng = np.random.default_rng(seed)

    def noisy_fun(*args):
        value = fun(*args)
        return value + NOISE * rng.uniform(-1, 1, value.shape)

    return noisy_fun


NOISY_PROBLEMS = {
    # The solution is [2, 3]
    "root": (root, lambda x: x**3 + x - [10, 30]),
    "fixed_point": (fixed_point, lambda x: x - (x**3 + x - [10, 30])),
    "curve": (track_curve, lambda lam, x: x**3 + x - lam * np.array([10, 30])),
}


@pytest.mark.parametrize("fun_eps", [1e-6, 1e-5, 1e-4])
@pytest.mark.parametrize("sparsity", [None, np.eye(2)], ids=["dense", "sparse"])
@pytest.mark.parametrize("method", ["2-point", "3-point"])
@pytest.mark.parametrize("name", NOISY_PROBLEMS)
def test_noisy_function(name, method, sparsity, fun_eps):
    """Noisy functions are solved if their precision is given, even if roughly."""
    solver, fun = NOISY_PROBLEMS[name]
    for seed in range(10):
        result = solver(
            noisy(fun, seed),
            [0, 0],
            jac=method,
            jac_sparsity=sparsity,
            fun_eps=fun_eps,
            rtol=1e-3,
            atol=1e-3,
        )
        assert result.success
        assert_allclose(result.x, [2, 3], atol=1e-3)


@pytest.mark.parametrize("sparsity", [None, np.eye(5)], ids=["dense", "sparse"])
@pytest.mark.parametrize("method", ["2-point", "3-point"])
def test_default_precision(method, sparsity):
    """By default, the function is as accurate as double precision allows."""

    def fun(x):
        return x**3 + x - np.arange(5)

    default = root(fun, np.zeros(5), jac=method, jac_sparsity=sparsity)
    for fun_eps in (EPS, 1e-16):
        result = root(
            fun, np.zeros(5), jac=method, jac_sparsity=sparsity, fun_eps=fun_eps
        )
        assert_array_equal(default.x, result.x)
        assert default.nfev == result.nfev


@pytest.mark.parametrize("method", ["2-point", "3-point"])
@pytest.mark.parametrize("lam", [0.0, 0.2, 0.5, 0.8, 1.0])
def test_long_steps_stay_in_the_interval(method, lam):
    """The map is not evaluated outside the interval if its precision is low."""
    lams = []

    def fun(y):
        lams.append(y[0])
        return y[:1].copy()

    y = np.array([lam])
    jac = approximate_jacobian(fun, y, y, method, fun_eps=0.9, unit_interval=True)
    assert_allclose(jac, 1.0)
    assert 0 <= min(lams) <= max(lams) <= 1


@pytest.mark.parametrize("fun_eps", [0.0, -1e-3, 1.0, np.inf, np.nan])
def test_invalid_precision(fun_eps):
    """The precision must be between 0 and 1."""
    with pytest.raises(ValueError, match="`fun_eps` must be"):
        root(brown_f, np.zeros(5), fun_eps=fun_eps)


@pytest.mark.parametrize("jac", ["cs", "jax", "autograd", brown_jac])
def test_precision_that_would_be_ignored(jac):
    """The precision is only accepted with finite differences."""
    with pytest.raises(ValueError, match="`fun_eps` requires"):
        root(brown_f, np.zeros(5), jac=jac, fun_eps=1e-6)
