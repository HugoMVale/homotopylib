"""Tests of the Jacobians by automatic differentiation.

They are skipped if the libraries are not installed.
"""

import functools
import importlib
import operator
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp
from numpy.testing import assert_allclose
from problems import PROBLEMS, laplacian
from scipy.optimize import OptimizeWarning

import homotopylib
from homotopylib import root, track_curve
from homotopylib._autodiff import LIBRARIES, differentiate
from homotopylib._homotopy import Kind
from homotopylib._numdiff import Sparsity


@pytest.fixture
def jax() -> Iterator[Any]:
    """JAX, in double precision during the test."""
    module: Any = pytest.importorskip("jax")
    module.config.update("jax_enable_x64", True)
    yield module
    module.config.update("jax_enable_x64", False)


@pytest.fixture(params=LIBRARIES)
def library(request) -> tuple[str, Any]:
    """Name of a library, and its version of NumPy."""
    pytest.importorskip(request.param)
    if request.param == "jax":
        request.getfixturevalue("jax")
    return request.param, importlib.import_module(f"{request.param}.numpy")


def notes(error: BaseException) -> str:
    """Return the notes added to an exception."""
    return "\n".join(getattr(error, "__notes__", []))


# The test problems, written for the array module `xp`


def brown(xp, x):
    """See `problems.brown_f`. The gradient of `prod` is NaN at zero in autograd."""
    first = functools.reduce(operator.mul, x) - 1.0
    rest = x + xp.sum(x) - (len(x) + 1)
    return xp.concatenate((xp.array([first]), rest[1:]))


def watson(xp, x):
    """See `problems.watson_f`."""
    return x - xp.exp(xp.cos(np.arange(1, len(x) + 1) * xp.sum(x)))


def coupled(xp, x):
    """See `problems.coupled_f`. It returns a list."""
    x1, x2, x3, x4, x5, x6, x7, x8 = x
    return [
        x1**3 + 6 * x2 * x3 + 2 * x1 - 1.0,
        6 * x1 * x3 + x2**4 * x5 + 3 * x2 - 1.0,
        6 * x1 * x2 + x3 * x5 + 4 * x3 - 1.0,
        x4**3 * x8 + 2 * x4 - 1.0,
        x2**5 / 5 + x3**2 / 2 + x8 * x5 + 3 * x5 - 1.0,
        x6 * x8 + 4 * x6 - 1.0,
        x7**2 * x8**3 + 2 * x7 - 1.0,
        x4**4 / 4 + x5**2 / 2 + x6**2 / 2 + x7**3 * x8**2 + 3 * x8 - 1.0,
    ]


def winding(xp, x):
    """See `problems._winding`."""
    n = len(x)
    sums = np.eye(n) + np.eye(n, k=1) + np.eye(n, k=-1)
    return x - xp.exp(xp.cos(np.arange(1, n + 1) * (sums @ x)))


def linear_curve(xp, lam, x):
    """Scalar curve `x = 1 + 2*lam`."""
    return x - (1.0 + 2.0 * lam)


def fold(mu):
    """See `problems._fold`."""
    matrix = laplacian(10, 2).toarray()

    def rho(xp, lam, x):
        return matrix @ x - lam * mu / 11**2 * xp.exp(x / (1 + 0.2 * x))

    return rho


def bratu(m, dim):
    """See `problems._bratu`."""
    matrix = laplacian(m, dim).toarray()
    return lambda xp, x: matrix @ x - xp.exp(x) / (m + 1) ** 2


FUNCTIONS: dict[str, Callable] = {
    "brown_2": brown,
    "brown_5": brown,
    "brown_5_defaults": brown,
    "watson_3": watson,
    "watson_10": watson,
    "coupled": coupled,
    "coupled_sparse": coupled,
    "winding_sparse": winding,
    "linear_curve": linear_curve,
    "fold_mu9": fold(9.0),
    "fold_mu12": fold(12.0),
    "bratu_2d": bratu(20, 2),
    "bratu_3d": bratu(8, 3),
}


def test_all_problems_are_covered():
    """The parity tests include every problem."""
    assert FUNCTIONS.keys() == PROBLEMS.keys()


@pytest.mark.parametrize("name", PROBLEMS)
def test_same_steps_as_analytical(library, name):
    """The steps and evaluations are those of the analytical Jacobian."""
    problem: Any = PROBLEMS[name]
    if library[0] == "autograd" and name in ("fold_mu12", "watson_10"):
        pytest.skip("long, and similar to another problem")
    solve = track_curve if problem.kind == "curve" else getattr(homotopylib, problem.kind)
    fun = functools.partial(FUNCTIONS[name], library[1])
    result = solve(
        fun,
        problem.x0,
        jac=library[0],
        jac_sparsity=problem.sparsity,
        **problem.tolerances,
    )
    expected = solve(problem.fun, problem.x0, jac=problem.jac, **problem.tolerances)
    assert result.success
    assert (result.nit, result.nfev, result.njev) == (
        expected.nit,
        expected.nfev,
        expected.njev,
    )
    assert_allclose(result.x, expected.x, rtol=1e-8)


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("name", ["watson_3", "coupled_sparse", "fold_mu9", "bratu_2d"])
def test_derivatives(library, name, sparse):
    """The derivatives are exact, also away from the starting point."""
    problem = PROBLEMS[name]
    is_curve = problem.kind == "curve"
    kind = Kind.CURVE if is_curve else Kind.ROOT
    n = problem.x0.size
    pattern = np.ones((n, n)) if problem.sparsity is None else problem.sparsity
    fun = functools.partial(FUNCTIONS[name], library[1])
    sparsity = Sparsity(pattern, n) if sparse else None
    functions = differentiate(library[0], kind, fun, (), n, sparsity)

    x = np.random.default_rng(0).uniform(0.1, 1.0, n)
    point = (0.3, x) if is_curve else (x,)
    assert_allclose(functions.fun(*point), problem.fun(*point), rtol=1e-13, atol=1e-14)
    jac, expected = functions.jac(*point), problem.jac(*point)
    if is_curve:
        assert_allclose(jac[0], expected[0], rtol=1e-13)
        jac, expected = jac[1], expected[1]
    assert sp.issparse(jac) == sparse
    jac, expected = (m.toarray() if sp.issparse(m) else m for m in (jac, expected))
    assert_allclose(jac, expected, rtol=1e-12, atol=1e-14)


def test_duplicates_in_the_pattern(library):
    """An element that a pattern stores twice counts once."""
    pattern = sp.csc_array((np.ones(3), ([0, 0, 1]), ([0, 2, 3])), shape=(2, 2))
    sparsity = Sparsity(pattern, 2)
    functions = differentiate(library[0], Kind.ROOT, lambda x: x**2, (), 2, sparsity)
    jac = functions.jac(np.array([1.0, 2.0]))
    assert_allclose(jac.toarray(), np.diag([2.0, 4.0]))


@pytest.mark.parametrize("pattern", [None, np.eye(2)])
def test_integers(jax, pattern):
    """The function can return a constant array of integers."""
    sparsity = None if pattern is None else Sparsity(pattern, 2)
    functions = differentiate(
        "jax", Kind.ROOT, lambda x: jax.numpy.array([1, 2]), (), 2, sparsity
    )
    assert_allclose(functions.fun(np.zeros(2)), [1.0, 2.0])
    jac = functions.jac(np.zeros(2))
    assert_allclose(jac if pattern is None else jac.toarray(), np.zeros((2, 2)))


@pytest.mark.parametrize("sparse", [False, True])
def test_scales(library, sparse):
    """The derivatives are scaled as those of the user."""
    units = np.array([1e3, 1e-3])
    equations = np.array([1e-5, 1e5])

    def fun(x):
        u = x / units
        return equations * (u + 0.5 * library[1].sin(u) - 1.0)

    def jac(x):
        return np.diag(equations * (1 + 0.5 * np.cos(x / units)) / units)

    options = {"x_scale": units, "fun_scale": equations}
    expected = root(lambda x: np.asarray(fun(x)), np.zeros(2), jac=jac, **options)
    if sparse:
        options["jac_sparsity"] = np.eye(2)
    result = root(fun, np.zeros(2), jac=library[0], **options)
    assert result.success
    assert result.nit == expected.nit
    assert_allclose(result.x, expected.x, rtol=1e-12)


def test_args(library):
    """Extra arguments of any type are passed on, and are not differentiated."""
    name, xp = library

    def rho(lam, x, a, power, options):
        assert options == {"text": "any"}
        return x + a * x**power - lam * a

    args = (np.array([1.0, 2.0]), 3, {"text": "any"})
    for sparsity in (None, np.eye(2)):
        result = track_curve(rho, np.zeros(2), args, jac=name, jac_sparsity=sparsity)
        assert result.success
        assert_allclose(rho(1.0, result.x, *args), 0.0, atol=1e-9)


def test_scalars_and_constants(library):
    """Scalars, integers and constants are accepted."""
    name, xp = library
    assert_allclose(root(lambda x: x[0] - 3, 0, jac=name).x, 3.0)
    functions = differentiate(name, Kind.ROOT, lambda x: np.array([1, 2]), (), 2, None)
    assert_allclose(functions.fun(np.zeros(2)), [1.0, 2.0])
    assert_allclose(functions.jac(np.zeros(2)), np.zeros((2, 2)))


def test_wrong_shape(library):
    """The shape of the value is checked."""
    name, xp = library
    with pytest.raises(ValueError, match="`fun` must return an array of shape"):
        root(lambda x: xp.concatenate((x, x)), np.zeros(2), jac=name)


def test_exceptions_are_propagated(library):
    """Exceptions raised by the function are not changed."""

    def fail(x):
        raise ValueError("mine")

    with pytest.raises(ValueError, match="mine") as error:
        root(fail, 0.0, jac=library[0])
    assert "To be" not in notes(error.value)


@pytest.mark.parametrize(
    "fun",
    [
        lambda x: np.exp(x) - 2.0,
        lambda x: np.array([x[0], x[1]]),
        lambda x: x if x[0] > 0 else -x,
        lambda x: x * float(x[0]),
        lambda x: sp.eye_array(2, format="csr") @ x,
    ],
    ids=["exp", "array", "if", "float", "sparse"],
)
def test_functions_that_jax_does_not_support(jax, fun):
    """The error tells what the function must use."""
    with pytest.raises(TypeError) as error:
        root(fun, np.zeros(2), jac="jax")
    assert "jax.numpy" in notes(error.value)


def set_element(x):
    """Return a modified copy of `x`."""
    y = np.zeros(2) * x
    y[0] = 1.0
    return y


@pytest.mark.parametrize(
    "fun",
    [
        lambda x: np.array([x[0] - 1.0, x[1]]),
        lambda x: sp.eye_array(2, format="csr") @ x,
        lambda x: x * float(x[0]),
        set_element,
    ],
    ids=["array", "sparse", "float", "set element"],
)
def test_functions_that_autograd_does_not_support(fun):
    """The error tells what the function must use, and zeros are never returned."""
    pytest.importorskip("autograd")
    with pytest.raises((TypeError, ValueError, AttributeError)) as error:
        root(fun, np.zeros(2), jac="autograd")
    assert "autograd.numpy" in notes(error.value)


def test_jax_needs_double_precision():
    """The solve is refused, and the configuration is not changed."""
    jax: Any = pytest.importorskip("jax")
    assert not jax.config.jax_enable_x64
    with pytest.raises(RuntimeError, match="jax_enable_x64"):
        root(lambda x: x - 1.0, 0.0, jac="jax")
    assert not jax.config.jax_enable_x64


def test_jax_function_is_compiled(jax):
    """The Python function only runs to be compiled."""
    calls = []

    def fun(x):
        calls.append(1)
        return x**3 - 8.0

    result = root(fun, 0.0, jac="jax")
    assert result.success
    assert len(calls) == 2 < result.nfev


def test_libraries_through_callables(jax):
    """The functions of the libraries can be passed directly."""

    def fun(x):
        return x**3 - 8.0

    compiled = jax.jit(jax.jacfwd(fun))
    assert_allclose(root(jax.jit(fun), 0.0, jac=compiled).x, 2.0)


@pytest.mark.parametrize("name", LIBRARIES)
def test_missing_library(monkeypatch, name):
    """The error tells which package is missing."""
    monkeypatch.setitem(__import__("sys").modules, name, None)
    with pytest.raises(ImportError) as error:
        root(lambda x: x, 0.0, jac=name)
    assert f"`jac='{name}'` requires" in notes(error.value)


def test_low_precision_warning():
    """A function that returns numbers in single precision causes a warning."""

    def fun(x):
        return (x**3 - 8.0).astype(np.float32)

    with pytest.warns(OptimizeWarning, match="double precision") as record:
        result = root(fun, 0.0, jac=lambda x: np.diag(3 * x**2))
    assert record[0].filename == __file__
    assert_allclose(result.x, 2.0, rtol=1e-6)
