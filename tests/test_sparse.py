"""Tests of the solver with sparse Jacobians."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp
from numpy.testing import assert_allclose, assert_array_equal
from problems import PROBLEMS, laplacian

import homotopylib
from homotopylib import fixed_point, root, track_curve
from homotopylib._homotopy import Homotopy, Kind, Linearization
from homotopylib._numdiff import METHODS, Sparsity
from homotopylib._result import SolveFailure, Status
from homotopylib._sparse import AugmentedPattern, LinearSystem, SparseCorrector

REFERENCE = json.loads((Path(__file__).parent / "reference" / "hompack.json").read_text())
SPARSE = [problem for problem in PROBLEMS.values() if problem.sparsity is not None]

N = 30
MATRIX = laplacian(N, 1)


def fun(x):
    """Nonlinear function with a tridiagonal Jacobian."""
    return x**3 + MATRIX @ x - 1.0


def jac(x):
    """Sparse Jacobian of `fun`."""
    return sp.csr_array(MATRIX + sp.diags_array(3 * x**2))


def solve(problem, **kwargs) -> Any:
    """Solve a test problem."""
    if problem.kind == "curve":
        solver = track_curve
    else:
        solver = getattr(homotopylib, problem.kind)
    return solver(problem.fun, problem.x0, **problem.tolerances, **kwargs)


# Comparison with hompack


@pytest.mark.parametrize("mode", ["analytical", "2-point"])
@pytest.mark.parametrize("problem", SPARSE, ids=lambda problem: problem.name)
def test_same_path_as_hompack(problem, mode):
    """The steps, the evaluations and the curve are those of the Fortran library."""
    reference = REFERENCE["problems"][problem.name][mode]
    if mode == "analytical":
        result = solve(problem, jac=problem.jac)
    else:
        result = solve(problem, jac_sparsity=problem.sparsity)
    assert result.success
    assert (result.nit, result.nfev, result.njev) == (
        reference["nit"],
        reference["nfev"],
        reference["njev"],
    )
    assert_allclose(result.arc_length, reference["arc_length"], rtol=1e-8)
    assert_allclose(np.linalg.norm(result.x), reference["x_norm"], rtol=1e-8)
    assert_allclose(np.max(result.x), reference["x_max"], rtol=1e-8)


@pytest.mark.parametrize("solver", [root, fixed_point])
def test_same_solution_as_dense(solver):
    """The dense and sparse solvers find the same solution."""

    def f(x):
        return fun(x) if solver is root else x - 0.1 * fun(x)

    def dense_jac(x):
        return jac(x).toarray() if solver is root else np.eye(N) - 0.1 * jac(x).toarray()

    dense = solver(f, np.zeros(N), jac=dense_jac)
    sparse = solver(f, np.zeros(N), jac=lambda x: sp.coo_array(dense_jac(x)))
    assert dense.success and sparse.success
    assert_allclose(sparse.x, dense.x, rtol=1e-9)
    assert sparse.njev > dense.njev


# Approximation of the Jacobian


@pytest.mark.parametrize("method", METHODS)
def test_approximated_jacobian(method):
    """Every method takes the steps of the analytical Jacobian, with few evaluations."""
    expected = root(fun, np.zeros(N), jac=jac)
    result = root(fun, np.zeros(N), jac=method, jac_sparsity=MATRIX)
    assert (result.success, result.nit) == (True, expected.nit)
    assert_allclose(result.x, expected.x, rtol=1e-9)
    per_group = 2 if method == "3-point" else 1
    assert result.nfev == expected.nfev + 3 * per_group * expected.njev


@pytest.mark.parametrize("method", METHODS)
def test_approximated_curve_jacobian(method):
    """The derivative with respect to `lam` needs one more difference."""

    def rho(lam, x):
        return x**3 + MATRIX @ x - np.exp(lam) + 1.0

    def rho_jac(lam, x):
        return np.full(N, -np.exp(lam)), jac(x)

    expected = track_curve(rho, np.zeros(N), jac=rho_jac)
    result = track_curve(rho, np.zeros(N), jac=method, jac_sparsity=MATRIX)
    assert (result.success, result.nit) == (True, expected.nit)
    assert_allclose(result.x, expected.x, rtol=1e-9)


def test_groups_of_columns():
    """Columns of a group have no common rows, and every element is in one group."""
    rng = np.random.default_rng(0)
    for density in (0.0, 0.05, 0.3, 1.0):
        pattern = rng.random((40, 40)) < density
        sparsity = Sparsity(sp.csr_array(pattern), 40)
        assert_array_equal(
            np.sort(np.concatenate(sparsity.members)), np.arange(pattern.sum())
        )
        for group in range(sparsity.group.max() + 1):
            assert pattern[:, sparsity.group == group].sum(axis=1).max() <= 1
    assert sparsity.group.max() == 39


def test_pattern_formats():
    """Stored zeros belong to a sparse pattern; in a dense one, only nonzeros do."""
    stored = MATRIX.copy()
    stored.data[:] = 0.0
    expected = root(fun, np.zeros(N), jac_sparsity=MATRIX)
    for pattern in (
        stored,
        sp.coo_matrix(MATRIX),
        MATRIX.toarray(),
        MATRIX.toarray().tolist(),
        MATRIX.toarray() != 0,
    ):
        result = root(fun, np.zeros(N), jac_sparsity=pattern)
        assert_array_equal(result.x, expected.x)
        assert result.nfev == expected.nfev


# What the Jacobian function returns


@pytest.mark.parametrize("form", ["csr", "csc", "coo", "lil", "dia"])
@pytest.mark.parametrize("sparse_type", [sp.csr_array, sp.csr_matrix])
def test_jacobian_formats(form, sparse_type):
    """All formats are accepted."""
    expected = root(fun, np.zeros(N), jac=jac)
    result = root(fun, np.zeros(N), jac=lambda x: sparse_type(jac(x)).asformat(form))
    assert_array_equal(result.x, expected.x)
    assert result.njev == expected.njev


def test_repeated_and_unsorted_elements():
    """Repeated elements are added, and the matrix of the user is not changed."""
    returned = []

    def split(x):
        half = sp.coo_array(jac(x)) / 2
        rows = np.concatenate((half.coords[0], half.coords[0][::-1]))
        columns = np.concatenate((half.coords[1], half.coords[1][::-1]))
        data = np.concatenate((half.data, half.data[::-1]))
        order = np.argsort(columns, kind="stable")
        indptr = np.concatenate(([0], np.cumsum(np.bincount(columns))))
        matrix = sp.csc_array((data[order], rows[order], indptr), shape=(N, N))
        returned.append((matrix, matrix.data.copy(), matrix.indices.copy()))
        return matrix

    expected = root(fun, np.zeros(N), jac=jac)
    result = root(fun, np.zeros(N), jac=split)
    assert_allclose(result.x, expected.x, rtol=1e-12)
    for matrix, data, indices in returned:
        assert_array_equal(matrix.data, data)
        assert_array_equal(matrix.indices, indices)


def test_changing_pattern():
    """The pattern can change, also if the same matrix is reused."""
    matrix = sp.csc_array(np.ones((2, 2)))

    def f(x):
        return np.array([2 * x[0] + 0.1 * x[1] ** 2, 3 * x[1] - 0.1 * x[0] ** 2]) - 1.0

    def reused(x):
        # The nonzeros are (0, 0), (1, 1) and, in turn, (0, 1) or (1, 0) if they are zero
        dense = np.array([[2.0, 0.2 * x[1]], [-0.2 * x[0], 3.0]])
        new = sp.csc_array(dense)
        matrix.indptr = new.indptr
        matrix.indices = new.indices
        matrix.data = new.data
        return matrix

    result = root(f, np.zeros(2), jac=reused)
    assert result.success
    assert_allclose(f(result.x), 0.0, atol=1e-9)


def test_mixed_types():
    """The type of the first Jacobian decides, and the others are converted."""
    calls = []

    def alternate(first_sparse):
        def mixed(x):
            calls.append(1)
            matrix = jac(x)
            return matrix if (len(calls) % 2 == 1) == first_sparse else matrix.toarray()

        return mixed

    for first_sparse in (True, False):
        calls.clear()
        same = jac if first_sparse else (lambda x: jac(x).toarray())
        expected = root(fun, np.zeros(N), jac=same)
        result = root(fun, np.zeros(N), jac=alternate(first_sparse))
        assert_allclose(result.x, expected.x, rtol=1e-12)
        assert result.njev == expected.njev


def test_evaluation_counts():
    """The Jacobian that is evaluated in advance is used and counted once."""
    points = []

    def counted(x):
        points.append(x)
        return jac(x)

    result = root(fun, np.zeros(N), jac=counted)
    assert result.njev == len(points)
    assert_array_equal(points[0], np.zeros(N))
    assert np.any(points[1] != 0)


def test_empty_pattern():
    """The Jacobian of the function can be zero."""
    target = np.array([1.0, 2.0])
    choices: list[dict[str, Any]] = [
        {"jac": lambda x: sp.csr_array((2, 2))},
        {"jac_sparsity": sp.csr_array((2, 2))},
    ]
    for kwargs in choices:
        result = fixed_point(lambda x: target.copy(), np.zeros(2), **kwargs)
        assert_allclose(result.x, target)


def test_single_unknown():
    """A sparse Jacobian can have a single element."""
    result = root(lambda x: x**3 - 8, 0.0, jac_sparsity=1)
    assert_allclose(result.x, 2.0)


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"jac_sparsity": np.eye(2)}, ValueError, "`jac_sparsity` must have shape"),
        ({"jac": lambda x: sp.csr_array(np.eye(2))}, ValueError, "`jac` must return"),
        ({"jac": lambda x: jac(x) * 1j}, TypeError, "`jac` must return real"),
    ],
)
def test_invalid_arguments(kwargs, error, match):
    """Invalid patterns and Jacobians are rejected."""
    with pytest.raises(error, match=match):
        root(fun, np.zeros(N), **kwargs)


# Failures


def test_nonfinite_jacobian():
    """A NaN in a sparse Jacobian is reported."""
    result = root(fun, np.zeros(N), jac=lambda x: jac(x) * np.nan)
    assert (result.status, result.nit) == (-5, 0)


@pytest.mark.parametrize("value", [0.0, 1e-300])
def test_rank_loss_at_start(value):
    """Dependent equations, or an equation of zeros, are a loss of rank."""
    zero = track_curve(
        lambda lam, x: x - lam,
        np.zeros(2),
        jac=lambda lam, x: (np.zeros(2), sp.csr_array([[1.0, 0.0], [0.0, 0.0]])),
    )
    assert (zero.status, zero.nit) == (-3, 0)
    dependent = track_curve(
        lambda lam, x: x - lam,
        np.zeros(2),
        jac=lambda lam, x: (
            np.array([-1.0, -1.0]),
            sp.csr_array([[1.0, 2.0], [1.0, 2.0 + value]]),
        ),
    )
    assert (dependent.status, dependent.nit) == (-3, 0)


def test_rank_loss_along_the_curve():
    """Dependent equations are detected, as in the Fortran tests of hompack."""

    def dependent_jac(lam, x):
        if lam > 0.05:
            return np.array([-1.0, -1.0]), sp.csr_array([[1.0, 0.0], [1.0, 0.0]])
        return np.array([-1.0, 0.0]), sp.csr_array(np.eye(2))

    result = track_curve(
        lambda lam, x: np.array([x[0] - lam, x[1]]), np.zeros(2), jac=dependent_jac
    )
    assert result.status == -3
    assert_allclose(result.lam, 0.05, atol=1e-6)


def test_tangent_orthogonal_to_the_previous_one():
    """The tangent is found even if the curve turns by 90 degrees."""

    def rho_jac(lam, x):
        return np.array([1.0, 0.0]), sp.csr_array([[0.0, 0.0], [-1.0, 1.0]])

    homotopy = Homotopy(Kind.CURVE, lambda lam, x: x, rho_jac, np.zeros(2))
    corrector = SparseCorrector(homotopy)
    yp = corrector.tangent(np.zeros(3), np.array([1.0, 0.0, 0.0]))
    assert_allclose(
        yp * np.sign(yp[1]), np.array([0.0, 1.0, 1.0]) / np.sqrt(2), atol=1e-15
    )


def test_linear_failure_is_avoidable(monkeypatch):
    """The step size is reduced if a linear system cannot be solved."""
    calls = []
    original = LinearSystem.solve

    def solve_or_fail(self, b):
        calls.append(1)
        if always or len(calls) == 3:
            raise SolveFailure(Status.LINEAR_FAILED)
        return original(self, b)

    monkeypatch.setattr(LinearSystem, "solve", solve_or_fail)
    always = False
    assert root(fun, np.zeros(N), jac=jac).success
    always = True
    result = root(fun, np.zeros(N), jac=jac)
    assert (result.success, result.status) == (False, -7)
    assert "linear system" in result.message


# Linear algebra


def test_augmented_matrix():
    """The permuted matrix is the Jacobian with a row and a column added."""
    rng = np.random.default_rng(1)
    n = 25
    dense = rng.normal(size=(n, n)) * (rng.random((n, n)) < 0.1)
    matrix = sp.csc_array(dense)
    drho_dlam, last_row = rng.normal(size=n), rng.normal(size=n + 1)
    pattern = AugmentedPattern(matrix)
    result, size = pattern.assemble(Linearization(drho_dlam, matrix, -0.5, 1.0), last_row)

    full = np.zeros((n + 1, n + 1))
    full[:n, :n] = np.eye(n) - 0.5 * dense
    full[:n, n] = drho_dlam
    full[n] = np.append(last_row[1:], last_row[0]) * size
    order = np.append(pattern.order, n)
    assert_allclose(result.toarray(), full[np.ix_(order, order)])
    assert size == np.abs(full[:n]).max()
    assert pattern.matches(matrix)
    assert not pattern.matches(sp.csc_array(np.eye(n)))


def test_order_reduces_the_fill_in():
    """The factors of a large problem in two dimensions stay sparse."""
    matrix = sp.csc_array(laplacian(40, 2))
    pattern = AugmentedPattern(matrix)
    n = matrix.shape[0]
    augmented, _ = pattern.assemble(
        Linearization(np.ones(n), matrix, 1.0, 0.0), np.ones(n + 1)
    )
    assert LinearSystem(augmented)._lu.nnz < 60 * n


def test_linear_system_scaling():
    """Neither the scale of the equations nor that of the unknowns matters."""
    rng = np.random.default_rng(2)
    dense = rng.normal(size=(20, 20)) + 5 * np.eye(20)
    x = rng.normal(size=20)
    for exponent in (0, 5, 100):
        rows = 10.0 ** rng.integers(-exponent, exponent + 1, size=20)
        columns = 10.0 ** rng.integers(-exponent, exponent + 1, size=20)
        matrix = rows[:, None] * dense * columns
        solution = LinearSystem(sp.csc_array(matrix)).solve(matrix @ (x / columns))
        assert_allclose(solution * columns, x, rtol=1e-10)


@pytest.mark.parametrize("epsilon", [0.0, 1e-17, 1e-15])
def test_singular_matrix(epsilon):
    """A matrix that is singular to working precision is detected."""
    matrix = np.random.default_rng(3).normal(size=(6, 6))
    matrix[5] = matrix[4] + matrix[3]
    matrix[5, 0] += epsilon
    with pytest.raises(SolveFailure) as failure:
        LinearSystem(sp.csc_array(matrix))
    assert failure.value.status is Status.RANK_LOSS


@pytest.mark.parametrize(("n", "full_pivoting"), [(8, False), (30, True)])
def test_growth_of_the_factors(n, full_pivoting):
    """If diagonal pivots are poor, refinement or else full pivoting gives accuracy."""
    # The elements of the last column grow 500 times at every step, but the matrix is well
    # conditioned
    matrix = 2e-3 * np.eye(n) + np.eye(n, k=-1)
    matrix[:, -1] = 1.0
    assert np.linalg.cond(matrix) < 100 * n
    x = np.random.default_rng(4).normal(size=n)
    system = LinearSystem(sp.csc_array(matrix))
    solution = system.solve(matrix @ x)
    assert system._full_pivoting == full_pivoting
    assert_allclose(solution, x, rtol=1e-10)


def test_inaccurate_solution_is_rejected(monkeypatch):
    """A solution with a large backward error is a failure."""
    system = LinearSystem(sp.csc_array(np.eye(3) + 0.1))
    monkeypatch.setattr(system, "_refine", lambda b: (b, 1e-3))
    with pytest.raises(SolveFailure) as failure:
        system.solve(np.ones(3))
    assert failure.value.status is Status.LINEAR_FAILED
    assert system._full_pivoting
