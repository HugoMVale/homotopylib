"""Tests of the solver with sparse Jacobians."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp
from numpy.testing import assert_allclose, assert_array_equal
from problems import (
    PROBLEMS,
    assert_same_path,
    hompack_max_step,
    laplacian,
    solve_and_record,
)
from scipy.sparse.linalg import gmres, spilu, splu

import homotopylib
from homotopylib import fixed_point, root, track_curve
from homotopylib._dense import DenseCorrector
from homotopylib._homotopy import Homotopy, Kind, Linearization
from homotopylib._numdiff import METHODS, Sparsity
from homotopylib._numerics import EPS
from homotopylib._result import SolveFailure, Status
from homotopylib._sparse import (
    AugmentedPattern,
    DirectSolver,
    IterativeSolver,
    LinearSystem,
    SparseCorrector,
    bandwidth_order,
    minimum_degree_order,
)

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
    """The steps and the curve are those of the Fortran library."""
    reference = REFERENCE["problems"][problem.name][mode]
    max_step = hompack_max_step(problem)
    if mode == "analytical":
        options = {"jac": problem.jac}
    else:
        options = {"jac_sparsity": problem.sparsity}
    result, last = solve_and_record(solve, problem, max_step=max_step, **options)
    assert result.success
    if mode == "analytical":
        assert_same_path(result, last, reference)
    else:
        # No problem has more than 11 groups of columns
        assert_same_path(result, last, reference, group=12, arc_rtol=1e-6)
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
    corrector = SparseCorrector(homotopy, DirectSolver())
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
    pattern = AugmentedPattern(matrix, minimum_degree_order)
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
    pattern = AugmentedPattern(matrix, minimum_degree_order)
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


@pytest.mark.parametrize("size", [1e-6, 1.0, 1e6])
@pytest.mark.parametrize("terms", [2, 30])
@pytest.mark.parametrize("position", ["first", "last"])
def test_error_of_an_equation_with_negligible_terms(position, terms, size):
    """The error is then relative to the size of the solution, and not to the terms.

    It does not depend on the scale of the equation, which is different for the last one,
    nor on its number of terms.
    """
    n = 60
    zeros = np.arange(terms) if position == "first" else np.arange(n - terms, n)
    equation = 0 if position == "first" else n - 1
    dense = np.eye(n)
    dense[equation, zeros] = 1.0
    system = LinearSystem(sp.csc_array(dense))

    # These unknowns should be zero, but have small errors
    x = np.full(n, size)
    x[zeros] = 1e-3 * n * EPS * size
    b = x.copy()
    b[equation] = 0.0
    assert_allclose(system._residual(b / system._row_size, x)[1], 1e-3)


def test_solutions_that_are_zero_in_part():
    """Accurate solutions are accepted, even if some equations only have roundoff."""
    n, zeros = 60, 30
    for seed in range(300):
        rng = np.random.default_rng(seed)
        matrix = np.diag(rng.uniform(1, 3, n))
        matrix += rng.normal(size=(n, n)) * (rng.random((n, n)) < 0.1)
        # The first equations only have unknowns that are zero
        matrix[:zeros, zeros:] = 0
        matrix[0, :zeros] = rng.normal(size=zeros)
        x = np.append(np.zeros(zeros), rng.normal(size=n - zeros))
        order = rng.permutation(n)
        matrix, x = matrix[np.ix_(order, order)], x[order]
        solution = LinearSystem(sp.csc_array(matrix)).solve(matrix @ x)
        assert_allclose(solution, x, atol=1e-9)


def test_inaccurate_solution_is_rejected(monkeypatch):
    """A solution with a large backward error is a failure."""
    system = LinearSystem(sp.csc_array(np.eye(3) + 0.1))
    monkeypatch.setattr(system, "_refine", lambda b: (b, 1e-3))
    with pytest.raises(SolveFailure) as failure:
        system.solve(np.ones(3))
    assert failure.value.status is Status.LINEAR_FAILED
    assert system._full_pivoting


@pytest.fixture
def fill(monkeypatch):
    """List with the fill-in of every complete factorization."""
    ratios = []

    def record(matrix, **kwargs):
        factors = splu(matrix, **kwargs)
        ratios.append(factors.nnz / matrix.nnz)
        return factors

    monkeypatch.setattr("homotopylib._sparse.splu", record)
    return ratios


def test_no_fill_in_from_the_added_row(fill):
    """The factors of a problem in one dimension are sparse."""
    n = 5000
    matrix = laplacian(n, 1) * (n + 1.0) ** 2

    def fun(x):
        return matrix @ x - 3 * np.exp(x)

    result = root(fun, np.zeros(n), jac=lambda x: matrix - sp.diags_array(3 * np.exp(x)))
    assert result.success
    assert max(fill) < 3


def test_no_fill_in_if_rank_is_lost(fill):
    """The factorization with full pivoting is sparse too."""
    n = 10000
    ends = np.zeros(n)
    ends[[0, -1]] = 1
    # The sum of each row is zero
    matrix = sp.csc_array(laplacian(n, 1) - sp.diags_array(ends))
    b = np.sin(np.arange(n))
    b -= b.mean()
    result = track_curve(
        lambda lam, x: matrix @ x - lam * b, np.zeros(n), jac=lambda lam, x: (-b, matrix)
    )
    assert result.status == Status.RANK_LOSS
    assert max(fill) < 3


# Iterative linear solver


@pytest.mark.parametrize("problem", SPARSE, ids=lambda problem: problem.name)
def test_iterative_solver(problem):
    """The path is that of hompack with GMRES, and the solution that of `'direct'`."""
    reference = REFERENCE["problems"][problem.name]["iterative"]
    max_step = hompack_max_step(problem)
    result, last = solve_and_record(
        solve, problem, jac=problem.jac, linear_solver="iterative", max_step=max_step
    )
    assert result.success
    # Systems that are not solved accurately can need one more iteration
    spare = 1 + reference["njev"] // 100
    assert_same_path(result, last, reference, spare=spare)
    expected = solve(problem, jac=problem.jac)
    assert_allclose(result.x, expected.x, rtol=1e-8, atol=1e-9)


@pytest.mark.parametrize("method", METHODS)
def test_iterative_solver_with_approximated_jacobian(method):
    """The iterative solver works with every source of the Jacobian."""
    expected = root(fun, np.zeros(N), jac=jac)
    result = root(
        fun, np.zeros(N), jac=method, jac_sparsity=MATRIX, linear_solver="iterative"
    )
    assert result.success
    assert_allclose(result.x, expected.x, rtol=1e-8)


def test_iterative_solver_in_three_dimensions():
    """A larger problem takes the steps of the direct solver."""
    matrix = laplacian(12, 3)
    n = matrix.shape[0]

    def f(x):
        return matrix @ x - np.exp(x) / 13**2

    def f_jac(x):
        return matrix - sp.diags_array(np.exp(x) / 13**2)

    direct = root(f, np.zeros(n), jac=f_jac)
    iterative = root(f, np.zeros(n), jac=f_jac, linear_solver="iterative")
    assert iterative.success
    assert abs(iterative.nit - direct.nit) <= 1
    assert_allclose(iterative.x, direct.x, atol=1e-9)


def test_invalid_linear_solver():
    """Unknown names, and iterative solvers of dense problems, are rejected."""
    name: Any = "gmres"
    with pytest.raises(ValueError, match="`linear_solver` must be one of"):
        root(fun, np.zeros(N), jac_sparsity=MATRIX, linear_solver=name)
    with pytest.raises(ValueError, match="requires a sparse Jacobian"):
        root(fun, np.zeros(N), linear_solver="iterative")


@pytest.mark.parametrize(
    ("linear_solver", "options", "error", "match"),
    [
        ("direct", {"drop_tol": 0.1}, ValueError, "has no options"),
        ("iterative", {"tol": 0.1}, ValueError, r"Unknown options .*\['tol'\]"),
        ("iterative", [("drop_tol", 0.1)], TypeError, "must be a dictionary"),
        ("iterative", {"drop_tol": -0.1}, ValueError, "`drop_tol`"),
        ("iterative", {"drop_tol": np.nan}, ValueError, "`drop_tol`"),
        ("iterative", {"fill_factor": 0.5}, ValueError, "`fill_factor`"),
        ("iterative", {"fill_factor": np.inf}, ValueError, "`fill_factor`"),
        ("iterative", {"restart": 0}, ValueError, "`restart`"),
        ("iterative", {"restart": 1.5}, TypeError, "integer"),
    ],
)
def test_invalid_linear_solver_options(linear_solver, options, error, match):
    """Options are checked before the functions of the user are called."""

    def not_called(x):
        raise AssertionError

    with pytest.raises(error, match=match):
        root(
            not_called,
            np.zeros(N),
            jac=not_called,
            linear_solver=linear_solver,
            linear_solver_options=options,
        )


def test_linear_solver_options(monkeypatch):
    """The options reach the functions of SciPy, and the solution is the same."""
    used = []

    def record(function, names):
        def wrapper(*args, **kwargs):
            used.append({name: kwargs[name] for name in names})
            return function(*args, **kwargs)

        return wrapper

    module = "homotopylib._sparse"
    monkeypatch.setattr(f"{module}.spilu", record(spilu, ["drop_tol", "fill_factor"]))
    monkeypatch.setattr(f"{module}.gmres", record(gmres, ["restart"]))
    options = {"drop_tol": 1e-3, "fill_factor": 5, "restart": 7}
    result = root(
        fun,
        np.zeros(N),
        jac=jac,
        linear_solver="iterative",
        linear_solver_options=options,
    )
    assert_allclose(result.x, root(fun, np.zeros(N), jac=jac).x, rtol=1e-8)
    assert {"drop_tol": 1e-3, "fill_factor": 5} in used
    assert {"restart": 7} in used


@pytest.mark.parametrize("linear_solver", ["direct", "iterative"])
def test_empty_linear_solver_options(linear_solver):
    """No options, or an empty dictionary, give the defaults."""
    results = [
        root(
            fun,
            np.zeros(N),
            jac=jac,
            linear_solver=linear_solver,
            linear_solver_options=options,
        )
        for options in (None, {})
    ]
    assert_array_equal(results[0].x, results[1].x)


def test_curve_and_fixed_point_linear_solver_options():
    """The other functions accept the options too."""
    options = {"restart": 10}
    curve = track_curve(
        lambda lam, x: x**3 + MATRIX @ x - lam,
        np.zeros(N),
        jac_sparsity=MATRIX,
        linear_solver="iterative",
        linear_solver_options=options,
    )
    point = fixed_point(
        lambda x: x - 0.1 * fun(x),
        np.zeros(N),
        jac_sparsity=MATRIX,
        linear_solver="iterative",
        linear_solver_options=options,
    )
    assert_allclose(curve.x, point.x, rtol=1e-8)


def test_unsolvable_systems_reduce_the_step(monkeypatch):
    """The step size is reduced before the solve ends with a failure."""
    calls = []

    def fail_after_the_first(self, matrix, b, guess, limit):
        calls.append(1)
        if len(calls) == 1:
            return original(self, matrix, b, guess, limit)
        return None, limit

    original = IterativeSolver._iterate
    monkeypatch.setattr(IterativeSolver, "_iterate", fail_after_the_first)
    result = root(fun, np.zeros(N), jac=jac, linear_solver="iterative")
    assert (result.status, result.nit) == (-7, 0)
    assert "try 'direct'" in result.message
    assert len(calls) > 20


def test_unknown_without_effect():
    """A column of zeros is a loss of rank."""
    matrix = sp.csc_array((np.array([1.0, 0.0]), [0, 1], [0, 1, 2]), shape=(2, 2))
    with pytest.raises(SolveFailure) as failure:
        IterativeSolver().solve(matrix, np.ones(2))
    assert failure.value.status is Status.RANK_LOSS


def test_equation_of_zeros_with_the_iterative_solver():
    """An equation of zeros is a loss of rank for both solvers."""
    result = track_curve(
        lambda lam, x: x - lam,
        np.zeros(2),
        jac=lambda lam, x: (np.zeros(2), sp.csr_array([[1.0, 0.0], [0.0, 0.0]])),
        linear_solver="iterative",
    )
    assert (result.status, result.nit) == (-3, 0)


def random_system(n, seed=0):
    """Create a sparse system that is easy to solve, and its solution."""
    rng = np.random.default_rng(seed)
    dense = rng.normal(size=(n, n)) * (rng.random((n, n)) < 0.05) + 4 * np.eye(n)
    x = rng.normal(size=n)
    return sp.csc_array(dense), x


def test_iterative_solver_accuracy():
    """Systems with a guess, which define the tangent, are solved more accurately."""
    matrix, x = random_system(200)
    b = matrix @ x
    solver = IterativeSolver()
    step = solver.solve(matrix, b)
    assert_allclose(step, x, atol=1e-4)
    tangent = solver.solve(matrix, b, np.zeros(200))
    assert_allclose(tangent, x, atol=1e-6)
    # Nothing to do if the guess is good
    assert_array_equal(solver.solve(matrix, b, x), x)


def test_preconditioner_is_reused(monkeypatch):
    """A new factorization is computed only if the matrix changes much."""
    count = []
    original = IterativeSolver._factorize
    monkeypatch.setattr(
        IterativeSolver,
        "_factorize",
        lambda self, matrix: (count.append(1), original(self, matrix))[1],
    )
    solver = IterativeSolver()
    matrix, x = random_system(200)
    for i in range(5):
        solver.solve(matrix * (1 + 1e-3 * i), matrix @ x)
    assert len(count) == 1

    # It is of no use for a matrix that is not similar
    other = sp.csc_array(laplacian(200, 1))
    for _ in range(3):
        solution = solver.solve(other, other @ x)
    assert len(count) == 2
    assert_allclose(other @ solution, other @ x, atol=1e-4)


def test_iterative_solver_scaling():
    """Neither the units of the equations nor those of the unknowns matter."""
    matrix, x = random_system(200)
    rng = np.random.default_rng(6)
    rows = 10.0 ** rng.integers(-6, 7, size=200)
    columns = 10.0 ** rng.integers(-6, 7, size=200)
    scaled = sp.csc_array(sp.diags_array(rows) @ matrix @ sp.diags_array(columns))
    solution = IterativeSolver().solve(scaled, scaled @ (x / columns))
    # The tolerance is that of the residual, relative to the right-hand side
    assert_allclose(solution * columns, x, atol=1e-3)


def test_limit_of_iterations(monkeypatch):
    """The limit increases after failures."""
    limits = []

    def record(self, matrix, b, guess, limit):
        limits.append(limit)
        return (None, limit) if guess is None else (b, 70)

    monkeypatch.setattr(IterativeSolver, "_iterate", record)
    solver = IterativeSolver()
    matrix, x = random_system(20)
    for _ in range(3):
        with pytest.raises(SolveFailure):
            solver.solve(matrix, x)
        solver.forget()
    assert limits == [100, 200, 400]
    # A new point of the curve, which needed 70 iterations
    solver.solve(matrix, x, x)
    solver.forget()
    with pytest.raises(SolveFailure):
        solver.solve(matrix, x)
    assert limits[-1] == 350


def test_slow_convergence_improves_the_preconditioner(monkeypatch):
    """The factorization is more accurate after many iterations, a few times."""
    used = []
    iterations = [100, 101, 150, 20, 999, 999, 20]

    def factorize(self, matrix):
        self._ilu = (self._drop_tol, self._fill_factor)

    def iterate(self, matrix, b, guess, limit):
        used.append(self._ilu)
        return b, iterations[len(used) - 1]

    monkeypatch.setattr(IterativeSolver, "_factorize", factorize)
    monkeypatch.setattr(IterativeSolver, "_iterate", iterate)
    solver = IterativeSolver(drop_tol=0.1, fill_factor=3)
    matrix, x = random_system(20)
    for _ in iterations:
        solver.solve(matrix, x, x)
    # 100 iterations are not too many, and there are only three improvements
    changes = np.array([0, 0, 1, 2, 2, 3, 3])
    assert_allclose(used, np.stack([0.1 / 10.0**changes, 3 * 2.0**changes], axis=1))


def test_problem_with_slow_convergence(monkeypatch):
    """A preconditioner that is too simple is not kept until the end of the solve."""
    iterations = []
    iterate = IterativeSolver._iterate

    def record(self, *args):
        solution, count = iterate(self, *args)
        iterations.append(count)
        return solution, count

    monkeypatch.setattr(IterativeSolver, "_iterate", record)
    matrix = laplacian(60, 2)
    n = matrix.shape[0]
    result = root(
        lambda x: matrix @ x - 0.01,
        np.zeros(n),
        jac=lambda x: matrix,
        linear_solver="iterative",
        linear_solver_options={"drop_tol": 1.0, "fill_factor": 1.0},
    )
    assert result.success
    # Each slow system improves the next ones. Without this, most of them are slow
    slow = sum(count > IterativeSolver.MIN_LIMIT for count in iterations)
    assert 1 <= slow <= IterativeSolver.MAX_CHANGES


def test_limit_with_large_restart(monkeypatch):
    """The iterations between restarts do not exceed the limit."""
    restarts = []

    def record(*args, restart, **kwargs):
        restarts.append(restart)
        return gmres(*args, restart=restart, **kwargs)

    monkeypatch.setattr("homotopylib._sparse.gmres", record)
    matrix, x = random_system(300)
    IterativeSolver(restart=1000).solve(matrix, matrix @ x)
    assert restarts == [IterativeSolver.MIN_LIMIT]


def test_more_accurate_factorizations(monkeypatch):
    """The factorization changes after repeated failures, and then the solve fails."""
    options, limits = [], []

    def record(*args, drop_tol, fill_factor, **kwargs):
        options.append((drop_tol, fill_factor))
        return spilu(*args, drop_tol=drop_tol, fill_factor=fill_factor, **kwargs)

    monkeypatch.setattr("homotopylib._sparse.spilu", record)

    def fail(self, matrix, b, guess, limit):
        limits.append(limit)
        return None, limit

    monkeypatch.setattr(IterativeSolver, "_iterate", fail)
    solver = IterativeSolver(drop_tol=0.1, fill_factor=3)
    matrix, x = random_system(20)
    failures = 0
    avoidable = True
    while avoidable:
        with pytest.raises(SolveFailure) as failure:
            solver.solve(matrix, x)
        assert failure.value.status is Status.LINEAR_FAILED
        avoidable = failure.value.avoidable
        failures += 1
    # Limits of 100, 200, 400, 800 and 1000 iterations for each factorization
    assert failures == 4 * 5
    assert list(dict.fromkeys(limits)) == [100, 200, 400, 800, 1000]
    expected = [(0.1, 3), (0.01, 6), (0.001, 12), (0.0001, 24)]
    assert_allclose(list(dict.fromkeys(options)), expected)


def test_hopeless_linear_systems_end_the_solve(monkeypatch):
    """The step is not repeated forever if no linear system can be solved."""
    calls = []

    def fail(self, matrix, b, guess, limit):
        calls.append(limit)
        return None, limit

    problem = PROBLEMS["bratu_2d"]
    monkeypatch.setattr(IterativeSolver, "_iterate", fail)
    result = solve(problem, jac=problem.jac, linear_solver="iterative")
    assert result.status == Status.LINEAR_FAILED
    assert len(calls) <= 40


def test_difficult_matrix_for_the_iterative_solver():
    """A matrix far from diagonally dominant, where GMRES stalled for minutes."""
    n = 100
    rng = np.random.default_rng(0)
    values = 100 * rng.random((n, n)) * (rng.random((n, n)) < 5 / n)
    matrix = sp.csr_array(values - values.T + np.eye(n))

    def fun(x):
        return matrix @ x + x**3 - 1

    def jac(x):
        return matrix + sp.diags_array(3 * x**2)

    expected = root(fun, np.zeros(n), jac=jac)
    result = root(fun, np.zeros(n), jac=jac, linear_solver="iterative")
    assert result.success
    assert_allclose(result.x, expected.x, rtol=1e-8, atol=1e-9)


@pytest.mark.parametrize("seed", range(3))
def test_iterative_solver_with_scaled_equations(seed):
    """The units of the equations and of the unknowns do not matter."""
    rng = np.random.default_rng(seed)
    n = 40
    weights = sp.diags_array(
        [rng.normal(size=n - 1), rng.normal(size=n), rng.normal(size=n - 1)],
        offsets=[-1, 0, 1],
    )
    b = rng.normal(size=n)
    equations = 10.0 ** rng.uniform(-6, 6, size=n)

    def fun(x):
        return equations * (x + weights @ np.tanh(x) / 3 - b)

    def jac(x):
        dx = sp.eye_array(n) + weights @ sp.diags_array(1 / np.cosh(x) ** 2) / 3
        return sp.csc_array(sp.diags_array(equations) @ dx)

    expected = root(fun, np.zeros(n), jac=jac)
    result = root(fun, np.zeros(n), jac=jac, linear_solver="iterative")
    assert (result.success, result.nit) == (True, expected.nit)
    assert_allclose(result.x, expected.x, rtol=1e-8, atol=1e-9)


def test_failed_incomplete_factorization(monkeypatch):
    """A failure of the preconditioner is a failure of the linear solver."""

    def fail(*args, **kwargs):
        raise RuntimeError("Factor is exactly singular")

    monkeypatch.setattr("homotopylib._sparse.spilu", fail)
    with pytest.raises(SolveFailure) as failure:
        IterativeSolver().solve(*random_system(20))
    assert failure.value.status is Status.LINEAR_FAILED


@pytest.mark.parametrize("find_order", [minimum_degree_order, bandwidth_order])
def test_orders_are_permutations(find_order):
    """Every row appears once, also if the matrix has separate or empty parts."""
    rng = np.random.default_rng(5)
    for density in (0.0, 0.02, 0.5):
        rows, columns = np.nonzero(rng.random((60, 60)) < density)
        order = find_order(60, rows, columns)
        assert_array_equal(np.sort(order), np.arange(60))


# Details


@pytest.mark.parametrize("name", ["indices", "indptr"])
def test_pattern_changed_in_place(name):
    """A pattern is compared with a copy of the previous one."""
    matrix = sp.csc_array(np.eye(3) + np.eye(3, k=1))
    pattern = AugmentedPattern(matrix, minimum_degree_order)
    assert pattern.matches(matrix)
    getattr(matrix, name)[1] += 1
    assert not pattern.matches(matrix)


def test_ill_conditioned_matrix_is_not_singular():
    """A condition number of 1e12 is acceptable."""
    rng = np.random.default_rng(0)
    left, right = (np.linalg.qr(rng.normal(size=(8, 8)))[0] for _ in range(2))
    matrix = sp.csc_array(left * np.logspace(0, -12, 8) @ right)
    solution = LinearSystem(matrix).solve(np.ones(8))
    assert_allclose(matrix @ solution, 1.0, rtol=1e-3)


def test_repeated_row_is_singular():
    """Rows that are equal except for rounding errors are detected."""
    matrix = np.random.default_rng(1).normal(size=(6, 6))
    matrix[5] = 3 * matrix[4] / 3
    with pytest.raises(SolveFailure) as failure:
        LinearSystem(sp.csc_array(matrix))
    assert failure.value.status is Status.RANK_LOSS


def test_order_reduces_the_bandwidth():
    """The order for the iterative solver recovers a tridiagonal matrix."""
    shuffle = np.random.default_rng(0).permutation(100)
    dense = laplacian(100, 1).toarray()[np.ix_(shuffle, shuffle)]
    order = bandwidth_order(100, *np.nonzero(dense))
    rows, columns = np.nonzero(dense[np.ix_(order, order)])
    assert np.abs(rows - columns).max() <= 2


def test_limit_is_enforced(monkeypatch):
    """GMRES stops at the limit of iterations."""
    results = []
    iterate = IterativeSolver._iterate

    def record(self, *args):
        results.append(iterate(self, *args))
        return results[-1]

    monkeypatch.setattr(IterativeSolver, "_iterate", record)
    matrix = sp.csc_array(laplacian(300, 1) - 0.5 * sp.eye_array(300))
    solver = IterativeSolver(drop_tol=1.0, fill_factor=1.0, restart=20)
    with pytest.raises(SolveFailure) as failure:
        solver.solve(matrix, np.random.default_rng(0).normal(size=300))
    assert failure.value.status is Status.LINEAR_FAILED
    assert results == [(None, 100)]


def test_limit_depends_on_the_corrector(monkeypatch):
    """The iterations needed at a point include those of its corrector steps."""
    limits = []

    def record(self, matrix, b, guess, limit):
        limits.append(limit)
        return b, 80 if guess is None else 5

    monkeypatch.setattr(IterativeSolver, "_iterate", record)
    solver, matrix, b = IterativeSolver(), sp.csc_array(np.eye(3)), np.ones(3)
    solver.solve(matrix, b)
    solver.solve(matrix, b, b)
    solver.solve(matrix, b)
    assert limits == [100, IterativeSolver.MAX_LIMIT, 400]


def test_orientation_of_the_second_attempt():
    """The tangent keeps its direction if it is found with another vector."""

    class FailsOnce(DirectSolver):
        failed = False

        def solve(self, matrix, b, guess=None):
            if not self.failed:
                self.failed = True
                raise SolveFailure(Status.LINEAR_FAILED)
            return super().solve(matrix, b, guess)

    homotopy = Homotopy(
        Kind.CURVE,
        lambda lam, x: x - lam,
        lambda lam, x: (-np.ones(2), sp.csr_array(np.eye(2))),
        np.zeros(2),
    )
    previous = -np.ones(3) / np.sqrt(3)
    corrector = SparseCorrector(homotopy, FailsOnce())
    assert_allclose(corrector.tangent(np.zeros(3), previous), previous)


def test_guess_reduces_the_iterations(monkeypatch):
    """The previous tangent is used, in the right order."""
    iterations = []
    iterate = IterativeSolver._iterate

    def record(self, *args):
        solution, count = iterate(self, *args)
        iterations.append(count)
        return solution, count

    monkeypatch.setattr(IterativeSolver, "_iterate", record)
    n = 144
    rng = np.random.default_rng(0)
    shuffle = rng.permutation(n)
    matrix = sp.csr_array(laplacian(12, 2).toarray()[np.ix_(shuffle, shuffle)])
    b = rng.normal(size=n)
    homotopy = Homotopy(
        Kind.CURVE,
        lambda lam, x: matrix @ x - lam * b,
        lambda lam, x: (-b, matrix),
        np.zeros(n),
    )
    corrector = SparseCorrector(homotopy, IterativeSolver())
    start = np.zeros(n + 1)
    first = start.copy()
    first[0] = 1.0
    tangent = corrector.tangent(start, first)
    corrector.tangent(start, tangent)
    assert iterations[0] > 5
    assert iterations[1] <= 2


def test_preconditioner_with_units_of_the_unknowns():
    """The elements that `spilu` drops do not depend on the units of the unknowns."""
    matrix = laplacian(14, 3)
    n = matrix.shape[0]
    rng = np.random.default_rng(6)
    units = 10.0 ** rng.integers(-6, 7, size=n)
    x = rng.normal(size=n)
    scaled = sp.csc_array(matrix @ sp.diags_array(units))
    solver = IterativeSolver()
    solution = solver.solve(scaled, matrix @ x)
    assert_allclose(solution * units, x, atol=0.05)
    assert solver._last_step < 30


@pytest.mark.parametrize("sparse", [False, True])
def test_step_at_the_end_does_not_depend_on_lam(sparse):
    """Large derivatives with respect to `lam` do not affect the step at `lam = 1`."""
    n = 5
    rng = np.random.default_rng(0)
    matrix = rng.normal(size=(n, n)) + 3 * np.eye(n)
    drho_dlam, b = 1e18 * rng.normal(size=n), rng.normal(size=n)

    def jac(lam, x):
        return drho_dlam, sp.csc_array(matrix) if sparse else matrix

    homotopy = Homotopy(Kind.CURVE, lambda lam, x: matrix @ x - b, jac, np.zeros(n))
    corrector: Any = (
        SparseCorrector(homotopy, DirectSolver()) if sparse else DenseCorrector(homotopy)
    )
    step = corrector.correct_at_end(np.append(1.0, np.zeros(n)))
    assert step[0] == 0
    assert_allclose(step[1:], np.linalg.solve(matrix, b), rtol=1e-12)


def test_unavoidable_failure_at_the_end(monkeypatch):
    """The last step is not repeated if the linear solver has given up."""
    calls = []

    def fail(self, z):
        calls.append(z)
        raise SolveFailure(Status.LINEAR_FAILED, avoidable=False)

    monkeypatch.setattr(SparseCorrector, "correct_at_end", fail)
    problem = PROBLEMS["bratu_2d"]
    result = solve(problem, jac=problem.jac)
    assert result.status == Status.LINEAR_FAILED
    assert len(calls) == 1


def test_factorization_is_not_reused_for_another_pattern():
    """What the linear solver keeps is discarded when the pattern changes."""
    n = 10
    tridiagonal = sp.csc_array(laplacian(n, 1))
    matrices = [tridiagonal, tridiagonal, sp.csc_array(2 * np.eye(n))]
    homotopy = Homotopy(
        Kind.CURVE,
        lambda lam, x: x,
        lambda lam, x: (np.ones(n), matrices.pop(0)),
        np.zeros(n),
    )
    solver = IterativeSolver()
    corrector = SparseCorrector(homotopy, solver)
    y = np.append(1.0, np.zeros(n))
    factorizations = []
    for _ in range(3):
        corrector.correct(y, y)
        factorizations.append(solver._ilu)
    assert factorizations[0] is factorizations[1]
    assert factorizations[1] is not factorizations[2]
