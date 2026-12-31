"""Test problems, shared by the tests and the script that generates the reference data.

Most of them come from the test suite of the Fortran library `hompack`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import scipy.sparse as sp
from numpy.testing import assert_allclose

if TYPE_CHECKING:
    # The script that generates the reference data runs without the package
    from homotopylib._typing import F64Array

type Kind = Literal["root", "curve"]


@dataclass(frozen=True, eq=False)
class Problem:
    """Test problem with its analytical Jacobian.

    `fun` and `jac` take `x`, or `(lam, x)` if `kind` is "curve", whose `jac` returns the
    pair `(drho_dlam, drho_dx)`. `sparsity` is None if the Jacobian is dense. `tolerances`
    are those that differ from the defaults.
    """

    name: str
    kind: Kind
    fun: Callable[..., F64Array]
    jac: Callable[..., Any]
    x0: F64Array
    sparsity: sp.csr_array | None = None
    tolerances: dict[str, float] = field(default_factory=dict)


def brown_f(x: F64Array) -> F64Array:
    """Brown's almost-linear function, with a zero at `x = 1`."""
    v = x + x.sum() - (x.size + 1)
    v[0] = np.prod(x) - 1.0
    return v


def brown_jac(x: F64Array) -> F64Array:
    """Jacobian of `brown_f`."""
    jac = np.ones((x.size, x.size)) + np.eye(x.size)
    jac[0] = [np.prod(np.delete(x, j)) for j in range(x.size)]
    return jac


def watson_f(x: F64Array) -> F64Array:
    """Zero of `x - g(x)`, where `g` is Watson's map. Its curve is long and winding."""
    return x - np.exp(np.cos(np.arange(1, x.size + 1) * x.sum()))


def watson_jac(x: F64Array) -> F64Array:
    """Jacobian of `watson_f`."""
    i = np.arange(1, x.size + 1)
    column = i * np.sin(i * x.sum()) * np.exp(np.cos(i * x.sum()))
    return np.eye(x.size) + np.repeat(column[:, None], x.size, axis=1)


def coupled_f(x: F64Array) -> F64Array:
    """System of 8 equations of the sparse driver of HOMPACK90."""
    x1, x2, x3, x4, x5, x6, x7, x8 = x
    v = [
        x1**3 + 6 * x2 * x3 + 2 * x1,
        6 * x1 * x3 + x2**4 * x5 + 3 * x2,
        6 * x1 * x2 + x3 * x5 + 4 * x3,
        x4**3 * x8 + 2 * x4,
        x2**5 / 5 + x3**2 / 2 + x8 * x5 + 3 * x5,
        x6 * x8 + 4 * x6,
        x7**2 * x8**3 + 2 * x7,
        x4**4 / 4 + x5**2 / 2 + x6**2 / 2 + x7**3 * x8**2 + 3 * x8,
    ]
    return np.array(v) - 1.0


def coupled_jac(x: F64Array) -> F64Array:
    """Jacobian of `coupled_f`, as a dense matrix."""
    x1, x2, x3, x4, x5, x6, x7, x8 = x
    jac = np.zeros((8, 8))
    jac[0, :3] = [3 * x1**2 + 2, 6 * x3, 6 * x2]
    jac[1, [0, 1, 2, 4]] = [6 * x3, 4 * x2**3 * x5 + 3, 6 * x1, x2**4]
    jac[2, [0, 1, 2, 4]] = [6 * x2, 6 * x1, x5 + 4, x3]
    jac[3, [3, 7]] = [3 * x4**2 * x8 + 2, x4**3]
    jac[4, [1, 2, 4, 7]] = [x2**4, x3, x8 + 3, x5]
    jac[5, [5, 7]] = [x8 + 4, x6]
    jac[6, [6, 7]] = [2 * x7 * x8**3 + 2, 3 * x7**2 * x8**2]
    jac[7, 3:] = [x4**3, x5, x6, 3 * x7**2 * x8**2, 2 * x7**3 * x8 + 3]
    return jac


def laplacian(m: int, dim: int) -> sp.csr_array:
    """Finite-difference matrix of `-Laplacian` on a grid with `m` points per side."""
    line = sp.diags_array([-1.0, 2.0, -1.0], offsets=[-1, 0, 1], shape=(m, m))
    matrix = line
    for _ in range(dim - 1):
        order = matrix.shape[0]
        matrix = sp.kron(matrix, sp.eye_array(m)) + sp.kron(sp.eye_array(order), line)
    return sp.csr_array(matrix)


def _fold(m: int, mu: float, epsilon: float) -> Problem:
    """Curve of `-Laplacian(x) = lam*mu*exp(x/(1 + epsilon*x))`."""
    matrix = laplacian(m, 2)
    scale = mu / (m + 1) ** 2

    def rho(lam: float, x: F64Array) -> F64Array:
        return matrix @ x - lam * scale * np.exp(x / (1 + epsilon * x))

    def jac(lam: float, x: F64Array) -> tuple[F64Array, sp.csr_array]:
        source = scale * np.exp(x / (1 + epsilon * x))
        diagonal = sp.diags_array(lam * source / (1 + epsilon * x) ** 2)
        return -source, sp.csr_array(matrix - diagonal)

    return Problem(
        name=f"fold_mu{mu:g}",
        kind="curve",
        fun=rho,
        jac=jac,
        x0=np.zeros(m**2),
        sparsity=matrix,
        tolerances={"track_rtol": 1e-5, "track_atol": 1e-5},
    )


def _bratu(m: int, dim: int) -> Problem:
    """Zero of `-Laplacian(x) - exp(x)`."""
    matrix = laplacian(m, dim)
    scale = 1.0 / (m + 1) ** 2
    return Problem(
        name=f"bratu_{dim}d",
        kind="root",
        fun=lambda x: matrix @ x - scale * np.exp(x),
        jac=lambda x: sp.csr_array(matrix - sp.diags_array(scale * np.exp(x))),
        x0=np.zeros(m**dim),
        sparsity=matrix,
    )


def _winding() -> Problem:
    """Return a problem like that of Watson, but with a tridiagonal Jacobian.

    Its steps have very different lengths, and many of them are repeated.
    """
    n = 8
    i = np.arange(1, n + 1)
    sums: Any = sp.csr_array(
        sp.diags_array([1.0, 1.0, 1.0], offsets=[-1, 0, 1], shape=(n, n))
    )

    def fun(x: F64Array) -> F64Array:
        return x - np.exp(np.cos(i * (sums @ x)))

    def jac(x: F64Array) -> sp.csr_array:
        factor = i * np.sin(i * (sums @ x)) * np.exp(np.cos(i * (sums @ x)))
        return sp.csr_array(sp.eye_array(n) + sp.diags_array(factor) @ sums)

    return Problem("winding_sparse", "root", fun, jac, np.zeros(n), sums)


def _linear_curve() -> Problem:
    """Scalar curve `x = 1 + 2*lam`."""
    return Problem(
        name="linear_curve",
        kind="curve",
        fun=lambda lam, x: x - (1.0 + 2.0 * lam),
        jac=lambda lam, x: (np.full(1, -2.0), np.eye(1)),
        x0=np.ones(1),
    )


_TRACK = {"track_rtol": 0.5e-4, "track_atol": 0.5e-4}
_COUPLED = {**_TRACK, "rtol": 1e-12, "atol": 1e-12}
_COUPLED_X0 = np.full(8, 0.5)

PROBLEMS: dict[str, Problem] = {
    problem.name: problem
    for problem in (
        Problem("brown_2", "root", brown_f, brown_jac, np.zeros(2), None, _TRACK),
        Problem("brown_5", "root", brown_f, brown_jac, np.zeros(5), None, _TRACK),
        Problem("brown_5_defaults", "root", brown_f, brown_jac, np.zeros(5)),
        Problem("watson_3", "root", watson_f, watson_jac, np.zeros(3), None, _TRACK),
        Problem("watson_10", "root", watson_f, watson_jac, np.zeros(10)),
        Problem("coupled", "root", coupled_f, coupled_jac, _COUPLED_X0, None, _COUPLED),
        Problem(
            "coupled_sparse",
            "root",
            coupled_f,
            lambda x: sp.csr_array(coupled_jac(x)),
            _COUPLED_X0,
            sp.csr_array(coupled_jac(np.ones(8))),
            _COUPLED,
        ),
        _winding(),
        _linear_curve(),
        _fold(10, mu=9.0, epsilon=0.2),
        _fold(10, mu=12.0, epsilon=0.2),
        _bratu(20, dim=2),
        _bratu(8, dim=3),
    )
}
"""All problems, by name."""


def hompack_max_step(problem: Problem) -> float:
    """Longest step of hompack, which does not grow with the size of `x`."""
    return max(1.0, 0.1 * np.sqrt(problem.x0.size))


def solve_and_record(solver: Any, *args: Any, **kwargs: Any) -> tuple[Any, Any]:
    """Solve a problem, and also return the point before the last step."""
    steps: list[Any] = []
    result = solver(*args, **kwargs, callback=steps.append)
    return result, steps[-2]


def assert_same_path(
    result: Any,
    last: Any,
    reference: dict[str, Any],
    *,
    group: int = 0,
    spare: int = 1,
    arc_rtol: float = 1e-8,
) -> None:
    """Check that the path until `last`, before the last step, is that of hompack.

    Equal totals up to a point mean that all the steps before it are equal too. The last
    step is different: here it ends at `lam = 1`, while hompack goes beyond, and then
    searches backwards. Therefore, hompack can need more steps, but never fewer.

    A Jacobian takes `group` evaluations, or a call of the Jacobian if zero. `spare` is a
    tolerance for the number of iterations: `fun` can be called once more at the start,
    and a step that failed can have taken one iteration more or less.
    """
    nfev, njev, arc_length = reference["last_steps"][str(last.nit)]
    assert_allclose(last.nfev, nfev, rtol=0, atol=spare * max(group, 1))
    assert_allclose(last.njev, njev, rtol=0, atol=spare)
    assert_allclose(last.arc_length, arc_length, rtol=arc_rtol)
    # The last step is not expensive
    assert result.nit <= reference["nit"]
    assert result.nfev <= reference["nfev"] + 2 * group + spare + 4
    assert result.njev <= reference["njev"] + spare + 4
