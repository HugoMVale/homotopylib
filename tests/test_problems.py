"""Checks of the test problems and of the reference data."""

import json
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
from numpy.testing import assert_allclose
from problems import PROBLEMS, Problem

REFERENCE = json.loads((Path(__file__).parent / "reference" / "hompack.json").read_text())


def _dense(matrix) -> np.ndarray:
    return matrix.toarray() if sp.issparse(matrix) else np.asarray(matrix)


def test_reference_covers_all_problems():
    """The reference data are those of the current problems."""
    assert REFERENCE["problems"].keys() == PROBLEMS.keys()


@pytest.mark.parametrize("problem", PROBLEMS.values(), ids=PROBLEMS.keys())
def test_jacobian(problem: Problem):
    """The analytical Jacobians agree with central differences, and with the pattern."""
    x = problem.x0 + 0.1 * np.sin(np.arange(1, problem.x0.size + 1))
    lam, h = 0.4, 1e-6

    if problem.kind == "curve":
        drho_dlam, jac = problem.jac(lam, x)
        expected = (problem.fun(lam + h, x) - problem.fun(lam - h, x)) / (2 * h)
        assert_allclose(drho_dlam, expected, atol=1e-7)
    else:
        jac = problem.jac(x)

    def fun(x):
        return problem.fun(lam, x) if problem.kind == "curve" else problem.fun(x)

    columns = [(fun(x + e) - fun(x - e)) / (2 * h) for e in h * np.eye(x.size)]
    assert_allclose(_dense(jac), np.column_stack(columns), atol=1e-7)

    assert sp.issparse(jac) == (problem.sparsity is not None)
    if problem.sparsity is not None:
        assert not np.any(_dense(jac)[_dense(problem.sparsity) == 0])


# Values of the test suite of hompack (`test_qf.f90` and `test_sparse_problems.f90`), most
# of which were computed with the original HOMPACK90
@pytest.mark.parametrize(
    ("name", "njev", "arc_length"),
    [
        ("brown_2", 8, 1.8206454),
        ("brown_5", 6, 2.6926873),
        ("watson_3", 36, 5.0773908),
        ("fold_mu9", 39, 12.75261334744004),
        ("fold_mu12", 1049, 518.3395762121111),
    ],
)
def test_reference_agrees_with_fortran_tests(name, njev, arc_length):
    """The reference data agree with the values in the Fortran tests of hompack."""
    result = REFERENCE["problems"][name]["analytical"]
    assert result["njev"] == njev
    assert_allclose(result["arc_length"], arc_length, rtol=1e-6)
