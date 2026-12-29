# /// script
# requires-python = ">=3.12"
# dependencies = ["hompack==0.3.0", "numpy", "scipy"]
# ///
"""Generate `tests/reference/hompack.json` with the Fortran library `hompack`.

Usage: `uv run scripts/generate_reference.py`
"""

import json
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any

import hompack  # pyrefly: ignore[missing-import]
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from problems import PROBLEMS, Problem  # noqa: E402


def solve(
    problem: Problem, *, analytical: bool, linear_solver: str = "direct"
) -> dict[str, Any]:
    """Solve a problem with the quasi-Newton method, and return what is compared."""
    tolerances = dict(problem.tolerances)
    steps: list[Any] = []
    common: dict[str, Any] = {
        "jac_sparsity": problem.sparsity,
        "linear_solver": linear_solver,
        "method": "quasi-newton",
        "max_steps": 5000,
        "rtol": tolerances.pop("rtol", None),
        "atol": tolerances.pop("atol", None),
        "callback": steps.append,
        "options": hompack.QuasiNewtonOptions(**tolerances),
    }
    fun, jac = problem.fun, problem.jac
    if problem.kind == "curve":
        result = hompack.track_curve(
            lambda a, lam, x: fun(lam, x),
            problem.x0,
            [0.0],
            jac=(lambda a, lam, x: jac(lam, x)) if analytical else None,
            **common,
        )
    else:
        solver = hompack.find_zero if problem.kind == "root" else hompack.find_fixed_point
        result = solver(fun, problem.x0, jac=jac if analytical else None, **common)
    if not result.success:
        raise RuntimeError(f"{problem.name}: {result.message}")
    return {
        "nit": result.steps,
        "nfev": result.nfev,
        "njev": result.njev,
        "arc_length": result.arc_length,
        "last_steps": {
            step.step: [step.nfev, step.njev, step.arc_length] for step in steps[-6:]
        },
        "x_norm": float(np.linalg.norm(result.x)),
        "x_max": float(np.max(result.x)),
        "x": result.x.tolist() if result.x.size <= 10 else None,
    }


def solve_all(problem: Problem) -> dict[str, Any]:
    """Solve a problem with every option that is compared."""
    results = {
        "analytical": solve(problem, analytical=True),
        "2-point": solve(problem, analytical=False),
    }
    if problem.sparsity is not None:
        results["iterative"] = solve(problem, analytical=True, linear_solver="iterative")
    return results


def main() -> None:
    """Solve all problems."""
    data = {
        "hompack": version("hompack"),
        "problems": {name: solve_all(problem) for name, problem in PROBLEMS.items()},
    }
    path = ROOT / "tests" / "reference" / "hompack.json"
    path.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
