# /// script
# requires-python = ">=3.12"
# dependencies = ["homotopylib", "hompack==0.3.0", "numpy", "scipy"]
#
# [tool.uv.sources]
# homotopylib = { path = ".." }
# ///
"""Compare the speed with that of the Fortran library `hompack`.

Usage: `uv run --reinstall-package homotopylib benchmarks/compare.py`

It takes a few minutes. The results are written to `benchmarks/results.csv`, which is
shown in the documentation.
"""

import csv
import sys
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

import hompack  # pyrefly: ignore[missing-import]
import numpy as np
import scipy.sparse as sp

from homotopylib import fixed_point, root, track_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from problems import (  # noqa: E402
    PROBLEMS,
    brown_f,
    brown_jac,
    laplacian,
    watson_f,
    watson_jac,
)

MIN_TIME = 1.0
"""Each solve is repeated for at least this time, in seconds."""


def measure(solve: Callable[[], Any]) -> tuple[Any, float]:
    """Return the result of a solve, and its shortest time in milliseconds."""
    times: list[float] = []
    while True:
        start = time.perf_counter()
        result = solve()
        times.append(time.perf_counter() - start)
        if sum(times) >= MIN_TIME:
            return result, 1e3 * min(times)


def rounded(value: float) -> str:
    """Round to three digits, without an exponent."""
    return f"{value:.0f}" if value >= 100 else f"{value:.3g}"


def random_network(n: int) -> tuple[Callable, Callable]:
    """Create a function with a dense Jacobian."""
    matrix = np.random.default_rng(1).normal(size=(n, n)) / np.sqrt(n)

    def fun(x):
        return x + 0.5 * np.tanh(matrix @ x) - 1.0

    def jac(x):
        return np.eye(n) + 0.5 * (1 - np.tanh(matrix @ x) ** 2)[:, None] * matrix

    return fun, jac


def bratu(m: int, dim: int) -> tuple[Callable, Callable, sp.csr_array]:
    """Create the Bratu problem, on a grid with `m` points per side."""
    matrix = laplacian(m, dim)
    scale = 1.0 / (m + 1) ** 2

    def fun(x):
        return matrix @ x - scale * np.exp(x)

    def jac(x):
        return sp.csr_array(matrix - sp.diags_array(scale * np.exp(x)))

    return fun, jac, matrix


class Case(NamedTuple):
    """Problem, and the functions that solve it with each library."""

    name: str
    n: int
    kind: str
    ours: Callable[[], Any]
    theirs: Callable[[], Any]


def cases() -> list[Case]:
    """Return all cases."""
    result = []

    def add_root(name: str, n: int, kind: str, fun, jac, sparsity=None, **kwargs) -> None:
        ours = partial(root, fun, np.zeros(n), jac=jac, **kwargs)
        theirs = partial(
            hompack.find_zero, fun, np.zeros(n), jac=jac, jac_sparsity=sparsity, **kwargs
        )
        result.append(Case(name, n, kind, ours, theirs))

    add_root("Brown", 5, "dense", brown_f, brown_jac)
    start = np.zeros(10)
    result.append(
        Case(
            "Watson",
            10,
            "dense",
            partial(fixed_point, watson_f, start, jac=watson_jac),
            partial(hompack.find_fixed_point, watson_f, start, jac=watson_jac),
        )
    )
    for n in (200, 800):
        add_root("Random network", n, "dense", *random_network(n))

    fold = PROBLEMS["fold_mu12"]
    tolerances: dict[str, Any] = fold.tolerances
    result.append(
        Case(
            "Two turning points",
            100,
            "sparse, direct",
            partial(track_curve, fold.fun, fold.x0, jac=fold.jac, **tolerances),
            partial(
                hompack.track_curve,
                lambda a, lam, x: fold.fun(lam, x),
                fold.x0,
                [0.0],
                jac=lambda a, lam, x: fold.jac(lam, x),
                jac_sparsity=fold.sparsity,
                options=hompack.QuasiNewtonOptions(**tolerances),
            ),
        )
    )
    for m, dim, solver in (
        (50, 2, "direct"),
        (150, 2, "direct"),
        (20, 3, "direct"),
        (20, 3, "iterative"),
        (30, 3, "iterative"),
    ):
        kind = f"sparse, {solver}"
        add_root(f"Bratu {dim}D", m**dim, kind, *bratu(m, dim), linear_solver=solver)
    return result


def main() -> None:
    """Run all cases."""
    path = ROOT / "benchmarks" / "results.csv"
    with path.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        header = ("Problem", "n", "Jacobian", "Steps", "homotopylib (ms)", "hompack (ms)")
        writer.writerow(header)
        for name, n, kind, ours, theirs in cases():
            result, time_ours = measure(ours)
            reference, time_theirs = measure(theirs)
            if not (result.success and reference.success):
                raise RuntimeError(f"{name}, n={n}: a solve failed")
            steps = str(result.nit)
            if reference.steps != result.nit:
                steps += f" ({reference.steps})"
            row = (name, n, kind, steps, rounded(time_ours), rounded(time_theirs))
            writer.writerow(row)
            print(*row, sep=", ", flush=True)


if __name__ == "__main__":
    main()
