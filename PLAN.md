# Implementation plan

This file is the single place where progress is tracked. The design is in
[docs/design.md](docs/design.md).

**Current state:** M7, the last milestone, is in review.

## How it works

- One milestone is one branch and one pull request, reviewed before the next one starts.
- Boxes are ticked in the same pull request that does the work.
- A milestone is finished only when its **Done when** condition holds and CI is green.
- Changes to the design are made in `docs/design.md` in the same pull request, and listed in
  the [decision log](#decision-log).

| Milestone | Depends on | Status |
|:--|:--|:--|
| M0 Design and plan | | done |
| M1 Project setup | M0 | done |
| M2 Dense solver (`qf`) | M1 | done |
| M3 Finite differences and curve tracking | M2 | done |
| M4 Sparse solver (`qs`) | M3 | done |
| M5 Automatic differentiation | M4 | done |
| M6 Iterative linear solver | M5 | done |
| M7 Performance, documentation, release 0.1 | M6 | in review |

## M0 Design and plan

- [x] Study the Fortran code and the Python bindings
- [x] Test the riskiest assumptions with a throwaway prototype
- [x] Write the design and this plan
- [x] Answers to Q1 to Q5
- [x] Approval of the pull request by Hugo

## M1 Project setup

- [x] `pyproject.toml`, `uv.lock`, MIT licence, `.gitignore`, `AGENTS.md`
- [x] Ruff, Pyrefly and pre-push hooks
- [x] CI: lint, types, tests; lowest and highest dependency versions
- [x] Script that generates reference data with `hompack` 0.3.0, and the stored data

**Done when** an empty package installs and passes every check in CI.

## M2 Dense solver (`qf`)

- [x] Homotopy map and Jacobian for zeros and fixed points, with evaluation counters
- [x] Dense backend: factorization, tangent, Broyden update, corrector
- [x] Tracker: predictor, step-size control, main loop
- [x] Search for the point at `lambda = 1`
- [x] `root` and `fixed_point` with a callable `jac`; result, status codes, callback
- [x] Handling of unattainable tolerances

**Done when** steps, `nfev`, `njev` and arc length match hompack on the Brown and Watson
problems, and the rank-loss, lost-curve and corrector-failure statuses are each tested.

## M3 Finite differences and curve tracking

- [x] Dense `'2-point'`, `'3-point'` and `'cs'`
- [x] `track_curve`, with the step in `lambda` reversed near 1
- [x] Non-finite values: step reduction, and status if unavoidable (done in M2)
- [x] Validation, exceptions, array copies, threads, nested solves (mostly done in M2)

**Done when** solves without `jac` match the evaluation counts of hompack for all three problem
types, and every dense status code is tested.

## M4 Sparse solver (`qs`)

- [x] Sparse backend: augmented matrix, cached ordering, factorization
- [x] Backward-error check, with full pivoting as the fallback
- [x] Detection of rank loss
- [x] Newton corrector
- [x] Column grouping for sparse finite differences
- [x] Sparse `jac` with and without `jac_sparsity`; changing patterns

**Done when** steps and `njev` match hompack on the coupled, fold and Bratu problems, and a
singular Jacobian is reported as rank loss.

## M5 Automatic differentiation

- [x] `'jax'`: dense, sparse and `track_curve`; error if 64-bit mode is off
- [x] `'autograd'`
- [x] Clear errors for a missing library and for functions that cannot be differentiated
- [x] Warning for functions that return `float32`
- [x] Separate CI job; the main test suite runs without AD libraries

**Done when** AD takes the same steps as an analytical Jacobian on every parity problem that can
be written for the library.

## M6 Iterative linear solver

- [x] `linear_solver='direct'` (default) or `'iterative'`, in the three public functions; an error
  if the Jacobian is dense
- [x] GMRES, with an incomplete LU factorization as the preconditioner, on the ordered and scaled
  augmented matrix
- [x] Choose the parameters of the preconditioner for problems in three dimensions, and try to reuse
  it for several systems
- [x] Limit of iterations that depends on what the last point of the curve needed, as in hompack
- [x] Failures: a smaller step first, and then status -7, with a message that suggests `'direct'`
- [x] Reference data of hompack with its iterative solver
- [x] Guidance in the docstrings on when to use it
- [x] `linear_solver_options`, to tune the preconditioner and GMRES

**Done when** the solutions are those of the direct solver on every sparse problem, steps and `njev`
are equal or close to those of hompack with its iterative solver, and Bratu 3D with 8,000 unknowns
is at least 10 times faster than with the direct solver.

## M7 Performance, documentation, release 0.1

- [x] Benchmarks against hompack; profile and reduce overhead for small `n`
- [x] User guide: choosing `jac`, sparse problems, AD, what to do when a solve fails
- [x] API reference with tested examples
- [x] Notes on what a SciPy pull request would need
- [x] Release workflow

**Done when** the package is no slower than the prototype figures in the design, and the
documentation builds without warnings. Publishing to PyPI is Hugo's decision.

## Decision log

| Date | Decision | Reason |
|:--|:--|:--|
| 2026-12-25 | Use SciPy's `qr_update` and `splu` instead of porting the kernels | Same steps as hompack in the prototype, with far less code |
| 2026-12-25 | Reuse the sparse ordering between factorizations | Reordering each time was up to 3.5 times slower than hompack |
| 2026-12-25 | AD through a callable, plus opt-in `'jax'` and `'autograd'` | Q1 |
| 2026-12-25 | SciPy function names | Q2 |
| 2026-12-25 | MIT licence | Q3: same as hompack |
| 2026-12-25 | GMRES after 0.1 | Q4 |
| 2026-12-25 | Pure Python, slower than Fortran for small problems | Q5 |
| 2026-12-25 | Unattainable tolerances are increased within the solve, without a restart | There is no `restart`; hompack-python hides it too |
| 2026-12-25 | A step size below the smallest meaningful one is raised without relaxing `rtol` and `atol` | Departs from hompack, which also relaxes them although they are not the cause |
| 2026-12-25 | The derivative with respect to `lam` never uses points outside [0, 1], also for `'3-point'` | The map may not be defined there |
| 2026-12-25 | `'cs'` raises an error if the function returns real numbers | The Jacobian would silently be zero |
| 2026-12-25 | Parity of `watson_10` with finite differences is checked within 1% (steps) and 2% (`nfev`) | hompack itself takes 273 or 275 steps if `x0` changes by 1e-16 |
| 2026-12-25 | `jac_sparsity` only affects approximated Jacobians; what a callable `jac` returns decides if the solver is sparse | As in `solve_ivp`; a sparse `jac` does not need the pattern twice |
| 2026-12-25 | A callable `jac` is evaluated before `fun` at the starting point | It tells whether the Jacobian is sparse; the value is reused, so it costs nothing |
| 2026-12-25 | Rank loss is detected with an additional solve, not from the pivots | It is what hompack does, and it is cheaper and more reliable |
| 2026-12-25 | With `jac='jax'`, `fun` is compiled too, and again at every solve | Evaluating JAX functions without compiling them is slow; a cache could use outdated values of variables that `fun` reads |
| 2026-12-25 | With `jac='autograd'`, a function that returns an array of Python objects is an error | autograd would silently return a Jacobian of zeros |
| 2026-12-25 | The normal-flow and ODE methods, and `restart`, will not be implemented | Hugo: no need for them |
| 2026-12-25 | GMRES is included before 0.1 (changes Q4) | Hugo; a prototype solved Bratu 3D 15 times faster than the direct solver |
| 2026-12-25 | The iterative solver uses the reverse Cuthill-McKee order, and reuses the preconditioner | About 3 times faster than the first prototype in three dimensions |
| 2026-12-25 | The order for the direct solver is found with an incomplete factorization | The order is the same, and 4 s are saved for a 3D problem with 27,000 unknowns |
| 2026-12-25 | The iterative solver scales the unknowns too | Otherwise `spilu` drops elements that matter if the unknowns have different units |
| 2026-12-25 | `linear_solver_options` exposes `drop_tol`, `fill_factor` and `restart` | Hugo: expert users may need to tune them; the name follows `tr_options` of SciPy |
| 2026-12-25 | Sphinx instead of MkDocs | It renders docstrings in the style of SciPy |
