# Implementation plan

This file is the single place where progress is tracked. The design is in
[docs/design.md](docs/design.md).

**Current state:** all milestones are done, and the findings of the independent review are fixed.
Version 0.1.0 is not released yet; when to do it is Hugo's decision.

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
| M7 Performance, documentation, release 0.1 | M6 | done |
| R1 Correct results | M7 | done |
| R2 Sparse solvers | R1 | done |
| R3 Robustness | R2 | done |
| R4 Scaling | R3 | done |
| R5 Tests and CI | R4 | done |
| R6 Documentation | R5 | done |
| A1 Noisy functions | R6 | done |
| A2 Last step | A1 | done |
| A3 Steps of large problems | A2 | done |
| A4 Error at multiple roots | A3 | done |
| A5 Curves that go to infinity | A4 | done |
| A6 Slow iterative solver | A5 | done |
| A7 Wrong starting point of a curve | A6 | done |
| A8 Remove `fixed_point` | A7 | done |
| A9 Gaps in the tests | A8 | done |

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

## Fixes after the independent review

Where hompack has an error or a limitation, it is fixed here instead of repeated. The flaws that it
shares are listed in [hompack#3](https://github.com/HugoMVale/hompack/issues/3).

### R1 Correct results

- [x] Verify the solution at exactly `lam = 1`, with new Jacobians
- [x] Reject points that are not on the curve, or that need a turn of more than 60 degrees
- [x] Repeat the last step with half the size if the solution is not found
- [x] `fun` in the result

**Done when** none of the false successes of the review remains, no problem that was solved
correctly fails, and the steps are still those of hompack on the reference problems.

### R2 Sparse solvers

- [x] Direct solver: no fill-in from the added row
- [x] Iterative solver: scale the rows first (R5: only the rows)
- [x] Iterative solver: more accurate preconditioner if it does not converge, and limit of the total
  work
- [x] Limit of GMRES iterations with a large `restart`

**Done when** the examples of the review are solved fast, or fail fast, and the steps are still those
of hompack on the reference problems.

### R3 Robustness

- [x] Solutions that are far from `x0`: the default maximum step grows with the size of `x`
- [x] Steps that end at `lam < 0`
- [x] Very large unknowns, and equations in different units with the dense solver
- [x] Minor findings: `fun` called before `jac`, stored zeros of patterns in DIA format, callbacks
  that require the keyword, turns of 90 degrees, overflow warnings

**Done when** the examples of the review are solved, and the steps are still those of hompack on the
reference problems with its maximum step.

### R4 Scaling

- [x] `x_scale` in the three functions, and `fun_scale` in `root`
- [x] Tolerances, steps and arc length in scaled variables; results in the original units
- [x] Section on scaling in the guide, with an example that needs it

**Done when** a problem in any units, with the right scales, is solved with the same steps as in
natural units, for every kind of Jacobian and both linear solvers.

### R5 Tests and CI

- [x] Tests for the gaps found with mutations, also in the code of R1 to R4
- [x] Reference problem for the sparse solver whose steps have different lengths
- [x] CI with the newest versions of the dependencies, also every week

**Done when** the bugs that are still not detected, when planted, do not change results.

### R6 Documentation

- [x] Realistic promises about convergence
- [x] Page on scaling, right after the first steps
- [x] Parameter with a physical range, with a figure; turning points that can be missed
- [x] Noisy functions, functions with a limited domain, parameter studies
- [x] Evaluate the map of `track_curve` only for `lam` between -1 and 2
- [x] New benchmarks

**Done when** each point of the newcomer review is fixed or explained.

## Fixes after the audit before the release

### A1 Noisy functions

- [x] `fun_eps`, the relative precision of the function, for the steps of finite differences
- [x] Tests of noisy functions with finite differences, dense and sparse
- [x] Documentation: `fun_eps` is critical if the function contains numerical noise

**Done when** noisy functions are solved with the right `fun_eps`, and the steps without it are still those
of hompack on the reference problems.

### A2 Last step

- [x] The last step ends exactly at `lam = 1`, instead of going beyond and searching backwards
- [x] `track_curve` checks that the solution is on the curve, as for any other point
- [x] Tests of maps that are not defined beyond `lam = 1`
- [x] Reference data with the last steps of hompack, to compare the path before the last step

**Done when** a map that is NaN outside [0, 1] is solved, and the path before the last step is still that
of hompack.

### A3 Steps of large problems

- [x] The formula for the length of the steps takes into account how many unknowns change
- [x] Tests that the number of steps does not depend on the number of unknowns

**Done when** the number of steps of a system of equal equations does not depend on their number, and the
steps are still those of hompack on the reference problems.

### A4 Error at multiple roots

- [x] The error of the solution is estimated from the rate of convergence of the Newton steps
- [x] Tests of triple and fifth-order roots
- [x] Documentation: what accuracy to expect if the Jacobian is singular at the solution

**Done when** the reported tolerances are realistic at multiple roots, and nothing changes at the others.

### A5 Curves that go to infinity

- [x] The message of a failure says if `x` has become very large, and what to do
- [x] The guide explains this case, and no longer advises to change the starting point slightly first

**Done when** a user whose curve goes to infinity is told so, whatever the status.

### A6 Slow iterative solver

- [x] The preconditioner is improved if GMRES needs many iterations, and not only if it fails
- [x] Tests of the improvement, its limit, and its effect

**Done when** no problem of the audit needs hundreds of iterations for every system, and those in three
dimensions are as fast as before.

### A7 Wrong starting point of a curve

- [x] The documentation of `track_curve` says what happens if `x0` is not a solution at `lam = 0`
- [x] The message says to check `x0` if the corrector fails at the first step

**Done when** a user with a wrong `x0` is told to check it.

### A8 Remove `fixed_point`

- [x] `fixed_point` is removed, with its code in the homotopy map
- [x] The fixed-point test problems are solved with `root`, as `x - g(x)`
- [x] The documentation shows how to find a fixed point, and that the sign matters

**Done when** `root` takes the steps of `find_fixed_point` of hompack on the same problems, with the same
reference data.

### A9 Gaps in the tests

- [x] Tests of the backward error of equations whose terms are negligible

**Done when** the tests notice if this case is not treated, or treated wrongly.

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
| 2026-12-25 | In the sparse solver, rank loss is detected with an additional solve, not from the pivots | It is what hompack does, and it is cheaper and more reliable |
| 2026-12-25 | With `jac='jax'`, `fun` is compiled too, and again at every solve | Evaluating JAX functions without compiling them is slow; a cache could use outdated values of variables that `fun` reads |
| 2026-12-25 | With `jac='autograd'`, a function that returns an array of Python objects is an error | autograd would silently return a Jacobian of zeros |
| 2026-12-25 | The normal-flow and ODE methods, and `restart`, will not be implemented | Hugo: no need for them |
| 2026-12-25 | GMRES is included before 0.1 (changes Q4) | Hugo; a prototype solved Bratu 3D 15 times faster than the direct solver |
| 2026-12-25 | The iterative solver uses the reverse Cuthill-McKee order, and reuses the preconditioner | About 3 times faster than the first prototype in three dimensions |
| 2026-12-25 | The order for the direct solver is found with an incomplete factorization | The order is the same, and 4 s are saved for a 3D problem with 27,000 unknowns |
| 2026-12-25 | `linear_solver_options` exposes `drop_tol`, `fill_factor` and `restart` | Hugo: expert users may need to tune them; the name follows `tr_options` of SciPy |
| 2026-12-25 | Sphinx instead of MkDocs | It renders docstrings in the style of SciPy |
| 2026-12-26 | Flaws of hompack are fixed, not repeated | Hugo |
| 2026-12-26 | The solution is verified at exactly `lam = 1`; the evaluations are one to three more than in hompack | A point close to the curve and to `lam = 1` can be far from the solution |
| 2026-12-26 | `root` and `fixed_point` accept any verified solution; `track_curve` only one that is closer than the length of the last step | For a curve, a solution on another branch would be wrong |
| 2026-12-26 | A singular Jacobian at the solution can make the solve fail, for example if there is a continuum of solutions | The solution cannot be verified; hompack returns one of them |
| 2026-12-26 | The added row is scaled down to 1e-8 in the direct solver | It must not be a pivot early, which makes the factors dense |
| 2026-12-26 | The iterative solver makes its preconditioner more accurate when it repeatedly fails | hompack iterates for minutes on a problem with 100 unknowns, and fails |
| 2026-12-26 | The default maximum step is at least 5% of the norm of the current point | Otherwise, solutions farther than about 1000 cannot be reached |
| 2026-12-26 | At the starting point, `fun` and then a callable `jac` are evaluated in advance | `jac` tells whether the Jacobian is sparse. `fun` comes first as in SciPy, because it may store what `jac` needs |
| 2026-12-26 | `x_scale` and `fun_scale` are included before 0.1 | Hugo; mixed units were the main cause of failure in random tests |
| 2026-12-26 | The name is `fun_scale`, not `f_scale` | `f_scale` has another meaning in `least_squares` |
| 2026-12-26 | `track_curve` has no `fun_scale` | The size of `rho` does not change the curve |
| 2026-12-26 | The iterative solver scales only the rows | Scaling the columns too made no difference to the problems solved, and took 18% more iterations |
| 2026-12-26 | The map of `track_curve` is only evaluated for `lam` between -1 and 2 | It may not have a meaning elsewhere, and the iterations of the corrector can go very far |
| 2026-12-29 | `fun_eps` is given by the user, with double precision as the default. The noise is not estimated | Hugo: the user provides the function, and is responsible for knowing its noise |
| 2026-12-29 | The last step ends at `lam = 1`, unlike in hompack | More curves are solved, with fewer wrong branches and evaluations, and the map can be undefined beyond 1. Hugo: parity is not needed where there is a solid reason for a better approach |
| 2026-12-29 | The scale of the steps depends on the number of unknowns that change, found from the tangent, and not on `sqrt(n)` | With `sqrt(n)`, the steps are too long if only a few unknowns change, and more turning points are missed |
| 2026-12-29 | The error of the solution is estimated from the rate of convergence, and not only from the last Newton step | At a multiple root, the last step is much shorter than the error |
| 2026-12-29 | Curves that go to infinity get a hint in the message, and not a status of their own or an early stop | The hint is only very likely, and the original failure is useful. An early stop saves only 11% of the evaluations, and loses large solutions in units that are not scaled |
| 2026-12-29 | The preconditioner is improved after more than 100 GMRES iterations | Some solves needed hundreds of iterations for every system. A threshold of 30 makes large problems in three dimensions slower |
| 2026-12-31 | `track_curve` neither checks nor corrects `x0`, but a failure of the first step gets a hint | Whether `rho(0, x0)` is small depends on its units. Newton steps at `lam = 0` could silently choose another solution, and hide a mistake of the user |
| 2026-12-31 | `fixed_point` is removed; fixed points are found with `root`, as zeros of `x - g(x)` | Hugo: it is redundant. The curve and the steps are the same, but only with this sign, so the documentation says so |
