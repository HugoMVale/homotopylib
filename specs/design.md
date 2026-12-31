# homotopylib: design

Status: **approved**; kept up to date with the implementation. Progress is tracked in [PLAN.md](PLAN.md).
The questions marked **[Q1]** to **[Q5]** have been answered; see
[section 9](#9-answered-questions).

## 1. Scope

A pure-Python implementation, on NumPy and SciPy only, of two solvers of
[hompack](https://github.com/HugoMVale/hompack):

| Solver | Jacobian | Corrector |
|:--|:--|:--|
| `qf` | dense | quasi-Newton: QR factorization kept current with Broyden updates |
| `qs` | sparse | Newton: a new Jacobian and sparse LU at every iteration |

Despite its name, `qs` is not quasi-Newton. Both solvers share the predictor, the step-size
control and the search for the point at `lambda = 1`; they differ only in linear algebra and
corrector.

The reference is the current modern Fortran code, not HOMPACK90. Zeros and
user-defined homotopies are covered. Fixed points need no function of their own (section 3).

**Out of scope:** the normal-flow and ODE methods, `restart`, and complex unknowns.

## 2. Feasibility results

Before writing this document, a throwaway prototype (not in this repo) was compared with the
`hompack` 0.3.0 wheel, on 2 cores with Python 3.13, NumPy 2.5.5 and SciPy 1.18.1.

**Same path.** On 12 problems with analytical Jacobians, the number of steps and of Jacobian
evaluations were identical, and the solutions agreed to about 1e-14. They include Brown,
Watson, the fold problem with two turning points (520 steps, 1049 Jacobians) and Bratu in 2D
and 3D. Step-for-step agreement is therefore a realistic acceptance test, not just agreement
of the solutions.

**Speed.** Time per solve, in ms:

| Problem | n | Prototype | hompack 0.3.0 |
|:--|--:|--:|--:|
| Brown, dense | 5 | 2.3 | 1.0 |
| Watson, dense, 273 steps | 10 | 82 | 28 |
| tanh network, dense | 200 | 30 | 61 |
| tanh network, dense | 800 | 1000 | 5500 |
| Fold, sparse, 520 steps | 100 | 640 to 1210 | 210 to 310 |
| Bratu 2D, sparse | 22500 | 6560 | 6660 |
| Bratu 3D, sparse | 8000 | 14500 | 20900 |

- For small `n`, interpreter overhead costs a factor of 2 to 4. User functions written in
  Python are included in both columns.
- For large dense `n`, Python is faster. The wheel does not link to an external BLAS, so this
  mostly compares BLAS libraries, not implementations.
- Large timings are single runs on a shared machine. Read them as "comparable", not as
  precise ratios.

## 3. Public API

```python
root(fun, x0, args=(), *, jac=None, jac_sparsity=None, fun_eps=None, x_scale=None, fun_scale=None,
     linear_solver='direct', linear_solver_options=None, rtol=1e-10, atol=1e-10,
     maxiter=1000, callback=None, track_rtol=None, track_atol=None,
     min_step=None, max_step=None, min_factor=0.1, max_factor=7.0) -> OptimizeResult

track_curve(rho, x0, args=(), *, ...same keywords, except fun_scale...) -> OptimizeResult
```

- `root` solves `fun(x, *args) = 0`.
- There is no counterpart of `find_fixed_point` of hompack-python. A fixed point of `g` is a zero of
  `x - g(x)`, for which `root` follows exactly the same curve. The sign matters: `g(x) - x` gives
  another curve, which often does not reach the solution, so the documentation shows the right form.
- `track_curve` follows `rho(lam, x, *args) = 0` from `(0, x0)` to `lam = 1`. Its Jacobian
  returns the pair `(drho_dlam, drho_dx)`, as in hompack-python.
- The function names follow SciPy, not hompack-python **[Q2]**.

### Differences from hompack-python

| hompack-python | homotopylib | Reason |
|:--|:--|:--|
| `rho(a, lambda_, x)` with vector `a` | `rho(lam, x, *args)` | SciPy's `args`; only the ODE method needs to know `a` |
| `options=QuasiNewtonOptions(...)` | flat keywords | as in `least_squares`; maps directly to `scipy.optimize.root(..., options={})` |
| `hmin`, `hmax`, `bmin`, `bmax` | `min_step`, `max_step`, `min_factor`, `max_factor` | descriptive names |
| `max_steps`, `Result.steps` | `maxiter`, `nit` | SciPy names |
| `callback(step)` | `callback(intermediate_result)` | as in `minimize`; `StopIteration` stops the solve |
| `method=` | absent | there is only one method |
| a sparse `jac` needs `jac_sparsity` | not needed | see section 5 |

### Result

`scipy.optimize.OptimizeResult` with `x`, `fun`, `success`, `status`, `message`, `nit`, `nfev`,
`njev`, `lam`, `arc_length`, and the `rtol` and `atol` in effect.

- `status` is an `int`: 0 for success, negative for failures. Each failure of hompack keeps
  its own code: step limit (-1), lost curve (-2), rank loss (-3), corrector failure (-4),
  non-finite value (-5), stopped by the callback (-6) and linear system not solved (-7).
- `nfev` includes the evaluations made for finite differences, as in hompack.
- Numerical failures are reported in the result. Invalid arguments raise. Exceptions raised by
  user functions propagate unchanged.
- If the tolerances are unattainable, they are raised, the solve goes on, and an
  `OptimizeWarning` is issued. hompack-python does the same with its own warning class.

## 4. Jacobians

| `jac` | Meaning |
|:--|:--|
| `None` or `'2-point'` | forward differences, with the same steps as hompack unless `fun_eps` is given |
| `'3-point'` | central differences: more accurate, twice the cost |
| `'cs'` | complex step: near machine precision, for analytic functions that accept complex input; an error if they return real numbers |
| callable | user function, returning a dense or sparse matrix |
| `'jax'`, `'autograd'` | automatic differentiation (below) |

The solver core only ever sees "evaluate the Jacobian at this point". Differentiation lives in
separate modules, so the core never depends on an AD library.

### Precision of the function

The relative step of finite differences is `fun_eps**(1/2)` for `'2-point'` and `fun_eps**(1/3)` for
`'3-point'`, where `fun_eps` is the relative precision of the values of the function. The default is that
of double precision. For a noisy function, it gives a huge Jacobian, and thus Newton steps so short
that the verification at `lam = 1` can accept a wrong solution.

- **The user gives `fun_eps`.** The user provides the function, and is responsible for knowing its noise.
  The solver neither estimates it nor derives it from the tolerances, so the documentation must say
  that `fun_eps` is critical for noisy functions. It is the `epsfcn` of MINPACK.
- It is an error to give `fun_eps` with other kinds of Jacobian, where it would be ignored.
- The step in `lam` is at most 0.25, so that one-sided differences stay in [0, 1] for any `fun_eps`.

### Automatic differentiation

NumPy and SciPy cannot differentiate a function themselves, so AD needs a library that the
*user's function* is written for **[Q1]**:

1. **Any AD tool works through a callable**, with nothing to install or configure here:
   `root(f, x0, jac=jax.jacfwd(f))`. Tested in the prototype with JAX and autograd,
   on the Watson problem only: same steps as with the analytical Jacobian.
2. **`jac='jax'` and `jac='autograd'`** as a convenience. The library is imported only when
   requested, and is never a required dependency. This adds what a user would otherwise have to
   write: compilation (JAX), joint derivatives in `(lam, x)` for `track_curve`, and
   compressed sparse Jacobians if `jac_sparsity` is given.
3. **No silent guessing.** AD is used only when asked for. If the function does not support it
   (JAX rejects plain NumPy code), the error says so. Falling back to finite differences
   unannounced would hide a loss of accuracy.

**Precision.** JAX uses 32-bit floats by default. In the prototype this did *not* fail: the
solve reported success at `rtol=1e-10` with only about 7 correct digits. `jac='jax'` will
therefore raise an error if 64-bit mode is off, and any function returning `float32` will
trigger a warning. The user's global JAX settings are never changed.

### Sparse derivatives

With `jac_sparsity`, columns that share no row are grouped, and each group costs one function
evaluation (finite differences) or one directional derivative (JAX). On a 2D grid with 10,000
unknowns, 5 directional derivatives gave the exact Jacobian in the prototype.

SciPy has these tools in `scipy.optimize._numdiff`, but that module is private and can change
without notice. A small module of our own is used instead, to be replaced by SciPy's if the
code is integrated there.

## 5. Linear algebra

### Dense

- `scipy.linalg.qr` for new factorizations.
- `scipy.linalg.qr_update` for Broyden updates and for replacing the last row, instead of
  porting the Givens rotations. It took 58 µs instead of 1141 µs for a new factorization at
  `n = 201`. Below about `n = 50` it brings little, but costs only a few microseconds.
- After 500 chained updates the relative error was 6e-15, so no periodic refactorization is
  needed beyond the one that the algorithm already does at every step.

### Sparse

- `scipy.sparse.linalg.splu` (SuperLU) replaces the LU and ordering code of hompack, about
  1100 lines of Fortran.
- The system is the Jacobian with one dense row and one dense column added, as in hompack.
  Letting SuperLU order this matrix anew each time was up to 3.5 times slower than hompack.
  **Computing the ordering once, for the Jacobian without the added row and column, and
  reusing it** removed the difference on large 2D problems.
- The cached ordering affects only speed, never correctness: any permutation is valid. It is
  recomputed if the sparsity pattern changes. This is why a `jac` that returns sparse matrices
  does not need `jac_sparsity`.
- The added row is scaled down to 1e-8. If it became a pivot early, the factors would be dense:
  in one dimension, a solve with 10,000 unknowns took 18 s instead of 0.3 s. It is now chosen
  only if the Jacobian is nearly singular, as at a fold.
- Diagonal pivots are preferred, to limit fill-in. The backward error of each solution is
  checked, and the matrix is factorized again with full partial pivoting if it is too large.
  If that does not help either, the step size is reduced, and status -7 is the last resort.

**Rank loss.** SuperLU raised no error for a matrix singular to working precision (condition
estimate 1e17), so its exception alone is not enough. As in hompack, the system is solved once more, for a right-hand side
without any structure: a very large solution reveals a matrix that is singular to working
precision. This costs a few percent of a factorization, much less than a formal condition
estimate, and does not depend on the scale of the equations or of the unknowns.

### Iterative

The cost of a sparse LU factorization grows fast in three dimensions. As in hompack,
`linear_solver='iterative'` selects GMRES with an incomplete factorization, for problems whose
factors take too much time or memory.

**Preconditioner.** hompack uses ILU(0), which SciPy does not have, and which would be slow in pure
Python. SciPy's `spilu` drops small elements instead of following a fixed pattern. It is applied to
the augmented matrix after:

- ordering it with the reverse Cuthill-McKee method, which suits incomplete factors better than the
  minimum-degree order of the direct solver;
- scaling its rows, so that the units of the equations do not matter. Scaling the columns too brings
  nothing, because `spilu` compares elements with others of the same column.

The factorization is reused for the next matrices until the iterations increase by about half. A
typical solve needs 4 factorizations instead of 35.

**Iterations.** `scipy.sparse.linalg.gmres` is used as it is. It does not detect stagnation, unlike
the one of hompack, so a limit plays that role: 5 times what the last point of the curve needed, and
at least 100. If it is exceeded, the step size is reduced and the limit is doubled, up to 1000.
If this limit is exceeded too, the factorization is not accurate enough for the problem:
`fill_factor` is doubled and `drop_tol` is divided by 10. This happens up to three times, and then
the solve ends with status -7. hompack has a fixed preconditioner, and no limit of the total work.

The factorization is also improved if a system converges, but needs more than 100 iterations.
Otherwise, a solve could need hundreds of iterations for every system. A network of 3,600 unknowns,
with conductances over 10 decades, took 32 s instead of 0.7 s. A lower threshold would be reached by
large problems in three dimensions, whose factors are expensive: with 30, Bratu 3D with 125,000 unknowns
takes 45 s instead of 9.5 s.

**Speed**, complete solves in seconds, 2 cores:

| Problem | n | Direct | Iterative | hompack, iterative |
|:--|--:|--:|--:|--:|
| Bratu 3D | 8,000 | 15.4 | 0.5 | 0.3 |
| Bratu 3D, non-symmetric | 8,000 | 6.7 | 0.5 | 0.3 |
| Bratu 3D | 27,000 | not run | 3.4 | 1.6 |
| Bratu 2D | 22,500 | 6.5 | 5.6 | 8.4 |

The direct solver stays the default. The iterative one can fail, and may not detect a loss of rank;
both are also true in hompack. Expert users can tune `drop_tol`, `fill_factor` and
`restart` with `linear_solver_options`, because the best values depend on the problem. The name and
the dictionary follow `tr_solver` and `tr_options` of `scipy.optimize.least_squares`; unlike there,
options that would be ignored are an error. The other parameters of `spilu` and GMRES are not
exposed: the step-size control and the ordering depend on them.

### Verification of points and solutions

The steps along the curve are those of hompack, except for the last one, and for their maximum length
(see below). These
checks are not in hompack, which can
report success at a wrong point ([hompack#3](https://github.com/HugoMVale/hompack/issues/3)).

**Points of the curve.** A step is repeated with half the size if

- the line to the new point makes more than 60 degrees with the tangent. The tangent may turn
  by 60 degrees at most in a step, so the curve cannot reach such a point;
- `lam` becomes negative, unless it was decreasing before and after the step. Otherwise the step was
  too long, which happens if the function returns large numbers;
- the new point is farther from the curve than 10 times the tolerance (dense solver only). The
  corrector stops when its steps are short, but they come from an approximate Jacobian. The new
  Jacobian for the tangent gives the true distance at almost no cost.

**Solution.** hompack goes beyond `lam = 1`, and then searches backwards along the curve. Here, the
last step ends at `lam = 1`, which is a departure from hompack:

1. If the prediction of a step has `lam >= 1`, the step is shortened until the prediction has
   `lam = 1`. The same cubic is used, so the error is that of any other prediction, O(h^4).
2. `lam` is set to exactly 1, and `x` is corrected with Newton steps, each with a new Jacobian, until
   they are shorter than the tolerance. A criterion based on the distance to the curve would not
   bound the error of `x`: with `1e-10 * f(x)`, the curve is nearly parallel to the hyperplane
   `lam = 1`. The map is not computed from `x - x0 + lam * (...)` there, but as `fun(x)`, whose
   digits would otherwise be lost if it is small.
3. For `track_curve`, the solution must be on the same curve: closer to the prediction than the length
   of the step, within 60 degrees of the tangent, with a turn of 60 degrees at most, and with `lam`
   increasing. For the others, any solution is good.

If the corrector takes a point with `lam < 1` beyond 1, the search starts from there.

- The error is not the last Newton step, but the sum of those that would follow if they decrease at the
  same rate: `step * max(1, rate/(1 - rate))`. At a normal solution, the convergence is quadratic, and
  this is the last step. At a root of multiplicity `m`, the rate is `1 - 1/m`, and the error is `m - 1`
  times the last step. With finite differences, the steps become too short when the root is closer than
  the difference step, and the error can still be underestimated: at triple roots, typically 3 times,
  instead of 12 (`'2-point'`) and 44 (`'3-point'`) with the last step, but up to 33 with `'2-point'`.
- The search stops if the rate is above 0.95 and the solution is as accurate as the curve, because more
  steps would hardly change it. If it is less accurate, the search goes on, because the convergence can
  be slow only for a while, for example close to another solution.
- If the steps stop decreasing, the function is noisy or the Jacobian is singular. The solution is
  accepted, with increased tolerances and a warning, if it is as accurate as the curve.
- If the solution is not found, the step is repeated with half the size. The last point is thus
  always on the curve.

Compared with the search of hompack followed by the same Newton steps, on 1000 random curves with many
turning points whose right solution is known:

| Dense solver, default tolerances | Right | Wrong branch | Failed |
|:--|--:|--:|--:|
| Search beyond `lam = 1` | 957 | 37 | 6 |
| Last step to `lam = 1` | 980 | 7 | 13 |
| The same, with a map that is NaN outside [0, 1] | 984 | 7 | 9 |

`root` solves 373 instead of 332 of 800 random problems, and the reference problems need fewer
evaluations. The map does not have to be defined beyond `lam = 1`. With the search, such maps failed
at `lam = 1 - 1e-16`, unless a rounding error led exactly to 1.

### Scale of the problem

- **Scales of the user.** The homotopy map adds `fun` to `x`, and the steps and errors are norms of
  `(lam, x)`, so the curve and the control of the steps depend on the units. With `x_scale` and
  `fun_scale`, everything is computed with `x / x_scale` and `fun / fun_scale`. Only `Homotopy` knows
  the original variables, so all the kinds of Jacobian and both solvers work without changes. For
  curves, the size of `rho` does not matter, because the equations are scaled in the linear algebra.

  The scales are constant. Scales that follow the Jacobian, as `x_scale='jac'` of `least_squares`,
  would change the curve along the way. `fun_scale` is not called `f_scale`, which has another
  meaning in `least_squares`.
- **Length of the steps.** In hompack, a step is not longer than `max(1, 0.1*sqrt(n))`, so 1000
  steps cannot reach a solution at a distance of 1100. Here, the default also allows 5% of the norm
  of the current point. This solves far more problems (1349 instead of 876, of 1500 random ones in
  different units), with a quarter of the steps. With 10%, more turns of winding curves were jumped
  over. An explicit `max_step` is absolute, and gives the steps of hompack if it is
  `max(1, 0.1*sqrt(n))`.
  The longer steps are not spent on `lam`: its change is limited as in hompack.
- **Number of unknowns.** The formula for the length of the next step has two constants, the ideal
  error and the smallest curvature, that assume a curve with a length of about one. If `m` unknowns
  change together, the curve is `sqrt(m)` times longer, and less curved. hompack only takes this into
  account in the maximum step, so its steps are too short for large problems: 60 instead of 13 for a
  tridiagonal one with 100,000 unknowns. Here, the constants are scaled with
  `max(1, 0.1/max(abs(yp)))`, where `yp` is the unit tangent. It is `0.1*sqrt(m)` if `m` unknowns
  change equally.

  `sqrt(n)` would be simpler, but too large if only a few of the unknowns change. With 10,000
  unknowns, of which one follows a random curve with many turning points, 185 of 200 curves were
  then solved correctly, instead of 197.
- **Range of `lam`.** The map of `track_curve` is only evaluated for `lam` between -1 and 2. The
  iterations of the corrector can go much farther, to 4760 in an example. The step is then repeated
  with half the size, as if the corrector had failed.
- **Units.** The rows of the dense matrix are divided by their largest element, as those of the
  sparse one. Pivots are compared with the size of their column to detect a loss of rank.
- **Smallest step.** It is relative to the size of `x` too, because a shorter one would not change
  very large unknowns.

## 6. Code structure

```
src/homotopylib/
    __init__.py       public names
    _solve.py         root, track_curve: validation and docstrings
    _tracker.py       predictor, step-size control, main loop, search for lambda = 1
    _homotopy.py      builds the map and its Jacobian for both problem types; counters
    _dense.py         QR backend and quasi-Newton corrector (qf)
    _sparse.py        LU and GMRES backends, and Newton corrector (qs)
    _numdiff.py       finite differences, complex step, column grouping
    _autodiff.py      optional JAX and autograd adapters
    _numerics.py      norm, interpolation and other small helpers
    _result.py        status codes and messages
    _typing.py        type aliases
tests/                pytest suite, with reference data generated by hompack
benchmarks/           comparison with hompack; not part of the test suite
docs/                 documentation for users, and notes for SciPy
specs/                this file, and the plan
```

The tracker talks to the backends through a small typed `Protocol` with four operations:
tangent at a point, distance from there to the curve, correction of a prediction, and one Newton step
at `lam = 1`. State lives in local objects, so concurrent and nested solves are safe.

`scipy.optimize.brentq` finds where the prediction has `lam = 1`.

## 7. Tooling

Same conventions as hompack-python where they apply:

- Python 3.12 or newer; `uv`; `src/` layout; pure-Python wheel.
- Ruff for linting and formatting, line length 90, NumPy docstring rules.
- Pyrefly on `src` and `tests`, with `scipy-stubs` as a development dependency if needed.
- pytest with doctests. CI on the oldest and newest supported Python, with the lowest and
  highest versions of the dependencies.
- Sphinx documentation, with numpydoc. MkDocs, the first choice, does not render the docstring
  conventions of SciPy (`:math:`, `:doi:`, references).

## 8. Testing and SciPy readiness

1. **Parity.** Evaluation counts and arc length before the last step, and solution, compared with
   hompack, on the problems of its Fortran test suite. The last step is different (section 5). Reference values are stored in the repo, with the script
   that generates them, so the tests need no Fortran.
2. **Failures.** Every status code reached by at least one test.
3. **Contract.** Argument validation, exceptions, callbacks, copies of arrays, threads, nested
   solves.
4. **Jacobians.** Every `jac` option gives the same solution, with exact evaluation counts.

For SciPy: private modules with a leading underscore, no dependency beyond NumPy and SciPy, and
flat options, so that `scipy.optimize.root(method='...')` could call the solver with a thin
wrapper. The licence is MIT, like hompack; SciPy is under BSD-3-Clause, so the terms for code
contributed there would be settled at that point **[Q3]**.

## 9. Answered questions

Answered by Hugo on 2026-12-25.

| | Question | Decision |
|:--|:--|:--|
| **Q1** | Form of AD support | Any AD tool through a callable, plus opt-in `'jax'` and `'autograd'` |
| **Q2** | Function names | `root`, `track_curve`; `fixed_point` was removed on 2026-12-31 (section 3) |
| **Q3** | Licence | MIT, the same as hompack |
| **Q4** | GMRES option of `qs` | First after 0.1; later the same day, before 0.1 (section 5) |
| **Q5** | Factor of 2 to 4 below Fortran for small, cheap problems | Accepted; stay pure Python |
