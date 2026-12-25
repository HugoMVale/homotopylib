# Notes for an integration in SciPy

What would have to change if the solvers were proposed for `scipy.optimize`. Nothing here is decided;
the requirements of SciPy should be checked again at that time.

## Before writing code

- New features are discussed with the maintainers first. The case to make is that SciPy has no
  globally convergent solver for systems of equations: all methods of `scipy.optimize.root` need a
  good starting point.
- Licence: SciPy is under BSD-3-Clause, and homotopylib under MIT. Hugo is the author, and can
  contribute the code under the terms of SciPy. The origin of the algorithms (HOMPACK and HOMPACK90)
  should be stated.

## Interface

- The natural place is `root(fun, x0, args, method='homotopy', jac=..., options={...})`. The keywords
  of `homotopylib.root` are flat, so that they can become the `options`.
- `scipy.optimize.root` passes `tol` and `callback`. `tol` would set `rtol` and `atol`. The present
  callbacks of `root` are called with `(x, f)`, which should be compared with our
  `callback(intermediate_result)`.
- `root` accepts `jac=True`, for functions that return the value and the Jacobian. We do not.
- `root` accepts `x0` of any shape, and we only accept vectors.
- `track_curve` has no counterpart in SciPy, and would need a separate discussion. The solver can be
  proposed without it.

## Code to replace

| Here | In SciPy |
|:--|:--|
| `_numdiff.py` | `scipy.optimize._numdiff.approx_derivative` and `group_columns` |
| `_result.py`: message texts | the conventions of `root` |
| `_autodiff.py` | nothing: SciPy does not depend on AD libraries, and a callable `jac` is enough |

The rule that keeps `lam` between 0 and 1 (`unit_interval` in `_numdiff.py`) corresponds to the
argument `bounds` of `approx_derivative`.

## Code to keep

`_tracker.py`, `_dense.py`, `_sparse.py`, `_homotopy.py` and `_numerics.py` only use public functions
of NumPy and SciPy.

## Tests

The parity data (`tests/reference/hompack.json`) do not need hompack at run time, so the tests can be
moved as they are. `watson_10` is sensitive to rounding errors, and is better left out.
