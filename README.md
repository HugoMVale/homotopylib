# homotopylib

[![Test](https://github.com/HugoMVale/homotopylib/actions/workflows/test.yml/badge.svg)](https://github.com/HugoMVale/homotopylib/actions/workflows/test.yml)
[![codecov](https://codecov.io/gh/HugoMVale/homotopylib/graph/badge.svg)](https://codecov.io/gh/HugoMVale/homotopylib)

Globally convergent homotopy methods for systems of nonlinear equations, in Python, with NumPy and
SciPy.

Methods like Newton's need a starting point close to the solution. A homotopy method follows a curve
instead, from a problem with a known solution to the one of interest. This is slower, but it can
succeed from starting points that are far from the solution.

| Function | Problem |
|:--|:--|
| `root` | `f(x) = 0` |
| `track_curve` | `rho(lam, x) = 0`, from `lam = 0` to `lam = 1` |

## Installation

```sh
pip install homotopylib
```

## Example

```python
import numpy as np

from homotopylib import root


def fun(x):
    return [x[0] + 0.5 * (x[0] - x[1]) ** 3 - 1.0, 0.5 * (x[1] - x[0]) ** 3 + x[1]]


sol = root(fun, x0=[0.0, 0.0])
print(sol.success, np.round(sol.x, 6))  # True [0.841164 0.158836]
```

## Features

- Interface in the style of `scipy.optimize`.
- Jacobian by finite differences, complex step, automatic differentiation with JAX or autograd, or
  your own function.
- Scales for unknowns and equations with different units.
- Dense and sparse Jacobians. Sparse linear systems are solved with a direct or an iterative method.
- Only NumPy and SciPy are required.

The methods are those of the `qf` and `qs` solvers of the Fortran library
[hompack](https://github.com/HugoMVale/hompack), with additional checks of the solution. For small and
cheap problems, the [Python bindings](https://github.com/HugoMVale/hompack-python) to that library are
2 to 4 times faster.

## Documentation

The [documentation](https://hugomvale.github.io/homotopylib/) has a user guide, which explains how to
scale a problem, choose the Jacobian, solve large problems, and what to do when a solve fails. It also
has the API reference.

## Licence

MIT
