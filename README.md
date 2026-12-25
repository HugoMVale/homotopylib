# homotopylib

Globally convergent homotopy methods for systems of nonlinear equations, in Python, with NumPy and
SciPy.

Methods like Newton's need a starting point close to the solution. A homotopy method follows a curve
instead, from a problem with a known solution to the one of interest. This is slower, but under mild
conditions it succeeds from almost any starting point.

| Function | Problem |
|:--|:--|
| `root` | `f(x) = 0` |
| `fixed_point` | `f(x) = x` |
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
- Dense and sparse Jacobians. Sparse linear systems are solved with a direct or an iterative method.
- Only NumPy and SciPy are required.

It is a Python counterpart of the `qf` and `qs` solvers of the Fortran library
[hompack](https://github.com/HugoMVale/hompack), and takes the same steps. For small and cheap
problems, the [Python bindings](https://github.com/HugoMVale/hompack-python) to that library are 2 to
3 times faster.

## Documentation

The [documentation](https://hugomvale.github.io/homotopylib/) has a user guide, which explains how to choose
the Jacobian, how to solve large problems, and what to do when a solve fails, and the API reference.

## Licence

MIT
