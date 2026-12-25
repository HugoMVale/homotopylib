# homotopylib

Globally convergent homotopy methods for nonlinear systems, in Python, with NumPy and SciPy.

A Python counterpart of the `qf` and `qs` solvers of the Fortran library
[hompack](https://github.com/HugoMVale/hompack).

**Under development.** The solvers work, but benchmarks and documentation are still missing:

```python
import numpy as np

from homotopylib import root


def fun(x):
    return [x[0] + 0.5 * (x[0] - x[1]) ** 3 - 1.0, 0.5 * (x[1] - x[0]) ** 3 + x[1]]


sol = root(fun, x0=[0.0, 0.0])
print(sol.success, np.round(sol.x, 6))  # True [0.841164 0.158836]
```

There are also `fixed_point`, and `track_curve` for homotopy maps of your own. The Jacobian
is optional: without it, finite differences are used. For large problems, it can be sparse. It can also
come from automatic differentiation, with `jac="jax"` or `jac="autograd"`.

See the [design](docs/design.md) and the [plan](PLAN.md).

## Licence

MIT
