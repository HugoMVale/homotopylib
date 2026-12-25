# homotopylib

Globally convergent homotopy methods for nonlinear systems, in Python, with NumPy and SciPy.

A Python counterpart of the `qf` and `qs` solvers of the Fortran library
[hompack](https://github.com/HugoMVale/hompack).

**Under development.** Only dense problems with an analytical Jacobian can be solved so far:

```python
import numpy as np

from homotopylib import root

sol = root(lambda x: x**3 - 8.0, x0=[0.0], jac=lambda x: np.diag(3 * x**2))
print(sol.success, sol.x)  # True [2.]
```

See the [design](docs/design.md) and the
[plan](PLAN.md).

## Licence

MIT
