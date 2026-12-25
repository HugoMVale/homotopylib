Following your own curve
========================

`~homotopylib.track_curve` follows the solutions of :math:`\rho(\lambda, x) = 0` for a function
of your choice. There are two reasons to use it:

- the parameter has a meaning, and the solutions in between are of interest;
- a homotopy that is made for the problem is easier to follow than the general one of
  `~homotopylib.root`.

The solution at :math:`\lambda = 0` must be known.

Example: ignition of a reaction
-------------------------------

The temperature rise :math:`x` of a reactor satisfies

.. math:: x = \lambda \, \delta \, \exp\!\left(\frac{x}{1 + \varepsilon x}\right)

where :math:`\lambda \delta` is the rate of heat release. Without reaction, at
:math:`\lambda = 0`, the solution is :math:`x = 0`. The curve has two turning points: between
them, there are three solutions for the same :math:`\lambda`.

>>> import numpy as np
>>> from homotopylib import track_curve
>>> def rho(lam, x, delta, epsilon):
...     return x - lam*delta*np.exp(x/(1 + epsilon*x))
>>> points = []
>>> sol = track_curve(rho, 0.0, args=(0.8, 0.2), max_step=0.5,
...                   callback=lambda step: points.append((step.lam, step.x[0])))
>>> sol.success
True
>>> lam, x = np.array(points).T

The turning points are where :math:`\lambda` stops increasing or decreasing:

>>> turns = np.flatnonzero(np.diff(np.sign(np.diff(lam)))) + 1
>>> len(turns)
2

A method that only increases :math:`\lambda` in small steps would fail at the first one.

The points passed to the callback satisfy the tolerances ``track_rtol`` and ``track_atol``,
which are looser than those of the final solution. Reduce them if the points themselves are of
interest, and reduce ``max_step`` to get more of them.

The Jacobian of a curve
-----------------------

A function ``jac`` returns the derivatives with respect to :math:`\lambda` and to :math:`x`, as
a tuple:

>>> def jac(lam, x, delta, epsilon):
...     rate = delta*np.exp(x/(1 + epsilon*x))
...     return -rate, 1 - lam*rate/(1 + epsilon*x)**2
>>> sol = track_curve(rho, 0.0, args=(0.8, 0.2), jac=jac)
>>> sol.success
True

All other choices of ``jac`` work too, as described in :doc:`jacobian`.

Limits of the parameter
-----------------------

The last step usually passes :math:`\lambda = 1`, so ``rho`` must be defined slightly above
it. The approximations of the Jacobian do not evaluate ``rho`` farther outside the interval
from 0 to 1.
