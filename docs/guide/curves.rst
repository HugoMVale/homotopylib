Following your own curve
========================

`~homotopylib.track_curve` follows the solutions of :math:`\rho(\lambda, x) = 0` for a function
of your choice. There are two reasons to use it:

- the parameter has a meaning, and the solutions in between are of interest;
- a homotopy that is made for the problem is easier to follow than the general one of
  `~homotopylib.root`.

The solution at :math:`\lambda = 0` must be known. It is not checked: with a wrong one, the solve
usually fails at the first step, or it can follow another curve.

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

.. warning::

   ``success`` means that the solver has found a solution at :math:`\lambda = 1`, not that it has
   seen every detail of the curve. A long step can jump over turning points. If they matter, solve
   again with a smaller ``max_step``, until the curve no longer changes.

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

A parameter with a physical range
---------------------------------

The parameter must go from 0 to 1. Any other range can be converted to it. As an example, this is
the temperature of an adiabatic reactor as a function of the residence time :math:`\tau`, from 0.01
to 10 s. The range covers several orders of magnitude, so its logarithm is a better choice:

>>> from homotopylib import root
>>> def balance(T, tau):
...     k = 1e7*np.exp(-6000/T)
...     return T - 300 - 250*k*tau/(1 + k*tau)
>>> tau_0, tau_1 = 0.01, 10.0
>>> def residence_time(lam):
...     return tau_0*(tau_1/tau_0)**lam

The solution at the start of the range comes from `~homotopylib.root`. The callback does not
receive the starting point. The last point that it receives is the solution at the end:

>>> start = root(balance, 300.0, args=(tau_0,), x_scale=100)
>>> points = [(0.0, start.x[0])]
>>> sol = track_curve(lambda lam, T: balance(T, residence_time(lam)), start.x,
...                   x_scale=100, max_step=0.1,
...                   callback=lambda step: points.append((step.lam, step.x[0])))
>>> sol.success
True
>>> lam, T = np.array(points).T
>>> tau = residence_time(lam)
>>> turns = np.flatnonzero(np.diff(np.sign(np.diff(tau)))) + 1
>>> [f"{tau[i]:.2f} s, {T[i]:.0f} K" for i in turns]
['1.21 s, 320 K', '0.07 s, 503 K']

The reactor ignites if the residence time increases above 1.2 s, and is extinguished if it then
decreases below 0.07 s:

.. figure:: ../_static/ignition.svg
   :alt: Temperature against residence time, an S-shaped curve with two turning points.
   :width: 80%

   Points of the curve, and the two turning points.

With ``x_scale=250`` and the default ``max_step``, the solver only takes 3 steps. It finds the same
solution at 10 s, but none of the turning points.

Limits of the parameter
-----------------------

The last step ends exactly at :math:`\lambda = 1`, so ``rho`` does not have to be defined beyond it.
However, the iterations that return to the curve can leave the interval from 0 to 1. ``rho`` is only
evaluated for :math:`-1 \le \lambda \le 2`. Where it is not defined, it must return NaN; the solver
then tries a shorter step. The approximations of the Jacobian do not leave the interval from 0 to 1,
unless the point itself is outside.
