Units and scaling
=================

The solver adds up all unknowns to measure steps and errors, and the homotopy map adds ``fun``
to ``x``. If these numbers have very different sizes, for example because of their units, only
the largest ones count. **This is the most common reason for failures.** If all unknowns and
equations are already of the order of one, there is nothing to do.

Consider a stirred tank with an exothermic reaction. The unknowns are the concentration, in
mol/m³, and the temperature, in K. The equations are the balances of mass, in mol/s, and of
energy, in W:

>>> import numpy as np
>>> from homotopylib import root
>>> def balances(x):
...     c, T = x
...     rate = 1e6*np.exp(-6000/T)*c
...     return [1e-3*(c - 1000) + rate, 1e3*(T - 300) - 2e5*rate]
>>> with np.errstate(all="ignore"):
...     sol = root(balances, [1000, 300])
>>> sol.success
False

Give the typical size of each unknown in ``x_scale``, and that of the terms of each equation in
``fun_scale``:

>>> sol = root(balances, [1000, 300], x_scale=[1000, 100], fun_scale=[1, 1e5])
>>> sol.success
True
>>> np.round(sol.x, 2)
array([1.6000e-01, 4.9997e+02])

The solution is in the original units. This problem has a single solution, but
`scipy.optimize.root` does not find it with its default method, even if the equations are scaled.

How to choose the scales
------------------------

Orders of magnitude are enough.

- **For an unknown**, take how much it can change between the starting point and the solution.
  For the temperature above, this is 100 or 200 K, and not its value of 300 K.
- **For an equation**, take how much it changes if the unknowns change by their scales. If the
  concentration changes by 1000 mol/m³, the flow term of the first balance changes by 1 mol/s. If
  the temperature changes by 100 K, that of the second one changes by 1e5 W.

A number can be given instead of an array, if it is the same for all elements.

What else depends on the scales
-------------------------------

The solver works with ``x / x_scale``. All its settings refer to this, and not to ``x``: the
tolerances ``rtol`` and ``atol``, the length of the steps, ``max_step``, and ``arc_length`` in the
result. With the scales above and ``atol=1e-10``, an error of 1e-8 K in the temperature is
acceptable.

`~homotopylib.track_curve` has only ``x_scale``, because the size of ``rho`` does not change its
curve. For a fixed point, written as ``x - g(x)``, the equations have the units of ``x``, so give the
same scale in ``x_scale`` and ``fun_scale``.

Very small or large values
--------------------------

If an unknown varies over many orders of magnitude, like the concentrations of a chemical
equilibrium, no scale suits all its values. Solve for its logarithm instead. This also keeps it
positive.
