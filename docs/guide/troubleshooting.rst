When a solve fails
==================

A solve that fails returns the last point of the curve, with ``success`` equal to ``False``
and a negative ``status``. The point can be useful: it shows how far the solver got, in
``lam``, and which unknowns are growing.

.. list-table::
   :header-rows: 1
   :widths: 10 35 55

   * - Status
     - Meaning
     - What to try
   * - -1
     - ``maxiter`` was reached
     - Look at ``lam`` and ``x`` with a callback. If they progress, increase ``maxiter``. If
       ``x`` grows without limit, the curve does not lead to a solution: change the sign of
       ``fun``, or the starting point.
   * - -2
     - ``lam`` became negative
     - The solver may have jumped to another curve: set the scales (see below), or reduce
       ``max_step``. If this does not help, the curve itself returns to ``lam = 0``: change
       the sign of ``fun``, or the starting point.
   * - -3
     - The Jacobian lost rank
     - Change the starting point slightly. Check that no equation is repeated, and that every
       equation depends on some unknown.
   * - -4
     - The corrector did not converge
     - Check the Jacobian, if it is your own. If the failure is at ``lam`` close to 1,
       ``rtol`` and ``atol`` may be smaller than the accuracy of ``fun``.
   * - -5
     - NaN or Inf
     - The curve leaves the region where ``fun`` is defined. Change the unknowns, for example
       to the logarithm of a quantity that must be positive.
   * - -6
     - The callback stopped the solve
     - This is not an error.
   * - -7
     - A sparse linear system could not be solved
     - With the iterative solver, see :doc:`sparse`, or use the direct one.

Scaling
-------

The solver adds up all unknowns to measure steps and errors, and the homotopy map adds ``fun``
to ``x``. If these numbers have very different sizes, for example because of their units, only
the largest ones count. This is a common reason for failures. Consider a stirred tank with an
exothermic reaction, with the concentration in mol/m³ and the temperature in K as unknowns. The
equations are the balances of mass, in mol/s, and of energy, in W:

>>> import numpy as np
>>> from homotopylib import root
>>> def fun(x):
...     c, T = x
...     rate = 1e6*np.exp(-6000/T)*c
...     return [1e-3*(c - 1000) + rate, 1e3*(T - 300) - 2e5*rate]
>>> with np.errstate(all="ignore"):
...     sol = root(fun, [1000, 300])
>>> sol.success
False

Give the typical size of each unknown in ``x_scale``, and that of the terms of each equation in
``fun_scale``:

>>> sol = root(fun, [1000, 300], x_scale=[1000, 100], fun_scale=[1, 1e5])
>>> sol.success
True
>>> np.round(sol.x, 2)
array([1.6000e-01, 4.9997e+02])

Orders of magnitude are enough. For an unknown, take how much it can change between the starting
point and the solution. For an equation, take how much it changes if the unknowns change by their
scales. The tolerances, the steps and ``arc_length`` then refer to ``x / x_scale``. The results
have the original units.

Is the solution accurate?
-------------------------

The solver judges the convergence by its last correction, not by the value of ``fun``. If
``fun`` has noise, for example because it solves a differential equation, a success does not
mean that the solution is more accurate than the noise. Evaluate ``fun(sol.x)`` to check it.

A warning tells if the tolerances were too small and had to be increased, or if ``fun``
returns numbers in single precision.

Many turns
----------

Some curves are so long and winding that rounding errors change the path. Then the number of
steps depends on the computer, and the solver can, rarely, jump to another branch. Smaller
``track_rtol`` and ``track_atol`` make this less likely.
