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
     - The solver jumped to another curve: reduce ``track_rtol`` and ``track_atol``, for
       example by 100. If this does not help, the curve itself returns to ``lam = 0``: change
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

The length of the curve adds up all unknowns. If some are of the order of :math:`10^6` and
others of the order of 1, only the former determine the steps. Choose units in which the
solution has elements of similar size, and divide each equation by the typical size of its
terms.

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
