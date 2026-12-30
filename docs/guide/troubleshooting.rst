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
     - Look at ``lam`` and ``x`` with a callback. If they progress, set the scales (see
       :doc:`scaling`), or increase ``maxiter``. If ``x`` grows without limit, see below.
   * - -2
     - ``lam`` became negative
     - The solver may have jumped to another curve: set the scales, or
       reduce ``max_step``. If this does not help, the curve itself returns to ``lam = 0``: change
       the sign of ``fun``, or the starting point.
   * - -3
     - The Jacobian lost rank
     - If ``x`` is very large, see below. Check that every equation depends on some unknown, and
       every unknown is in some equation. If ``lam`` is zero, ``fun`` is too large there: set the
       scales. If the starting point is special, for example because of symmetry, change it
       slightly.
   * - -4
     - The corrector did not converge
     - If ``x`` is very large, see below. Check the Jacobian, if it is your own, and set the
       scales. For `~homotopylib.track_curve`, check that ``x0`` is a solution at ``lam = 0``. If
       the function is noisy, set ``fun_eps`` (see below). If ``lam`` is close to 1, the equations
       may have infinitely many solutions, for example because one is repeated.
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

Curves that go to infinity
--------------------------

If ``x`` becomes very large, the curve probably goes to infinity, and does not lead to a solution.
The solve can then end with almost any status, and the message says that ``x`` is very large.

>>> import numpy as np
>>> from homotopylib import root
>>> def fun(x):
...     return 3 - x
>>> sol = root(fun, 0.0)
>>> sol.success, "very large" in sol.message
(False, True)

First, change the sign of ``fun``, and of ``jac`` if you give it. This gives another curve. For
`~homotopylib.fixed_point`, solve ``fun(x) - x = 0`` with `~homotopylib.root` instead:

>>> root(lambda x: -fun(x), 0.0).x
array([3.])

If this does not help, change the starting point. Also check that the equations do not contradict
each other. If ``lam`` returns to almost zero, the curve can go to infinity too, even if ``x`` is
not so large yet.

If you expect such large values, set ``x_scale``; see :doc:`scaling`.

Is the solution accurate?
-------------------------

If ``success`` is true, the corrections at ``lam = 1`` became so short that the estimated error is
within the tolerances.
``fun`` in the result is the value of the function at the solution, which should be small
compared to the terms of the equations.

A warning tells if the tolerances were too small and had to be increased; ``rtol`` and ``atol``
in the result are those achieved. Another one tells if ``fun`` returns numbers in single
precision.

Solutions where the Jacobian is singular, such as the multiple root of ``(x - 2)**3``, are found
less accurately, and the tolerances usually have to be increased. The error is then only an
estimate. With finite differences, it is about as large as their relative step, 1.5e-8 for
``'2-point'`` and 6e-6 for ``'3-point'``. Use ``jac='cs'`` or your own Jacobian if you need more
digits.

Noisy functions
---------------

A function has noise if small changes of ``x`` cause irregular changes of its value, for example
because it solves a differential equation with a loose tolerance, or rounds its result. Finite
differences amplify the noise. The solver cannot know how accurate your function is, and assumes
full double precision.

.. important::

   If your function contains numerical noise, and the Jacobian is approximated by ``'2-point'``
   (the default) or ``'3-point'``, it is critical to set ``fun_eps`` to about ``10**-n``, where
   ``n`` is the number of accurate digits in the values that it returns. Otherwise, the solve can
   fail, or even report a wrong solution as a success.

The digits are relative to the typical size of ``fun``, which is that of its terms, and not to its
value near the solution, which is almost zero. A rough estimate is enough. The tolerances matter
too, because the solution cannot be more accurate than the function: set ``rtol`` and ``atol`` to
about ``100*fun_eps``.

This function has terms of size 10 and errors of 1e-4, so about 5 digits are accurate:

>>> import numpy as np
>>> from homotopylib import root
>>> rng = np.random.default_rng(0)
>>> def noisy(x):
...     return x**3 - 8 + 1e-4*rng.uniform(-1, 1, x.size)
>>> sol = root(noisy, [1.0, 3.0], fun_eps=1e-5, rtol=1e-3, atol=1e-3)
>>> sol.success
True
>>> np.round(sol.x, 3)
array([2., 2.])

If this is not enough, reduce the noise, or use ``jac='3-point'``, which is less sensitive to it.
You can also give the solver your own Jacobian, which can be approximate, and needs no ``fun_eps``.

Functions with a limited domain
-------------------------------

The solver can evaluate ``fun`` at points that are far from the curve. The function must not raise
an exception there, which would end the solve. Return NaN instead, as NumPy does for the
logarithm of a negative number: the solver then tries a shorter step.

Many similar problems
---------------------

- If only a parameter changes, `~homotopylib.track_curve` gives the solutions for all its values
  in a single solve; see :doc:`curves`.
- With JAX, compile the function once; see :doc:`jacobian`.

Many turns
----------

Some curves are so long and winding that rounding errors change the path. Then the number of
steps depends on the computer, and the solver can, rarely, jump to another branch. Smaller
``max_step``, ``track_rtol`` and ``track_atol`` make this less likely.
