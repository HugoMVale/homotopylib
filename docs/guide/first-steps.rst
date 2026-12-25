First steps
===========

Consider this system of two equations:

.. math::

   x_1 + \tfrac12 (x_1 - x_2)^3 &= 1 \\
   x_2 + \tfrac12 (x_2 - x_1)^3 &= 0

The function returns the residuals, and `~homotopylib.root` finds where they are zero:

>>> import numpy as np
>>> from homotopylib import root
>>> def fun(x):
...     return [
...         x[0] + 0.5*(x[0] - x[1])**3 - 1.0,
...         x[1] + 0.5*(x[1] - x[0])**3,
...     ]
>>> sol = root(fun, x0=[0.0, 0.0])
>>> sol.success
True
>>> np.round(sol.x, 6)
array([0.841164, 0.158836])

The result is a `scipy.optimize.OptimizeResult`, like those of SciPy. Always check
``success``: a solve that fails does not raise an exception, and ``message`` tells what
happened.

>>> sol.message
'The solution was found.'

How it works
------------

For every value of a parameter :math:`\lambda`, consider the equation

.. math:: \rho(\lambda, x) = \lambda f(x) + (1 - \lambda)(x - x_0) = 0

At :math:`\lambda = 0` its solution is :math:`x_0`, and at :math:`\lambda = 1` it is the
solution of :math:`f(x) = 0`. The points in between form a curve, which the solver follows in
steps. Each step extrapolates the curve, and then returns to it with a few iterations.

The curve can turn back, so that :math:`\lambda` decreases for a while. This is why the solver
measures its progress by the length of the curve, ``arc_length``, and not by :math:`\lambda`.
A callback shows the steps:

>>> def report(step):
...     print(f"{step.nit}  lam={step.lam:.3f}  arc_length={step.arc_length:.3f}")
>>> sol = root(lambda x: x**3 - 8.0, 1.0, maxiter=3, callback=report)
1  lam=0.015  arc_length=0.100
2  lam=0.240  arc_length=0.810
3  lam=0.514  arc_length=1.123

The sign of the function matters
--------------------------------

The equations :math:`f(x) = 0` and :math:`-f(x) = 0` have the same solution, but not the same
curve. Convergence is guaranteed if :math:`f` points outwards on a sphere, that is, if
:math:`x \cdot f(x) \ge 0` there. A function that does the opposite can fail:

>>> def decreasing(x):
...     return 8.0 - x**3
>>> sol = root(decreasing, 1.0)
>>> sol.success
False
>>> sol = root(lambda x: -decreasing(x), 1.0)
>>> np.round(sol.x, 6)
array([2.])

Extra arguments
---------------

As in SciPy, ``args`` holds additional arguments of the function:

>>> sol = root(lambda x, a, b: a*x**3 - b, 1.0, args=(2.0, 54.0))
>>> np.round(sol.x, 6)
array([3.])
