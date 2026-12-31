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

If the unknowns or the equations have different units, or are far from one, read :doc:`scaling`
before anything else.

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

When it works
-------------

Convergence is guaranteed for almost every starting point inside a ball if, on the surface of
the ball, :math:`f` points outwards: :math:`x \cdot f(x) \ge 0`. This holds, for example, if
:math:`f(x)` grows like :math:`x` far from the origin. Without it, the curve may go to infinity,
or return to :math:`\lambda = 0`.

The guarantee is for the exact curve. The solver follows it in finite steps, and can fail if the
function changes very fast, for example if it has an exponential with a large argument. A
success, however, is verified: the solver has found a point where Newton's method converges. If the
function contains numerical noise, this is only reliable if you set ``fun_eps``; see
:doc:`troubleshooting`.

The sign of the function matters
--------------------------------

The equations :math:`f(x) = 0` and :math:`-f(x) = 0` have the same solution, but not the same
curve. If :math:`f` points inwards, use :math:`-f`:

>>> def decreasing(x):
...     return 8.0 - x**3
>>> sol = root(decreasing, 1.0)
>>> sol.success
False
>>> sol = root(lambda x: -decreasing(x), 1.0)
>>> np.round(sol.x, 6)
array([2.])

In a system, each equation can have the wrong sign. Write it so that it increases with "its"
unknown: a balance of the concentration :math:`c` is better as *outflow - inflow + consumption*,
which grows with :math:`c`, than as the opposite.

Fixed points
------------

To find a fixed point, where :math:`g(x) = x`, solve :math:`x - g(x) = 0`:

>>> sol = root(lambda x: x - np.cos(x), 0.0)
>>> np.round(sol.x, 6)
array([0.739085])

Write it in this order, and not as :math:`g(x) - x`, whose curve often does not reach the solution.
Convergence is guaranteed for almost every starting point inside a ball if :math:`g` maps the ball
into itself.

If you give the Jacobian, it is that of :math:`x - g(x)`: the identity minus the Jacobian of
:math:`g`. A sparsity pattern must include the diagonal.

Extra arguments
---------------

As in SciPy, ``args`` holds additional arguments of the function:

>>> sol = root(lambda x, a, b: a*x**3 - b, 1.0, args=(2.0, 54.0))
>>> np.round(sol.x, 6)
array([3.])
