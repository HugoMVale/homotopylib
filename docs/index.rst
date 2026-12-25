homotopylib
===========

Globally convergent homotopy methods for systems of nonlinear equations, in Python, with
NumPy and SciPy.

Methods like Newton's need a starting point close to the solution. A homotopy method follows
a curve instead, from a problem with a known solution to the one of interest. This is slower,
but under mild conditions it succeeds from almost any starting point.

The library has three functions:

- :func:`~homotopylib.root` solves :math:`f(x) = 0`.
- :func:`~homotopylib.fixed_point` solves :math:`f(x) = x`.
- :func:`~homotopylib.track_curve` follows the solutions of any homotopy map
  :math:`\rho(\lambda, x) = 0`.

They are Python counterparts of the ``qf`` and ``qs`` solvers of `hompack
<https://github.com/HugoMVale/hompack>`_, a modern Fortran version of HOMPACK, and take the
same steps.

Installation
------------

.. code-block:: sh

   pip install homotopylib

Python 3.12 or newer is required. JAX and autograd are optional, for automatic
differentiation.

.. toctree::
   :maxdepth: 2
   :hidden:

   guide/index
   reference
   benchmarks
