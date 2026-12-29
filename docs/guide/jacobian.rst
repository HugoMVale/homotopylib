Choosing the Jacobian
=====================

The solver needs the matrix of partial derivatives of the function. The argument ``jac``
tells where it comes from.

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - ``jac``
     - Use it if
     - Beware
   * - ``None`` or ``'2-point'``
     - the function is cheap and smooth; this is the default
     - ``n`` evaluations per Jacobian; about half of the digits are lost
   * - ``'3-point'``
     - the default is not accurate enough
     - ``2*n`` evaluations per Jacobian
   * - ``'cs'``
     - the function also works for complex numbers
     - ``abs``, ``max`` and comparisons are not allowed
   * - ``'jax'``
     - the function is written with ``jax.numpy``
     - compiled at every solve; needs double precision
   * - ``'autograd'``
     - the function is written with ``autograd.numpy``
     - elements of arrays cannot be assigned
   * - a function
     - you have the derivatives, or another tool gives them
     - mistakes cause slow convergence or failures

A small error in the Jacobian hardly affects the accuracy of the solution, which depends on the
values of ``fun``. It makes the solver slower, and a large one makes it fail.

The default steps of the finite differences are for functions that are accurate to all digits. If
yours contains numerical noise, it is critical to set ``fun_eps``; see :doc:`troubleshooting`.

Your own function
-----------------

The function returns the matrix whose element (i, j) is the derivative of the equation ``i``
with respect to the unknown ``j``:

>>> import numpy as np
>>> from homotopylib import root
>>> def fun(x):
...     return np.array([x[0]**2 + x[1] - 3.0, x[0] + x[1]**2 - 5.0])
>>> def jac(x):
...     return np.array([[2*x[0], 1.0], [1.0, 2*x[1]]])
>>> sol = root(fun, [1.0, 1.0], jac=jac)
>>> np.round(sol.x, 6)
array([1., 2.])

Complex step
------------

With ``'cs'``, the Jacobian is as accurate as an analytical one, without any other library.
The function must be analytic, which most formulas are, and must return complex numbers if
its argument is complex:

>>> sol = root(fun, [1.0, 1.0], jac="cs")
>>> np.round(sol.x, 6)
array([1., 2.])

Automatic differentiation
-------------------------

With JAX, enable double precision at the start of the program. Otherwise the solver refuses
to start, because the solution would only have about 7 correct digits.

.. code-block:: python

   import jax
   import jax.numpy as jnp

   jax.config.update("jax_enable_x64", True)

   def fun(x):
       return jnp.exp(-x) * jnp.sum(x) - 0.1

   sol = root(fun, x0, jac="jax")

The function and its Jacobian are compiled at every solve, which takes a fraction of a second.
To solve many problems, compile them only once:

.. code-block:: python

   compiled = jax.jit(fun)
   compiled_jac = jax.jit(jax.jacfwd(fun))

   for x0 in starting_points:
       sol = root(compiled, x0, jac=compiled_jac)

With autograd, nothing is compiled:

.. code-block:: python

   import autograd.numpy as np

   sol = root(lambda x: np.exp(-x) * np.sum(x) - 0.1, x0, jac="autograd")

The derivative of ``autograd.numpy.prod`` is NaN if an element is zero. Write the product in
another way if ``status`` is -5.

Any other library can be used through a function that returns the Jacobian as a NumPy array.
