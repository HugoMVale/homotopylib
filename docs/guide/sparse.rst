Large sparse problems
=====================

If each equation depends on only a few unknowns, most elements of the Jacobian are zero.
Telling the solver so saves much time and memory. There are two ways.

**Return a sparse array** from ``jac``, in any format of `scipy.sparse`:

>>> import numpy as np
>>> from scipy import sparse
>>> from homotopylib import root
>>> n = 1000
>>> A = sparse.diags_array([-1.0, 2.0, -1.0], offsets=[-1, 0, 1], shape=(n, n))
>>> def fun(x):
...     return A @ x + x**3 - 1.0
>>> def jac(x):
...     return A + sparse.diags_array(3*x**2)
>>> sol = root(fun, np.zeros(n), jac=jac)
>>> sol.success
True

**Give the pattern** in ``jac_sparsity``, if there is no function for the Jacobian. Unknowns
that never appear in the same equation are then changed together, so that few evaluations are
needed. Here, 3 per Jacobian instead of 1000:

>>> sol = root(fun, np.zeros(n), jac_sparsity=A)
>>> sol.success
True

The pattern is used with every approximation, and with JAX and autograd. If it lacks elements
that are not zero, the Jacobian is wrong and the solver may fail.

.. note::

   JAX and autograd cannot multiply by a sparse array of SciPy. Write the function with
   operations on arrays, for example differences between slices.

Direct or iterative solver
--------------------------

Every step requires the solution of large linear systems. ``linear_solver`` selects the
method:

``'direct'``
    LU factorization with SuperLU. It is robust, and detects a Jacobian that loses rank. Its
    cost is low for problems in one or two dimensions. In three dimensions, the factors have
    many more nonzeros than the matrix. This is the default.

``'iterative'``
    GMRES with an incomplete factorization. It can be tens of times faster in three
    dimensions, and needs much less memory. It can fail where the other does not, and may not
    notice that the Jacobian has lost rank.

Start with the default, and try the iterative solver if it takes too much time or memory:

>>> sol = root(fun, np.zeros(n), jac=jac, linear_solver="iterative")
>>> sol.success
True

Tuning the iterative solver
---------------------------

If the iterative solver converges slowly, or repeatedly fails, it computes a more accurate
preconditioner by itself, up to three times. If it is still slow, or ends with status -7, start
with a better one, by allowing more nonzeros in its factors:

>>> options = {"drop_tol": 1e-3, "fill_factor": 10}
>>> sol = root(fun, np.zeros(n), jac=jac, linear_solver="iterative",
...            linear_solver_options=options)
>>> sol.success
True

Change both options together, because the stricter one decides. If this is not enough,
increase ``restart``, which needs more memory. The defaults suit problems in three
dimensions; those in two usually benefit from more nonzeros.

.. tip::

   If a large problem is much slower than expected, try to limit the threads of the linear
   algebra library, with the environment variable ``OPENBLAS_NUM_THREADS=1``. Short operations
   with many threads can take longer than with one.
