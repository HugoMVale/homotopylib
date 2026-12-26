Benchmarks
==========

These are the times of complete solves with homotopylib and with version 0.3.0 of the Python
bindings to `hompack <https://github.com/HugoMVale/hompack>`_, which is written in Fortran. In
both, the function and its analytical Jacobian are written in Python.

.. csv-table::
   :file: ../benchmarks/results.csv
   :header-rows: 1

Where the libraries take different numbers of steps, that of hompack is in parentheses:
homotopylib takes longer steps if the unknowns are large. It also verifies the solution. The
times are the best of several solves, or of one if it takes more than a second, on a virtual
machine with 2 processors.

- For small and cheap problems, homotopylib is 2 to 4 times slower, because of the overhead of
  Python. If ``fun`` takes much time, the difference disappears.
- For large dense problems, it is faster, because NumPy and SciPy come with an optimized linear
  algebra library, unlike the hompack package. This says little about the methods.
- For sparse problems, the direct solvers are comparable. The iterative one is 2 to 4 times
  slower than that of hompack.

To repeat the measurements, run ``benchmarks/compare.py`` in the repository.
