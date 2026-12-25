"""Jacobians by automatic differentiation, with optional libraries.

The libraries are imported only when the user asks for them.
"""

import importlib
import warnings
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import scipy.sparse as sp

from homotopylib._homotopy import Kind, reshape
from homotopylib._numdiff import Sparsity
from homotopylib._typing import AutodiffLibrary, F64Array

LIBRARIES: tuple[AutodiffLibrary, ...] = ("jax", "autograd")


class Functions(NamedTuple):
    """Functions with the signatures of those of the user, without the extra arguments."""

    fun: Callable[..., Any]
    jac: Callable[..., Any]


def differentiate(
    library: AutodiffLibrary,
    kind: Kind,
    fun: Callable[..., Any],
    args: tuple[Any, ...],
    n: int,
    sparsity: Sparsity | None,
) -> Functions:
    """Create the Jacobian of a function.

    Parameters
    ----------
    library : AutodiffLibrary
        Name of the library.
    kind : Kind
        Type of problem, which determines the signature of `fun`; see `Homotopy`.
    fun : Callable
        Function of the user.
    args : tuple
        Extra arguments of `fun`. They are constant during the solve.
    n : int
        Number of unknowns.
    sparsity : Sparsity or None
        Sparsity pattern of the derivatives with respect to `x`, if they are sparse.

    Returns
    -------
    Functions
        The function, compiled if the library can do it, and its Jacobian. The Jacobian is
        dense, or a `csc_array` if `sparsity` is not None.
    """
    is_curve = kind is Kind.CURVE
    name = "rho" if is_curve else "fun"
    try:
        module = importlib.import_module(library)
    except ImportError as error:
        error.add_note(f"`jac='{library}'` requires the package `{library}`.")
        raise

    def of_point(point: Any) -> Any:
        """Evaluate the function at `x`, or at `(lam, x)` for curves."""
        if is_curve:
            return fun(point[0], point[1:], *args)
        return fun(point, *args)

    # Directions of the derivatives that a sparse Jacobian needs
    directions = None
    if sparsity is not None:
        groups = np.arange(len(sparsity.members))
        members = sparsity.group == groups[:, None]
        first = int(is_curve)
        directions = np.zeros((first + groups.size, first + n))
        directions[:first, :first] = 1.0
        directions[first:, first:] = members

    create = _with_jax if library == "jax" else _with_autograd
    value, derivatives = create(module, of_point, name, n, directions)

    def split(result: F64Array) -> Any:
        """Give the derivatives the form that is expected from the user."""
        if sparsity is None:
            return (result[:, 0], result[:, 1:]) if is_curve else result
        # Each row of the result is the derivative along one direction
        first = int(is_curve)
        row = first + sparsity.group[sparsity.columns]
        data = result[row, sparsity.indices]
        structure = (sparsity.indices, sparsity.indptr)
        jac = sp.csc_array((data, *structure), shape=sparsity.shape)
        return (result[0], jac) if is_curve else jac

    if is_curve:

        def join(lam: float, x: F64Array) -> F64Array:
            return np.concatenate(([lam], x))

        return Functions(
            lambda lam, x: value(join(lam, x)),
            lambda lam, x: split(derivatives(join(lam, x))),
        )
    return Functions(value, lambda x: split(derivatives(x)))


def _with_jax(
    jax: Any,
    of_point: Callable[[Any], Any],
    name: str,
    n: int,
    directions: F64Array | None,
) -> tuple[Callable[[F64Array], Any], Callable[[F64Array], F64Array]]:
    """Return the compiled function and its derivatives."""
    if not jax.config.jax_enable_x64:
        raise RuntimeError(
            "`jac='jax'` requires double precision, which is disabled by default in JAX. "
            "Enable it at the start of the program with "
            "`jax.config.update('jax_enable_x64', True)`."
        )
    unsupported = (
        jax.errors.TracerArrayConversionError,
        jax.errors.TracerIntegerConversionError,
        jax.errors.ConcretizationTypeError,
    )

    def traced(point: Any) -> Any:
        try:
            value = jax.numpy.asarray(of_point(point))
        except unsupported as error:
            error.add_note(
                f"To be compiled and differentiated by JAX, `{name}` must use the "
                "functions of `jax.numpy` instead of those of NumPy and SciPy, and its "
                "control flow must not depend on the values of its arguments."
            )
            raise
        if value.dtype.kind in "biu":
            value = value.astype(np.float64)
        return reshape(value, name, (n,))

    if directions is None:
        derivatives = jax.jit(jax.jacfwd(traced))
    else:

        def along(direction: Any, point: Any) -> Any:
            return jax.jvp(traced, (point,), (direction,))[1]

        all_directions = jax.vmap(along, in_axes=(0, None))
        derivatives = jax.jit(lambda point: all_directions(directions, point))

    return jax.jit(traced), lambda point: np.asarray(derivatives(point))


def _with_autograd(
    autograd: Any,
    of_point: Callable[[Any], Any],
    name: str,
    n: int,
    directions: F64Array | None,
) -> tuple[Callable[[F64Array], Any], Callable[[F64Array], F64Array]]:
    """Return the function and its derivatives."""
    is_traced = importlib.import_module("autograd.tracer").isbox
    note = (
        f"To be differentiated by autograd, `{name}` must use the functions of "
        "`autograd.numpy` instead of those of NumPy and SciPy, and must not assign "
        "values to elements of arrays."
    )

    def traced(point: Any) -> Any:
        try:
            value = of_point(point)
            if isinstance(value, np.ndarray) and value.dtype == object:
                # From `numpy.array`: autograd would silently return zeros
                raise TypeError(f"`{name}` returned an array of Python objects.")
            if not is_traced(value):
                # A list of elements, or a constant
                value = autograd.numpy.array(value)
        except Exception as error:
            if isinstance(error, TypeError) or "ArrayBox" in str(error):
                error.add_note(note)
            raise
        return reshape(value, name, (n,))

    if directions is None:
        jacobian = autograd.jacobian(traced)

        def derivatives(point: F64Array) -> F64Array:
            with warnings.catch_warnings():
                # A function can be constant
                warnings.filterwarnings("ignore", "Output seems independent of input")
                return jacobian(point)
    else:
        all_directions = directions

        def derivatives(point: F64Array) -> F64Array:
            along = autograd.make_jvp(traced)(point)
            return np.array([along(direction)[1] for direction in all_directions])

    return of_point, derivatives
