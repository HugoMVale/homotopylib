"""Tests of the scaling of the unknowns and of the equations."""

import numpy as np
import pytest
import scipy.sparse as sp
from numpy.testing import assert_allclose, assert_array_equal

from homotopylib import fixed_point, root, track_curve

# Powers of two, so that scaling does not cause rounding errors
X_SCALE = 2.0 ** np.array([-30, 0, 5, 40])
FUN_SCALE = 2.0 ** np.array([20, -40, 0, 3])
X0 = np.array([0.5, -0.25, 0.0, 1.0])

WEIGHTS = np.array(
    [[1.0, 0.5, 0.0, 0.0], [-0.5, 1.0, 0.3, 0.0], [0.0, 0.7, 0.2, 1.0], [0, 0, -0.6, 1]]
)
PATTERN = sp.csc_array(WEIGHTS != 0)


def coupled(u):
    """Return numbers of the order of one."""
    return u + WEIGHTS @ np.sin(u) - 1.0


def coupled_jac(u):
    """Jacobian of `coupled`."""
    return np.eye(4) + WEIGHTS * np.cos(u)


def assert_same_solve(result, expected):
    """Check that a scaled solve is the same as another in natural units."""
    assert expected.success
    for name in ("nit", "nfev", "njev", "lam", "arc_length", "rtol", "success"):
        assert result[name] == expected[name], name
    assert_array_equal(result.x, expected.x * X_SCALE)


@pytest.mark.parametrize(
    "mode",
    ["dense", "sparse", "iterative", "2-point", "3-point", "cs", "groups", "csr"],
)
def test_root(mode):
    """The solve does not depend on the units, with any kind of Jacobian."""

    def scaled(x):
        return FUN_SCALE * coupled(x / X_SCALE)

    def scaled_jac(x):
        return FUN_SCALE[:, None] * coupled_jac(x / X_SCALE) / X_SCALE

    options, scaled_options = {}, {}
    if mode in ("dense", "sparse", "iterative", "csr"):
        convert = {"dense": np.asarray, "csr": sp.csr_array}.get(mode, sp.csc_array)
        options["jac"] = lambda u: convert(coupled_jac(u))
        scaled_options["jac"] = lambda x: convert(scaled_jac(x))
        if mode == "iterative":
            options["linear_solver"] = scaled_options["linear_solver"] = "iterative"
    elif mode == "groups":
        options["jac_sparsity"] = scaled_options["jac_sparsity"] = PATTERN
    else:
        options["jac"] = scaled_options["jac"] = mode

    points = []
    expected = root(coupled, X0, **options)
    result = root(
        scaled,
        X0 * X_SCALE,
        x_scale=X_SCALE,
        fun_scale=FUN_SCALE,
        callback=points.append,
        **scaled_options,
    )
    assert_same_solve(result, expected)
    assert_array_equal(result.fun, scaled(result.x))
    # The points along the curve have the original units too
    assert len(points) == result.nit
    for point in points:
        u = point.x / X_SCALE
        rho = point.lam * coupled(u) + (1 - point.lam) * (u - X0)
        assert_allclose(rho, 0.0, atol=1e-4)


@pytest.mark.parametrize("jac", [None, "callable"])
def test_fixed_point(jac):
    """`x_scale` applies to the unknowns and to the function."""

    def fun(u):
        return 0.5 * np.cos(WEIGHTS @ u)

    def fun_jac(u):
        return -0.5 * np.sin(WEIGHTS @ u)[:, None] * WEIGHTS

    options, scaled_options = {}, {}
    if jac is not None:
        options["jac"] = fun_jac
        scaled_options["jac"] = lambda x: (
            X_SCALE[:, None] * fun_jac(x / X_SCALE) / X_SCALE
        )
    expected = fixed_point(fun, X0, **options)
    result = fixed_point(
        lambda x: X_SCALE * fun(x / X_SCALE),
        X0 * X_SCALE,
        x_scale=X_SCALE,
        **scaled_options,
    )
    assert_same_solve(result, expected)


@pytest.mark.parametrize("mode", ["dense", "sparse", "2-point", "groups"])
def test_track_curve(mode):
    """`lam` is not scaled."""

    def rho(lam, u):
        return u + lam * (WEIGHTS @ np.sin(u) - 1.0) - (1 - lam) * X0

    def rho_jac(lam, u):
        jac = np.eye(4) + lam * WEIGHTS * np.cos(u)
        return WEIGHTS @ np.sin(u) - 1.0 + X0, jac

    options, scaled_options = {}, {}
    if mode in ("dense", "sparse"):
        convert = np.asarray if mode == "dense" else sp.csc_array

        def jac(lam, u):
            drho_dlam, drho_dx = rho_jac(lam, u)
            return drho_dlam, convert(drho_dx)

        def scaled_jac(lam, x):
            drho_dlam, drho_dx = rho_jac(lam, x / X_SCALE)
            return drho_dlam, convert(drho_dx / X_SCALE)

        options["jac"], scaled_options["jac"] = jac, scaled_jac
    elif mode == "groups":
        options["jac_sparsity"] = scaled_options["jac_sparsity"] = PATTERN
    expected = track_curve(rho, X0, **options)
    result = track_curve(
        lambda lam, x: rho(lam, x / X_SCALE),
        X0 * X_SCALE,
        x_scale=X_SCALE,
        **scaled_options,
    )
    assert_same_solve(result, expected)


def test_numbers_apply_to_every_element():
    """A scale can be a number."""
    x0 = 100 * X0
    options = {"fun_scale": 7.0, "x_scale": 100}
    result = root(lambda x: 7 * coupled(x / 100), x0, **options)
    expected = root(
        lambda x: 7 * coupled(x / 100),
        x0,
        fun_scale=np.full(4, 7.0),
        x_scale=np.full(4, 100.0),
    )
    assert result.success
    assert (result.nit, result.nfev) == (expected.nit, expected.nfev)
    assert_array_equal(result.x, expected.x)


def reactor(x):
    """Balances of mass and energy of a stirred tank with an exothermic reaction."""
    concentration, temperature = x
    rate = 1e6 * np.exp(-6000 / temperature) * concentration
    return np.array(
        [1e-3 * (concentration - 1000) + rate, 1e3 * (temperature - 300) - 2e5 * rate]
    )


def test_mixed_units():
    """A problem that cannot be solved without scales is easy with them."""
    x0 = [1000.0, 300.0]
    with np.errstate(all="ignore"):
        assert not root(reactor, x0).success
    result = root(reactor, x0, x_scale=[1000, 100], fun_scale=[1, 1e5])
    assert result.success
    assert result.nit < 20
    assert_allclose(result.x, [0.16285555, 499.96742889], rtol=1e-7)


def test_jacobians_are_not_changed():
    """The arrays of the user are not scaled in place."""
    dense = np.array([[4.0]])
    sparse = sp.csc_array(dense)
    for matrix in (dense, sparse):
        result = root(
            lambda x: 4 * x - 8, 0.0, jac=lambda x, m=matrix: m, x_scale=3, fun_scale=5
        )
        assert result.success
        assert_allclose(result.x, 2.0)
        assert matrix[0, 0] == 4.0


@pytest.mark.parametrize("name", ["x_scale", "fun_scale"])
@pytest.mark.parametrize(
    ("scale", "match"),
    [
        (0.0, "positive"),
        ([1.0, -1.0], "positive"),
        ([1.0, np.nan], "finite"),
        ([1.0, 2.0, 3.0], "shape"),
        ([[1.0, 2.0]], "shape"),
    ],
)
def test_invalid_scales(name, scale, match):
    """Scales must be positive, finite and have the right shape."""
    with pytest.raises(ValueError, match=f"`{name}` must .*{match}"):
        root(lambda x: x, np.ones(2), **{name: scale})


def test_overflow_of_the_starting_point():
    """A scale that is too small for `x0` is an error."""
    with pytest.raises(ValueError, match="x0 / x_scale"):
        root(lambda x: x, 1e200, x_scale=1e-200)
