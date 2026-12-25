"""Globally convergent homotopy methods for nonlinear systems."""

from importlib.metadata import version

from homotopylib._solve import fixed_point, root, track_curve

__version__ = version("homotopylib")

__all__ = ["__version__", "fixed_point", "root", "track_curve"]
