"""Tests of the package as a whole."""

import subprocess
import sys

import homotopylib


def test_version():
    """The package has a version."""
    assert homotopylib.__version__


def test_optional_libraries_are_not_imported():
    """Importing the package does not import any AD library."""
    code = (
        "import sys, homotopylib; "
        "sys.exit(any(name in sys.modules for name in ('jax', 'autograd')))"
    )
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
