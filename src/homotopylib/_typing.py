"""Type aliases."""

from typing import Literal

import numpy as np
from numpy.typing import NDArray

type F64Array = NDArray[np.float64]
"""Array of double-precision numbers."""

type DifferenceMethod = Literal["2-point", "3-point", "cs"]
"""Way of approximating a Jacobian from the values of a function."""
