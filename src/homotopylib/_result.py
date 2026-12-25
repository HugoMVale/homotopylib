"""Outcomes of a solve."""

import enum


class Status(enum.IntEnum):
    """Outcome of a solve: zero on success, negative on failure."""

    SUCCESS = 0
    STEP_LIMIT = -1
    LOST_CURVE = -2
    RANK_LOSS = -3
    CORRECTOR_FAILED = -4
    NONFINITE = -5
    STOPPED = -6


MESSAGES: dict[Status, str] = {
    Status.SUCCESS: "The solution was found.",
    Status.STEP_LIMIT: "The maximum number of steps along the curve was reached.",
    Status.LOST_CURVE: (
        "The zero curve was lost; retry with smaller `track_rtol` and `track_atol`."
    ),
    Status.RANK_LOSS: "The Jacobian of the homotopy map lost full rank.",
    Status.CORRECTOR_FAILED: (
        "The corrector iteration did not converge; `rtol` and `atol` may be too small."
    ),
    Status.NONFINITE: (
        "`fun` or `jac` returned NaN or Inf, which a smaller step could not avoid."
    ),
    Status.STOPPED: "The solve was stopped by `callback`.",
}


class SolveFailure(Exception):
    """Numerical failure inside a solve. It never reaches the user.

    Parameters
    ----------
    status : Status
        Kind of failure.
    """

    def __init__(self, status: Status) -> None:
        super().__init__(status)
        self.status = status
