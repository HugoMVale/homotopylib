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
    LINEAR_FAILED = -7


MESSAGES: dict[Status, str] = {
    Status.SUCCESS: "The solution was found.",
    Status.STEP_LIMIT: "The maximum number of steps along the curve was reached.",
    Status.LOST_CURVE: (
        "The zero curve was lost, because `lam` became negative; if this was not a turn "
        "of the curve, check the scales, or try a smaller `max_step`."
    ),
    Status.RANK_LOSS: "The Jacobian of the homotopy map lost full rank.",
    Status.CORRECTOR_FAILED: (
        "The corrector iteration did not converge; if `lam` is close to 1, `rtol` and "
        "`atol` may be too small; otherwise, check the Jacobian and the scales."
    ),
    Status.NONFINITE: (
        "`fun` or `jac` returned NaN or Inf, which a smaller step could not avoid."
    ),
    Status.STOPPED: "The solve was stopped by `callback`.",
    Status.LINEAR_FAILED: (
        "A sparse linear system could not be solved accurately, which a smaller step "
        "could not avoid; if `linear_solver` is 'iterative', try 'direct'."
    ),
}


class SolveFailure(Exception):
    """Numerical failure inside a solve. It never reaches the user.

    Parameters
    ----------
    status : Status
        Kind of failure.
    avoidable : bool, optional
        Whether a smaller step along the curve may avoid the failure. By default, this
        depends on `status`.
    """

    def __init__(self, status: Status, avoidable: bool | None = None) -> None:
        super().__init__(status)
        self.status = status
        if avoidable is None:
            avoidable = status in (Status.NONFINITE, Status.LINEAR_FAILED)
        self.avoidable = avoidable
