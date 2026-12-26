# /// script
# requires-python = ">=3.12"
# dependencies = ["homotopylib", "matplotlib", "numpy"]
#
# [tool.uv.sources]
# homotopylib = { path = ".." }
# ///
"""Create the figure of the guide `docs/guide/curves.rst`.

Usage: `uv run scripts/plot_ignition.py`
"""

from pathlib import Path

import matplotlib.pyplot as plt  # pyrefly: ignore[missing-import]
import numpy as np

from homotopylib import root, track_curve

TAU_0, TAU_1 = 0.01, 10.0


def balance(temperature, tau):
    """Energy balance of an adiabatic reactor."""
    k = 1e7 * np.exp(-6000 / temperature)
    return temperature - 300 - 250 * k * tau / (1 + k * tau)


def residence_time(lam):
    """Convert the parameter to its physical range."""
    return TAU_0 * (TAU_1 / TAU_0) ** lam


def main() -> None:
    """Solve the example, and plot the curve."""
    start = root(balance, 300.0, args=(TAU_0,), x_scale=100)
    points = [(0.0, start.x[0])]
    sol = track_curve(
        lambda lam, x: balance(x, residence_time(lam)),
        start.x,
        x_scale=100,
        max_step=0.1,
        callback=lambda step: points.append((step.lam, step.x[0])),
    )
    points[-1] = (sol.lam, sol.x[0])
    lam, temperature = np.array(points).T
    tau = residence_time(lam)
    turns = np.flatnonzero(np.diff(np.sign(np.diff(tau)))) + 1

    plt.rcParams["svg.hashsalt"] = "homotopylib"
    figure, axes = plt.subplots(figsize=(6, 3.8), layout="constrained")
    axes.semilogx(tau, temperature, ".-", color="#2a6f97", linewidth=1.5)
    axes.semilogx(tau[turns], temperature[turns], "o", color="#c8553d", markersize=8)
    for i, label, offset in zip(
        turns, ("ignition", "extinction"), ((10, -4), (-10, -4)), strict=True
    ):
        axes.annotate(
            label,
            (tau[i], temperature[i]),
            xytext=offset,
            textcoords="offset points",
            ha="left" if offset[0] > 0 else "right",
        )
    axes.set(xlabel="Residence time (s)", ylabel="Temperature (K)")
    axes.spines[["top", "right"]].set_visible(False)
    path = Path(__file__).resolve().parents[1] / "docs" / "_static" / "ignition.svg"
    figure.savefig(path, facecolor="white", metadata={"Date": None})


if __name__ == "__main__":
    main()
