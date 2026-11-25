"""Phase portraits of 2D linear systems with complex eigenvalues a+-ib:
spiral sink, center, spiral source -- each with its time series below.
Output: visualizations/phase_portraits_complex.pdf"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["font.size"] = 20
VIZ_DIR = Path(__file__).resolve().parent.parent / "visualizations"

cases = [
    ("spiral sink", -0.3, 2.0),
    ("center", 0.0, 2.0),
    ("spiral source", 0.3, 2.0),
]
x0, y0 = 1.5, 0.0

fig, axes = plt.subplots(2, 3, figsize=(21, 10.5),
                          gridspec_kw={"height_ratios": [2, 1]})
grid = np.linspace(-2, 2, 25)
X, Y = np.meshgrid(grid, grid)
t = np.linspace(0, 10, 300)

for (ax_phase, ax_time), (title, a, b) in zip(axes.T, cases):
    U = a * X - b * Y
    V = b * X + a * Y
    ax_phase.streamplot(X, Y, U, V, color="black", density=0.9, linewidth=0.8, arrowsize=1.2)
    ax_phase.plot(0, 0, "ko", ms=6)
    ax_phase.set_title(title)
    ax_phase.set_xlabel("$x$")
    ax_phase.set_ylabel("$y$")
    ax_phase.set_xlim(-2, 2)
    ax_phase.set_ylim(-2, 2)
    ax_phase.set_aspect("equal")

    xt = np.exp(a * t) * x0 * np.cos(b * t)
    ax_time.plot(t, xt)
    ax_time.set_xlabel("$t$")
    ax_time.set_ylabel("$x(t)$")

fig.tight_layout()
fig.savefig(VIZ_DIR / "phase_portraits_complex.pdf")
