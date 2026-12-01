"""Comic strip of phase portraits for the SIR model with demographics,
as R0 crosses 1: R0 = 2, 3/2, 1, 2/3. Red dots mark equilibria
(filled = stable, open = unstable, half-filled = the non-hyperbolic
R0=1 point), including the endemic equilibrium when it is unphysical
(R0<1).
Output: visualizations/sir_bifurcation_comic.pdf"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.markers import MarkerStyle

plt.rcParams["font.size"] = 15
VIZ_DIR = Path(__file__).resolve().parent.parent / "visualizations"

mu, gamma = 0.1, 1.0
R0_specs = [(2, "2"), (1.5, r"\frac{3}{2}"), (1, "1"), (2 / 3, r"\frac{2}{3}")]

XLIM = (0, 1.7)
YLIM = (-0.1, 1.05)

grid_S = np.linspace(*XLIM, 90)
grid_I = np.linspace(*YLIM, 90)
S, I = np.meshgrid(grid_S, grid_I)
outside_grid = S < 0  # only hard constraint: S can't be negative
unphysical = outside_grid | (I < 0) | (S + I > 1)

fig, axes = plt.subplots(1, 4, figsize=(19, 5.5), sharex=True, sharey=True)

for ax, (R0, label) in zip(axes, R0_specs):
    beta = R0 * (gamma + mu)
    U = mu * (1 - S) - beta * S * I
    V = beta * S * I - (gamma + mu) * I

    # full vector field (S>=0), including the unphysical part, in gray
    U_full = np.where(outside_grid, np.nan, U)
    V_full = np.where(outside_grid, np.nan, V)
    ax.streamplot(S, I, U_full, V_full, color="0.75", density=0.9,
                  linewidth=0.7, arrowsize=1.0)

    # feasible part redrawn on top, in black
    U_phys = np.where(unphysical, np.nan, U)
    V_phys = np.where(unphysical, np.nan, V)
    ax.streamplot(S, I, U_phys, V_phys, color="black", density=0.9,
                  linewidth=0.7, arrowsize=1.0)

    # feasible-region boundary S+I=1
    ax.plot([0, 1], [1, 0], color="gray", lw=0.8, ls=":")

    def plot_eq(point, stable, clip_on=True):
        if stable:
            ax.plot(*point, "o", color="tab:red", ms=10, zorder=3,
                    clip_on=clip_on)
        else:
            ax.plot(*point, "o", mfc="white", mec="tab:red", mew=2, ms=10,
                    zorder=3, clip_on=clip_on)

    S_star, I_star = 1 / R0, mu / (gamma + mu) * (1 - 1 / R0)
    if R0 > 1:
        # DFE is a saddle (unstable); EE is a stable spiral
        plot_eq((1, 0), stable=False)
        plot_eq((S_star, I_star), stable=True)
    elif R0 < 1:
        # DFE is a stable node; EE is a saddle, but unphysical here
        plot_eq((1, 0), stable=True)
        plot_eq((S_star, I_star), stable=False, clip_on=False)
    else:
        # R0==1: DFE and EE collide at a non-hyperbolic point
        ax.plot(1, 0, marker=MarkerStyle("o", fillstyle="left"),
                color="tab:red", mec="tab:red", mew=2, ms=10, zorder=3,
                markerfacecoloralt="white")

    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_xlabel("$S$")
    ax.set_title(rf"$R_0={label}$")

axes[0].set_ylabel("$I$")

fig.tight_layout()
fig.savefig(VIZ_DIR / "sir_bifurcation_comic.pdf")
