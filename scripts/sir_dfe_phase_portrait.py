"""Full phase portrait of the SIR model WITH DEMOGRAPHICS, for R0>1
and R0<1. R0>1: the DFE (1,0) is a saddle and there is a stable
endemic equilibrium (S*,I*). R0<1: the DFE is the only equilibrium
and it is a stable node.
Output: visualizations/sir_dfe_phase_portrait.pdf"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["font.size"] = 22
VIZ_DIR = Path(__file__).resolve().parent.parent / "visualizations"

mu, gamma = 0.1, 1.0
cases = [2.0 * (gamma + mu), 0.5 * (gamma + mu)]  # beta, for R0=2 and R0=0.5

grid = np.linspace(0, 1, 30)
S, I = np.meshgrid(grid, grid)
mask = S + I > 1

fig, axes = plt.subplots(1, 2, figsize=(14, 7))

for ax, beta in zip(axes, cases):
    R0 = beta / (gamma + mu)
    U = mu * (1 - S) - beta * S * I
    V = beta * S * I - (gamma + mu) * I
    U_masked = np.where(mask, np.nan, U)
    V_masked = np.where(mask, np.nan, V)
    ax.streamplot(S, I, U_masked, V_masked, color="black", density=1.1,
                  linewidth=0.8, arrowsize=1.2)

    # filled circle = stable equilibrium, open circle = unstable
    dfe_stable = R0 < 1
    ax.plot(1, 0, "o", ms=10, zorder=3,
            mfc="black" if dfe_stable else "white",
            mec="black", mew=2)
    if R0 > 1:
        S_star = 1 / R0
        I_star = mu / (gamma + mu) * (1 - 1 / R0)
        ax.plot(S_star, I_star, "o", color="black", ms=10, zorder=3)

    ax.plot([1, 0], [0, 1], color="gray", lw=0.8, ls=":")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("$S$")
    ax.set_ylabel("$I$")
    ax.set_aspect("equal")

fig.tight_layout()
fig.savefig(VIZ_DIR / "sir_dfe_phase_portrait.pdf")
