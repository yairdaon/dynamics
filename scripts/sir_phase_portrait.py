"""Phase portraits of the basic SIR model in the (S,I) plane, for
R0>1 and R0<1.
Output: visualizations/sir_phase_portrait.pdf"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["font.size"] = 24
VIZ_DIR = Path(__file__).resolve().parent.parent / "visualizations"

cases = [
    (r"$R_0=2>1$", 2.0, 1.0),
    (r"$R_0=0.5<1$", 0.5, 1.0),
]

grid = np.linspace(0, 1, 25)
S, I = np.meshgrid(grid, grid)
mask = S + I > 1

fig, axes = plt.subplots(1, 2, figsize=(14, 7))

for ax, (title, beta, gamma) in zip(axes, cases):
    U = -beta * S * I
    V = beta * S * I - gamma * I
    U_masked = np.where(mask, np.nan, U)
    V_masked = np.where(mask, np.nan, V)
    ax.streamplot(S, I, U_masked, V_masked, color="black", density=0.9,
                  linewidth=0.8, arrowsize=1.2)

    # threshold S=gamma/beta, if inside [0,1]
    S_star = gamma / beta
    if S_star <= 1:
        ax.axvline(S_star, color="tab:red", ls="--", lw=1.5,
                    label=rf"threshold $S=\gamma/\beta={S_star:g}$")

    ax.plot([1, 0], [0, 1], color="gray", lw=0.8, ls=":")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("$S$")
    ax.set_ylabel("$I$")
    ax.set_aspect("equal")

axes[0].legend(loc="upper right", fontsize=18, framealpha=0.9)

fig.tight_layout()
fig.savefig(VIZ_DIR / "sir_phase_portrait.pdf")
