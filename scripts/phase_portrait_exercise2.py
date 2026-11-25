"""Phase portrait for Exercise 2 (odes.tex): A = [[0,1],[1,0]], a saddle,
with the eigenvector directions marked. Output:
visualizations/phase_portrait_exercise2.pdf"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["font.size"] = 16
VIZ_DIR = Path(__file__).resolve().parent.parent / "visualizations"

grid = np.linspace(-2, 2, 25)
X, Y = np.meshgrid(grid, grid)
U, V = Y, X  # A = [[0,1],[1,0]]

fig, ax = plt.subplots(figsize=(6, 6))
ax.streamplot(X, Y, U, V, color="black", density=0.9, linewidth=0.8, arrowsize=1.2)
ax.plot(0, 0, "ko", ms=6)

s = np.linspace(-2, 2, 10)
ax.plot(s, s, color="tab:red", lw=2, ls="--", label=r"$v_1=(1,1)$, $\lambda_1=1$")
ax.plot(s, -s, color="tab:blue", lw=2, ls="--", label=r"$v_2=(1,-1)$, $\lambda_2=-1$")

ax.set_xlabel("$x$")
ax.set_ylabel("$y$")
ax.set_xlim(-2, 2)
ax.set_ylim(-2, 2)
ax.set_aspect("equal")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=13)

fig.tight_layout()
fig.savefig(VIZ_DIR / "phase_portrait_exercise2.pdf")
