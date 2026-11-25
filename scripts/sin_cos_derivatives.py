"""Reminder: derivatives of sine and cosine, with values marked at
special points and tangent segments showing the slope.
Output: visualizations/sin_cos_derivatives.pdf"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["font.size"] = 16
VIZ_DIR = Path(__file__).resolve().parent.parent / "visualizations"

x = np.linspace(0, 2 * np.pi, 400)
ticks = [0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi]
tick_labels = ["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 8), sharex=True)

panels = [
    (ax1, np.sin, np.cos, r"$\sin x$", r"$\sin' x=\cos x$"),
    (ax2, np.cos, lambda t: -np.sin(t), r"$\cos x$", r"$\cos' x=-\sin x$"),
]

dx = 0.5
for ax, f, fp, flabel, fplabel in panels:
    ax.plot(x, f(x), color="black", lw=2)
    ax.axhline(0, color="gray", lw=0.8)
    for t in ticks:
        v, dv = f(t), fp(t)
        ax.scatter([t], [v], color="tab:blue", zorder=3, s=25)
        ax.plot([t - dx, t + dx], [v - dv * dx, v + dv * dx],
                color="tab:red", lw=2)
        ax.annotate(f"{int(round(v))}", (t, v), textcoords="offset points",
                    xytext=(0, 10 if v <= 0 else -18), ha="center",
                    color="tab:blue", fontsize=13)
        ax.annotate(f"{int(round(dv))}", (t + dx, v + dv * dx),
                    textcoords="offset points", xytext=(8, 4),
                    ha="left", color="tab:red", fontsize=13)
    ax.set_ylim(-1.6, 1.6)
    ax.set_ylabel(flabel)
    ax.set_title(fplabel, fontsize=15, loc="right", color="black")

ax2.set_xticks(ticks)
ax2.set_xticklabels(tick_labels)
ax2.set_xlabel("$x$")

fig.tight_layout()
fig.savefig(VIZ_DIR / "sin_cos_derivatives.pdf")
