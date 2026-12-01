"""Basic illustration of Euler's method applied to the SIR model:
I(t) computed with three step sizes dt = 8, 1, 1/10 days.
Output: visualizations/euler_basic.pdf"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["font.size"] = 18
VIZ_DIR = Path(__file__).resolve().parent.parent / "visualizations"


def euler(S0, I0, beta, gamma, dt, n):
    S, I = np.zeros(n), np.zeros(n)
    S[0], I[0] = S0, I0
    for t in range(n - 1):
        dS = -beta * S[t] * I[t]
        dI = beta * S[t] * I[t] - gamma * I[t]
        S[t + 1] = S[t] + dS * dt
        I[t + 1] = I[t] + dI * dt
    return S, I


gamma = 1 / 13  # per day
R0 = 3
beta = R0 * gamma
S0, I0 = 0.99, 0.01

T = 104  # days
dts = [8, 1, 0.1]
styles = [
    dict(fmt="o-", color="tab:red", lw=2, ms=8),
    dict(fmt="-", color="tab:orange", lw=1.5, ms=0),
    dict(fmt="-", color="black", lw=1.5, ms=0),
]

fig, ax = plt.subplots(figsize=(8, 6))
for dt, style in zip(dts, styles):
    n = int(T / dt) + 1
    _, I = euler(S0, I0, beta, gamma, dt, n)
    t = np.arange(n) * dt
    fmt = style.pop("fmt")
    ax.plot(t, I, fmt, label=rf"$dt={dt:g}$", **style)

ax.set_xlabel("time (days)")
ax.set_ylabel("prevalence")
ax.legend(fontsize=14)

fig.tight_layout()
fig.savefig(VIZ_DIR / "euler_basic.pdf")
