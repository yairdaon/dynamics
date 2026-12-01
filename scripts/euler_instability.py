"""Illustrates Euler's method producing a negative (unphysical) I when
the step size dt is too large relative to 1/gamma.
Output: visualizations/euler_instability.pdf"""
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

fig, ax = plt.subplots(figsize=(8, 6))

dt_small = 0.5
n_small = int(150 / dt_small)
_, I_small = euler(S0, I0, beta, gamma, dt_small, n_small)
t_small = np.arange(n_small) * dt_small
ax.plot(t_small, I_small, color="black", lw=1.5, label=rf"$dt={dt_small}$ days")

dt_large = 15
n_large = 10
_, I_large = euler(S0, I0, beta, gamma, dt_large, n_large)
t_large = np.arange(n_large) * dt_large
ax.plot(t_large, I_large, "o-", color="tab:red", lw=1.5, ms=6,
        label=rf"$dt={dt_large}$ days")

ax.axhline(0, color="gray", lw=0.8, ls=":")
ax.set_xlabel("time (days)")
ax.set_ylabel("$I$")
ax.legend(fontsize=14)

fig.tight_layout()
fig.savefig(VIZ_DIR / "euler_instability.pdf")
