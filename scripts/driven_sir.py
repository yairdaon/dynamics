"""Periodic driven SIR: I(t) time series over a few decades, colored by
outbreak size (red = large, blue = small), for two forcing amplitudes --
beta1=0.05 (annual cycle) and beta1=0.185 (biennial cycle), plotted as
separate single-panel figures (one per section of the chapter). Integrated
in log-space (see Log-transformations section) -- I's deep fadeouts
otherwise send a linear-space solver's step size to zero.
Output: visualizations/driven_sir_annual.pdf and
visualizations/driven_sir_biennial.pdf"""
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import find_peaks
import matplotlib.pyplot as plt

plt.rcParams["font.size"] = 20

OUT_DIR = Path(__file__).resolve().parent.parent
VIZ_DIR = OUT_DIR / "visualizations"

mu, gamma = 0.02, 365.0 / 13.0
R0 = 17.0
beta0 = R0 * (gamma + mu)


def simulate(beta1, t_total=300):
    def rhs(t, y):
        logS, logI = y
        S = np.exp(logS)
        b = beta0 * (1.0 + beta1 * np.cos(2.0 * np.pi * t))
        return [mu * (1 - S) / S - b * np.exp(logI), b * S - (gamma + mu)]

    return solve_ivp(rhs, [0, t_total], [np.log(0.1), np.log(1e-3)],
                      method="LSODA", rtol=1e-9, atol=1e-11,
                      dense_output=True)


def plot_panel(ax, beta1, title):
    sol = simulate(beta1)
    # Compute over a buffer 2 years wider than the display window so the
    # trailing (and leading) peak is fully captured before classification --
    # otherwise the last partial peak gets judged by an incomplete
    # rise/fall and miscolored.
    t0, t1 = 250, 262
    t = np.linspace(t0 - 1, t1 + 1, 18000)
    logS, logI = sol.sol(t)
    I = np.exp(logI)

    peaks, _ = find_peaks(I)
    troughs = [0]
    for a, b_ in zip(peaks[:-1], peaks[1:]):
        troughs.append(a + np.argmin(I[a:b_]))
    troughs.append(len(I) - 1)

    heights = I[peaks]
    if heights.max() - heights.min() < 1e-2 * heights.mean():
        # all peaks effectively equal (annual cycle): don't split by
        # median, which would alternate colors on floating-point noise
        is_large = np.zeros(len(heights), dtype=bool)
    else:
        is_large = heights > np.median(heights)

    for k in range(len(troughs) - 1):
        lo, hi = troughs[k], troughs[k + 1] + 1
        seg = slice(lo, hi)
        mask = (t[seg] >= t0) & (t[seg] <= t1)  # clip to the display window
        if not mask.any():
            continue
        color = "tab:red" if is_large[k] else "tab:blue"
        ax.semilogy(t[seg][mask] - t0, I[seg][mask], color=color)
    ax.set_xlabel("t (years)")
    ax.set_title(title)


fig1, ax1 = plt.subplots(figsize=(12, 5.5))
plot_panel(ax1, 0.05, "")
ax1.set_ylabel("I(t)")
fig1.tight_layout()
fig1.savefig(VIZ_DIR / "driven_sir_annual.pdf")

fig2, ax2 = plt.subplots(figsize=(12, 5.5))
plot_panel(ax2, 0.185, "")
ax2.set_ylabel("I(t)")
fig2.tight_layout()
fig2.savefig(VIZ_DIR / "driven_sir_biennial.pdf")
