"""Push the driven SIR model (Eq. eq:driven) into chaos (beta1=0.3) and
show three views of the result, mirroring the annual/biennial figures
(driven_sir.py, sir_state_space.py) in structure:

  0. I(t) over time, same style as driven_sir_annual.pdf /
     driven_sir_biennial.pdf: unlike those, it never repeats.
  1. The native state (S, I, phi), phi wrapped mod 2pi -- same
     construction as sir_state_space.py's annual/biennial figures.
     For a periodic orbit, overlaying many years reinforces a single
     (or doubled) loop; for a chaotic orbit no two years match, so
     overlaying many years of a *wrapped* phase coordinate produces a
     tangled, hard-to-read mess (this is specific to using phi, not
     elapsed time, as the third coordinate -- see attractor.py for the
     alternative that avoids this fold-back).
  2. A delay-coordinate reconstruction (I_t, I_{t-L}, I_{t-2L}) built
     from I(t) alone (Takens), which does not fold different years on
     top of each other and reveals a much cleaner attractor.

Output: visualizations/driven_sir_chaos_timeseries.pdf,
        visualizations/driven_sir_chaos_raw.pdf,
        visualizations/driven_sir_chaos_embedding.pdf"""
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reconstruction import lagged_coords  # noqa: E402

plt.rcParams["font.size"] = 20

OUT_DIR = Path(__file__).resolve().parent.parent
VIZ_DIR = OUT_DIR / "visualizations"

mu, gamma = 0.02, 365.0 / 13.0
R0 = 17.0
beta0, beta1 = R0 * (gamma + mu), 0.3  # pushed well past the biennial case


def rhs(t, y):
    logS, logI = y
    S = np.exp(logS)
    b = beta0 * (1.0 + beta1 * np.cos(2.0 * np.pi * t))
    return [mu * (1 - S) / S - b * np.exp(logI), b * S - (gamma + mu)]


sol = solve_ivp(rhs, [0, 700], [np.log(0.1), np.log(1e-3)], method="LSODA",
                 rtol=1e-9, atol=1e-11, dense_output=True)

# --- 0. I(t) time series, same window as the state-space plot below ---
t0, n_years = 400.5, 40  # burn-in, then settled chaotic trajectory
t = np.linspace(t0, t0 + n_years, n_years * 2000)
S, I = np.exp(sol.sol(t))

fig0, ax0 = plt.subplots(figsize=(12, 5.5))
ax0.semilogy(t - t0, I, color="black", lw=0.8)
ax0.set_xlabel("t (years)")
ax0.set_ylabel("I(t)")
fig0.tight_layout()
fig0.savefig(VIZ_DIR / "driven_sir_chaos_timeseries.pdf")

# --- 1. raw (S, log I, phi) state space, many years overlaid ---
logI = np.log10(I)
phi = ((2 * np.pi * t + np.pi) % (2 * np.pi)) - np.pi

breaks = np.where(np.diff(phi) < 0)[0] + 1
runs = np.split(np.arange(len(t)), breaks)

fig = plt.figure(figsize=(10, 9))
ax = fig.add_subplot(111, projection="3d")
for r in runs:
    ax.plot(S[r], logI[r], phi[r], lw=0.6, color="black", alpha=0.5)
ax.set_xlabel("S", labelpad=12)
ax.xaxis.set_major_locator(plt.MaxNLocator(3))
ax.set_ylabel("I", labelpad=12)
ax.set_zlabel("$\\phi$")
ax.view_init(elev=18, azim=-50)
fig.tight_layout()
fig.savefig(VIZ_DIR / "driven_sir_chaos_raw.pdf")

# --- 2. delay-coordinate reconstruction from I(t) alone ---
t_long = np.arange(400.0, 500.0, 1.0 / 365.0)  # daily resolution
I_long = np.exp(sol.sol(t_long)[1])
lag = round(0.25 * 365)  # 3 months, in days (t_long is daily-sampled)
x, y, z = lagged_coords(I_long, lag)

fig2 = plt.figure(figsize=(10, 9))
ax2 = fig2.add_subplot(111, projection="3d")
ax2.plot(x, y, z, lw=0.2, color="black")
ax2.set_xlabel("$I_{t-2L}$")
ax2.set_ylabel("$I_{t-L}$")
ax2.set_zlabel("$I_t$")
ax2.set_xticks([])
ax2.set_yticks([])
ax2.set_zticks([])
ax2.view_init(elev=15, azim=30)
fig2.tight_layout()
fig2.savefig(VIZ_DIR / "driven_sir_chaos_embedding.pdf")
