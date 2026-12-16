"""Shared model, data I/O and result saving for the bearing-range particle filter comparison.

Model (2D constant turn, Stone Soup's ConstantTurn; state [x, vx, y, vy, w], w = turn rate):
    s = sin(w dt), c = cos(w dt)
    x'  = x + s/w vx - vy/w (1 - c)        vx' = vx c - vy s
    y'  = vx/w (1 - c) + y + vy s/w        vy' = vx s + vy c        w' = w
    plus Gaussian noise with covariance Q = blockdiag(q G, q G, q_w dt), G = [[dt^3/3, dt^2/2],
    [dt^2/2, dt]].
Measurement (Stone Soup's CartesianToBearingRange, sensor at (SX, SY)):
    bearing = atan2(y - SY, x - SX), range = sqrt((x - SX)^2 + (y - SY)^2), noise sd SIG_B, SIG_R.

Implementations (see README.md):
    stonesoup        stock components (ParticlePredictor, ParticleUpdater, SystematicResampler);
                     draws its own random numbers.
    rust_matched     Stone Soup's algorithm step for step, including its resampler (stable sort of
                     the log weights, search of the log-CDF).
    rust_optimised   the same prediction and likelihood; resampling without the sort, on the
                     unnormalised linear-scale CDF.
Shared random numbers (generate.py) are drawn once for N_MAX particles; a run with N particles
uses the first N. Process noise for particle i is L eps[t, i], L the Cholesky factor of Q:
    [L00 e0, L10 e0 + L11 e1, L00 e2, L10 e2 + L11 e3, LW e4].
The resampling offset is u[t] / N. For the shared-noise check, Stone Soup is given the same
process noise and offsets at run time (pf_stonesoup.py --check).
"""
import json
from pathlib import Path

import numpy as np

T = 100
DT = 1.0
Q_LIN = 1.0           # acceleration noise diffusion coefficient, each axis (m^2 s^-3)
Q_TURN = 2e-4         # turn-rate noise diffusion coefficient (rad^2 s^-3)
SX, SY = 0.0, 0.0     # sensor position
SIG_B = 0.02          # bearing noise sd (rad), about 1.15 degrees
SIG_R = 20.0          # range noise sd (m)
X0 = np.array([-1500.0, 10.0, 1000.0, 0.0, 0.0])   # initial truth [x, vx, y, vy, w]
SQRT_P0 = np.array([20.0, 2.0, 20.0, 2.0, 0.03])   # prior sd, prior mean = X0

NS = (1_000, 10_000, 100_000)
N_MAX = max(NS)
REPS = {1_000: 50, 10_000: 20, 100_000: 5}
WARMUP = 2

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output" / "pf_bearing_range"
DATA = OUT / "data"
RESULTS = OUT / "results"


def noise_covar():
    """Measurement noise covariance as Stone Soup is given it."""
    return np.diag([SIG_B ** 2, SIG_R ** 2])


def chol_q():
    """Cholesky factor entries of Q: (L00, L10, L11) per linear axis and LW."""
    g = np.array([[DT ** 3 / 3, DT ** 2 / 2], [DT ** 2 / 2, DT]]) * Q_LIN
    l = np.linalg.cholesky(g)
    return l[0, 0], l[1, 0], l[1, 1], np.sqrt(Q_TURN * DT)


def consts():
    """Constants every implementation reads from data/consts.bin, so all use identical values.
    MVN_*: SciPy's multivariate_normal.logpdf for the measurement noise, as Stone Soup calls it:
    logpdf = -0.5 (MVN_CONST + (d_b MVN_U0)^2 + (d_r MVN_U1)^2)."""
    from scipy.stats import _multivariate as mv
    from scipy.stats import multivariate_normal
    _, _, cov = multivariate_normal._process_parameters(None, noise_covar(), False)
    lp = cov._LP
    assert lp[0, 1] == 0 and lp[1, 0] == 0, "whitening matrix not diagonal"
    l00, l10, l11, lw = chol_q()
    return {
        "DT": DT, "L00": l00, "L10": l10, "L11": l11, "LW": lw, "SX": SX, "SY": SY,
        "PI": np.pi, "TWO_PI": 2.0 * np.pi,
        "MVN_U0": lp[0, 0], "MVN_U1": lp[1, 1],
        "MVN_CONST": float(cov.rank * mv._LOG_2PI + cov.log_pdet),
        **{f"M0_{k}": v for k, v in enumerate(X0)},
        **{f"SP0_{k}": v for k, v in enumerate(SQRT_P0)},
    }


CONST_NAMES = ["DT", "L00", "L10", "L11", "LW", "SX", "SY", "PI", "TWO_PI", "MVN_U0", "MVN_U1",
               "MVN_CONST", *(f"M0_{k}" for k in range(5)), *(f"SP0_{k}" for k in range(5))]


def load_shared(n):
    """z (T, 2) [bearing, range], e0 (n, 5), eps (T, n, 5), u (T,), all float64."""
    z = np.fromfile(DATA / "z.bin").reshape(T, 2)
    e0 = np.fromfile(DATA / "e0.bin", np.float32).reshape(N_MAX, 5)[:n].astype(np.float64)
    eps = np.fromfile(DATA / "eps.bin", np.float32).reshape(T, N_MAX, 5)[:, :n].astype(np.float64)
    u = np.fromfile(DATA / "u.bin", np.float32).astype(np.float64)
    return z, e0, eps, u


def load_consts():
    return dict(zip(CONST_NAMES, np.fromfile(DATA / "consts.bin")))


def truth():
    return json.loads((DATA / "truth.json").read_text())


def save(name, n, times, logzs):
    RESULTS.mkdir(parents=True, exist_ok=True)
    np.savetxt(RESULTS / f"{name}_N{n}.csv", np.column_stack([times, logzs]), delimiter=",",
               header="time_s,logZ", comments="", fmt="%.17g")
    t = np.asarray(times) * 1e3
    print(f"{name:>16s} N={n:>7d}: median {np.median(t):10.3f} ms  (IQR {np.percentile(t, 25):.3f}-"
          f"{np.percentile(t, 75):.3f})  logZ {logzs[-1]:.6f}", flush=True)
