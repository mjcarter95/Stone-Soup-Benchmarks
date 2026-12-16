"""Shared model definition, I/O of the ground truth / shared noise, and result saving.

Model (1D linear Gaussian state space):
    x_0 ~ N(0, P0)
    x_t = A x_{t-1} + v_t,  v_t ~ N(0, Q)      t = 1..T
    y_t = x_t + w_t,        w_t ~ N(0, R)

Bootstrap PF (identical algorithm in every implementation, DTYPE particles, see PF_DTYPE):
    x_i      = sqrt(P0) * e0[i]
    for t:   x_i   = A x_i + sqrt(Q) * eps[t, i]
             lw_i  = -0.5 (y_t - x_i)^2 / R - 0.5 log(2 pi R)
             m     = max lw;  c_i = cumsum(exp(lw - m));  logZ += m + log(c_N) - log N
             idx_i = first j with c_j >= (i + u[t]) * c_N / N      (systematic resampling)
             x_i   = x_idx_i
All random numbers (e0, eps, u) are generated once by generate.py and read by every
implementation, so the particle trajectories are the same up to float rounding.
"""
import json
import os
from pathlib import Path

import numpy as np

A, Q, R, P0 = 0.9, 1.0, 0.5, 1.0
T = 100
N = 1024
REPS = 200
WARMUP = 10

# Sources live in src/particle_filter_fresh/; data, results and figures go in
# output/particle_filter_fresh/ under the project root.
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output" / "particle_filter_fresh"
DATA = OUT / "data"
FIGURES = OUT / "figures"
# Working precision of every implementation: PF_DTYPE=float32 (default) or float64.
# The shared noise is always stored as float32 and upcast on load, so both precisions
# consume the same random numbers.
DTYPE_NAME = os.environ.get("PF_DTYPE", "float32")
assert DTYPE_NAME in ("float32", "float64"), DTYPE_NAME
DTYPE = np.dtype(DTYPE_NAME)
SUFFIX = "" if DTYPE_NAME == "float32" else "_f64"
RESULTS = OUT / f"results{SUFFIX}"


def load_shared():
    """Return y (T,), e0 (N,), eps (T, N), u (T,) as DTYPE arrays."""
    rd = lambda name, shape: np.fromfile(DATA / f"{name}.bin", dtype=np.float32).reshape(shape).astype(DTYPE)
    return rd("y", (T,)), rd("e0", (N,)), rd("eps", (T, N)), rd("u", (T,))


def truth():
    return json.loads((DATA / "truth.json").read_text())


def save(name, times, logzs):
    RESULTS.mkdir(exist_ok=True)
    np.savetxt(RESULTS / f"{name}.csv", np.column_stack([times, logzs]), delimiter=",",
               header="time_s,logZ", comments="", fmt="%.9g")
    t = np.asarray(times) * 1e3
    print(f"{name:>10s}: median {np.median(t):9.3f} ms  (IQR {np.percentile(t, 25):.3f}-"
          f"{np.percentile(t, 75):.3f})  logZ {logzs[-1]:.5f}")
