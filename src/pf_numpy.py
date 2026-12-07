"""(a) Pure Python + NumPy (vectorised over particles, Python loop over time)."""
import math
import time

import numpy as np

from common import A, DTYPE, N, P0, Q, R, REPS, WARMUP, load_shared, save

LOG_N = math.log(N)
LOG_NORM = DTYPE.type(-0.5 * math.log(2 * math.pi * R))
AR = np.arange(N, dtype=DTYPE)
A_, SQ_, R_, SP_ = (DTYPE.type(v) for v in (A, math.sqrt(Q), R, math.sqrt(P0)))


def pf(y, e0, eps, u):
    x = SP_ * e0
    logZ = 0.0
    for t in range(y.shape[0]):
        x = A_ * x + SQ_ * eps[t]
        logw = DTYPE.type(-0.5) * (y[t] - x) ** 2 / R_ + LOG_NORM
        m = logw.max()
        cdf = np.cumsum(np.exp(logw - m))
        c = cdf[-1]
        logZ += float(m) + math.log(c) - LOG_N
        idx = np.minimum(np.searchsorted(cdf, (AR + u[t]) * (c / DTYPE.type(N))), N - 1)
        x = x[idx]
    return logZ


def main():
    y, e0, eps, u = load_shared()
    times, logzs = [], []
    for rep in range(WARMUP + REPS):
        t0 = time.perf_counter()
        lz = pf(y, e0, eps, u)
        dt = time.perf_counter() - t0
        if rep >= WARMUP:
            times.append(dt)
            logzs.append(lz)
    save("numpy", times, logzs)


if __name__ == "__main__":
    main()
