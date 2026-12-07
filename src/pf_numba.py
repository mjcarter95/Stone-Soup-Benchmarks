"""(a') Python + Numba: explicit loops compiled with @njit (same algorithm as pf.cpp).
Two variants: default (strict IEEE) and fastmath=True."""
import math
import time

import numpy as np
from numba import njit

from common import A, DTYPE, N, P0, Q, R, REPS, WARMUP, load_shared, save

F = DTYPE.type
A_, SQ_, R_, SP_ = (F(v) for v in (A, math.sqrt(Q), R, math.sqrt(P0)))
LOG_NORM = F(-0.5 * math.log(2 * math.pi * R))
LOG_N = math.log(N)


def _pf(y, e0, eps, u):
    n = e0.shape[0]
    x = SP_ * e0
    xn = np.empty(n, F)
    logw = np.empty(n, F)
    cdf = np.empty(n, F)
    logZ = 0.0
    for t in range(y.shape[0]):
        m = F(-np.inf)
        for i in range(n):
            x[i] = A_ * x[i] + SQ_ * eps[t, i]
            d = y[t] - x[i]
            logw[i] = F(-0.5) * d * d / R_ + LOG_NORM
            if logw[i] > m:
                m = logw[i]
        c = F(0.0)
        for i in range(n):
            c += np.exp(logw[i] - m)
            cdf[i] = c
        logZ += m + math.log(c) - LOG_N
        scale = c / F(n)
        j = 0
        for i in range(n):
            target = (F(i) + u[t]) * scale
            while j < n - 1 and cdf[j] < target:
                j += 1
            xn[i] = x[j]
        x, xn = xn, x
    return logZ


VARIANTS = {"numba": njit(_pf), "numba_fastmath": njit(fastmath=True)(_pf)}


def main():
    y, e0, eps, u = load_shared()
    for name, fn in VARIANTS.items():
        t0 = time.perf_counter()
        fn(y, e0, eps, u)
        print(f"{name}: first call {1e3 * (time.perf_counter() - t0):.1f} ms (includes compile)")
        times, logzs = [], []
        for rep in range(WARMUP + REPS):
            t0 = time.perf_counter()
            lz = fn(y, e0, eps, u)
            dt = time.perf_counter() - t0
            if rep >= WARMUP:
                times.append(dt)
                logzs.append(lz)
        save(name, times, logzs)


if __name__ == "__main__":
    main()
