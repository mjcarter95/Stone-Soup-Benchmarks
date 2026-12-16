"""(a'') Python + SciPy: the NumPy filter with SciPy's convenience functions where they apply.

  scipy          scipy.stats.norm.logpdf(y, loc=x, scale=sqrt(R)) for the weights (parameters
                 passed on every call) and scipy.special.logsumexp for normalisation / log Z
  scipy_frozen   the same with the distribution created once: norm(scale=sqrt(R)).logpdf(y - x)

Noise is shared (data/*.bin), so SciPy's random sampling is not involved. Systematic
resampling uses the same NumPy cumsum + searchsorted as pf_numpy.py (SciPy has no resampler).
"""
import math
import time

import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm

from common import A, DTYPE, N, P0, Q, R, REPS, WARMUP, load_shared, save

LOG_N = math.log(N)
AR = np.arange(N, dtype=DTYPE)
A_, SQ_, SP_ = (DTYPE.type(v) for v in (A, math.sqrt(Q), math.sqrt(P0)))
SD = math.sqrt(R)


def pf(y, e0, eps, u, frozen=False):
    lik = norm(loc=0.0, scale=SD) if frozen else None
    x = SP_ * e0
    logZ = 0.0
    for t in range(y.shape[0]):
        x = A_ * x + SQ_ * eps[t]
        logw = lik.logpdf(y[t] - x) if frozen else norm.logpdf(y[t], loc=x, scale=SD)
        lse = logsumexp(logw)
        logZ += float(lse) - LOG_N
        cdf = np.cumsum(np.exp(logw - lse))
        idx = np.minimum(np.searchsorted(cdf, (AR + u[t]) * (cdf[-1] / N)), N - 1)
        x = x[idx]
    return logZ


def main():
    y, e0, eps, u = load_shared()
    for name, frozen in [("scipy", False), ("scipy_frozen", True)]:
        times, logzs = [], []
        for rep in range(WARMUP + REPS):
            t0 = time.perf_counter()
            lz = pf(y, e0, eps, u, frozen)
            dt = time.perf_counter() - t0
            if rep >= WARMUP:
                times.append(dt)
                logzs.append(lz)
        save(name, times, logzs)


if __name__ == "__main__":
    main()
