"""(b) JAX on CPU: eager (no jax.jit; ops dispatched one at a time from a Python loop)
vs jit (whole filter compiled with lax.scan over time)."""
import os

os.environ["JAX_PLATFORMS"] = "cpu"
from common import DTYPE_NAME

if DTYPE_NAME == "float64":
    os.environ["JAX_ENABLE_X64"] = "1"

import math
import time

import jax
import jax.numpy as jnp
from jax import lax

from common import A, DTYPE, N, P0, Q, R, REPS, WARMUP, load_shared, save

LOG_N = math.log(N)
LOG_NORM = -0.5 * math.log(2 * math.pi * R)


def step(carry, inp):
    x, logZ = carry
    yt, eps_t, u_t = inp
    x = A * x + math.sqrt(Q) * eps_t
    logw = -0.5 * (yt - x) ** 2 / R + LOG_NORM
    m = jnp.max(logw)
    cdf = jnp.cumsum(jnp.exp(logw - m))
    c = cdf[-1]
    logZ = logZ + m + jnp.log(c) - LOG_N
    target = (jnp.arange(N, dtype=DTYPE) + u_t) * (c / N)
    idx = jnp.minimum(jnp.searchsorted(cdf, target), N - 1)
    return (x[idx], logZ), None


def pf_eager(y, e0, eps, u):
    carry = (math.sqrt(P0) * e0, jnp.zeros((), DTYPE))
    for t in range(y.shape[0]):
        carry, _ = step(carry, (y[t], eps[t], u[t]))
    return carry[1]


@jax.jit
def pf_jit(y, e0, eps, u):
    (_, logZ), _ = lax.scan(step, (math.sqrt(P0) * e0, jnp.zeros((), DTYPE)), (y, eps, u))
    return logZ


def bench(name, fn, args):
    t0 = time.perf_counter()
    fn(*args).block_until_ready()
    print(f"{name}: first call {1e3 * (time.perf_counter() - t0):.1f} ms (includes tracing/compile for jit)")
    times, logzs = [], []
    for rep in range(WARMUP + REPS):
        t0 = time.perf_counter()
        lz = fn(*args).block_until_ready()
        dt = time.perf_counter() - t0
        if rep >= WARMUP:
            times.append(dt)
            logzs.append(float(lz))
    save(name, times, logzs)


def main():
    print(jax.devices())
    args = tuple(jnp.asarray(a) for a in load_shared())
    bench("jax_nojit", pf_eager, args)
    bench("jax_jit", pf_jit, args)


if __name__ == "__main__":
    main()
