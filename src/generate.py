"""Generate ground truth (states, observations, exact Kalman log-likelihood) and the
shared random numbers consumed by every PF implementation. Writes float32 .bin files."""
import json
import math

import numpy as np

from common import A, DATA, N, P0, Q, R, T


def kalman_loglik(ys):
    m, P, ll = 0.0, P0, 0.0
    for y in ys.astype(np.float64):
        m, P = A * m, A * A * P + Q
        S = P + R
        ll += -0.5 * (math.log(2 * math.pi * S) + (y - m) ** 2 / S)
        K = P / S
        m, P = m + K * (y - m), (1 - K) * P
    return ll


def main(seed=0):
    rng = np.random.default_rng(seed)
    x, xs, ys = rng.normal(0.0, math.sqrt(P0)), [], []
    for _ in range(T):
        x = A * x + rng.normal(0.0, math.sqrt(Q))
        xs.append(x)
        ys.append(x + rng.normal(0.0, math.sqrt(R)))
    shared = {
        "x_true": np.asarray(xs, np.float32),
        "y": np.asarray(ys, np.float32),
        "e0": rng.standard_normal(N, dtype=np.float32),
        "eps": rng.standard_normal((T, N), dtype=np.float32),
        "u": rng.random(T, dtype=np.float32),
    }
    DATA.mkdir(exist_ok=True)
    for k, v in shared.items():
        v.tofile(DATA / f"{k}.bin")
    ll = kalman_loglik(shared["y"])
    (DATA / "truth.json").write_text(json.dumps({"kalman_loglik": ll, "T": T, "N": N, "seed": seed}))
    print(f"T={T} N={N}  Kalman log-likelihood = {ll:.5f}")


if __name__ == "__main__":
    main()
