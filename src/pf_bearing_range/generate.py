"""Simulate the target (from the filter's own model) and the bearing-range measurements, and draw
the shared random numbers. Writes output/pf_bearing_range/data/:
    truth.bin   (T, 5) float64 true states after each step
    z.bin       (T, 2) float64 measurements [bearing, range]
    e0.bin      (N_MAX, 5) float32 standard normals for the initial particles
    eps.bin     (T, N_MAX, 5) float32 standard normals for the process noise
    u.bin       (T,) float32 uniforms for systematic resampling
    consts.bin  float64 constants in common.CONST_NAMES order
    truth.json  parameters and summary
"""
import json

import numpy as np

from common import (CONST_NAMES, DATA, N_MAX, SIG_B, SIG_R, SQRT_P0, SX, SY, T, X0, chol_q,
                    consts)


def propagate(s, dt):
    """Stone Soup's ConstantTurn.function, without noise."""
    x, vx, y, vy, w = s
    sn, cs = np.sin(w * dt), np.cos(w * dt)
    return np.array([x + sn / w * vx - vy / w * (1. - cs), vx * cs - vy * sn,
                     vx / w * (1. - cs) + y + vy * sn / w, vx * sn + vy * cs, w])


def main(seed=0):
    rng = np.random.default_rng(seed)
    l00, l10, l11, lw = chol_q()
    c = consts()
    assert list(c) == CONST_NAMES
    s = X0.copy()
    s[4] = 1e-9   # avoid an exact zero turn rate in the truth
    states, zs = [], []
    for _ in range(T):
        e = rng.standard_normal(5)
        s = propagate(s, c["DT"]) + np.array([l00 * e[0], l10 * e[0] + l11 * e[1], l00 * e[2],
                                              l10 * e[2] + l11 * e[3], lw * e[4]])
        dx, dy = s[0] - SX, s[2] - SY
        zs.append([np.arctan2(dy, dx) + SIG_B * rng.standard_normal(),
                   np.hypot(dx, dy) + SIG_R * rng.standard_normal()])
        states.append(s)
    states, zs = np.array(states), np.array(zs)
    zs[:, 0] = (zs[:, 0] + np.pi) % (2 * np.pi) - np.pi
    DATA.mkdir(parents=True, exist_ok=True)
    states.tofile(DATA / "truth.bin")
    zs.tofile(DATA / "z.bin")
    rng.standard_normal((N_MAX, 5), dtype=np.float32).tofile(DATA / "e0.bin")
    rng.standard_normal((T, N_MAX, 5), dtype=np.float32).tofile(DATA / "eps.bin")
    rng.random(T, dtype=np.float32).tofile(DATA / "u.bin")
    np.array([c[k] for k in CONST_NAMES]).tofile(DATA / "consts.bin")
    turn = states[:, 4]
    speed = np.hypot(states[:, 1], states[:, 3])
    rng_ = np.hypot(states[:, 0] - SX, states[:, 2] - SY)
    heading = np.unwrap(np.arctan2(states[:, 3], states[:, 1]))
    info = {"seed": seed, "T": T, "N_MAX": N_MAX, "turn_rate_range": [turn.min(), turn.max()],
            "speed_range": [speed.min(), speed.max()], "range_range": [rng_.min(), rng_.max()],
            "heading_change_deg": float(np.degrees(heading[-1] - heading[0])),
            "SIG_B": SIG_B, "SIG_R": SIG_R, "X0": X0.tolist(), "SQRT_P0": SQRT_P0.tolist()}
    (DATA / "truth.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
