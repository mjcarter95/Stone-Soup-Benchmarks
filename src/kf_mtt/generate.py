"""Simulate the multi-target scenario (ground truth + detections) once; see common.py."""
import json

import numpy as np

from common import (BIRTH_RATE, BIRTH_VEL_VAR, CLUTTER_RATE, DATA, DEATH_PROBABILITY, N_TARGETS,
                    NUM_SCANS, PD, R, SEED, SIDE, cv_matrices, params)


def main():
    rng = np.random.default_rng(SEED)
    F, Q = cv_matrices()
    LQ = np.linalg.cholesky(Q)
    birth_sd = np.sqrt([(SIDE / 6) ** 2, BIRTH_VEL_VAR, (SIDE / 6) ** 2, BIRTH_VEL_VAR])

    def born(n, first_id):
        return np.arange(first_id, first_id + n), rng.standard_normal((n, 4)) * birth_sd

    ids, x = born(N_TARGETS, 0)
    next_id = N_TARGETS
    truth, dets = [], []
    for k in range(NUM_SCANS):
        if k > 0:
            x = x @ F.T + rng.standard_normal(x.shape) @ LQ.T
            keep = rng.random(len(ids)) >= DEATH_PROBABILITY
            ids, x = ids[keep], x[keep]
            new_ids, new_x = born(rng.poisson(BIRTH_RATE), next_id)
            next_id += len(new_ids)
            ids, x = np.concatenate([ids, new_ids]), np.vstack([x, new_x])
        truth.append(np.column_stack([np.full(len(ids), k), ids, x]))

        hit = rng.random(len(ids)) < PD
        z = x[hit][:, [0, 2]] + np.sqrt(R) * rng.standard_normal((hit.sum(), 2))
        n_clutter = rng.poisson(CLUTTER_RATE)
        c = rng.uniform(-SIDE / 2, SIDE / 2, (n_clutter, 2))
        d = np.vstack([np.column_stack([ids[hit], z]), np.column_stack([np.full(n_clutter, -1), c])])
        d = d[rng.permutation(len(d))]
        dets.append(np.column_stack([np.full(len(d), k), d]))

    truth, dets = np.vstack(truth).astype("<f8"), np.vstack(dets).astype("<f8")
    DATA.mkdir(parents=True, exist_ok=True)
    truth.tofile(DATA / "truth.bin")
    dets.tofile(DATA / "detections.bin")
    meta = params() | {"n_truth_rows": len(truth), "n_detection_rows": len(dets),
                       "n_targets_total": int(next_id)}
    (DATA / "meta.json").write_text(json.dumps(meta, indent=1))
    per_scan = np.bincount(dets[:, 0].astype(int))
    alive = np.bincount(truth[:, 0].astype(int))
    print(f"generated {NUM_SCANS} scans: targets alive {alive.min()}-{alive.max()}, "
          f"detections/scan {per_scan.min()}-{per_scan.max()} (clutter {np.mean(dets[:, 1] < 0):.0%}), "
          f"side {SIDE:.0f}")


if __name__ == "__main__":
    main()
