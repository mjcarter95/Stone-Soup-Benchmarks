"""Shared scenario, tracker settings, I/O and scoring for the multi-target tracking comparison.

Scenario (generate.py, plain NumPy so any implementation can read it):
    2D nearly-constant-velocity targets, state [x, vx, y, vy], dt = 1, diffusion Q_CV.
    N_TARGETS targets at scan 0; afterwards each dies with probability DEATH_PROBABILITY per scan
    and Poisson(BIRTH_RATE) are born, so about N_TARGETS are alive throughout.
    Births: position N(0, (SIDE/6)^2), velocity N(0, BIRTH_VEL_VAR).
    Each live target is detected with probability PD: z = [x, y] + N(0, R).
    Clutter: Poisson(CLUTTER_RATE) points uniform over the SIDE x SIDE square.
The region's area (SIDE**2) and CLUTTER_RATE both grow in proportion to N_TARGETS, so target and
clutter densities stay fixed: each track has about the same number of nearby detections whatever
N_TARGETS is. Detections per scan are about 1.5 N_TARGETS.

Tracker (same settings in every implementation):
    Kalman filter on the CV model, linear position measurement;
    global nearest neighbour (2D assignment) with a Mahalanobis gate GATE;
    a two-stage initiator: unassociated detections start tentative tracks (prior velocity
    variance INIT_VEL_VAR) that are themselves associated by GNN and confirmed after MIN_POINTS
    detections; tracks are deleted when the trace of their covariance exceeds DELETE_COVAR_TRACE.

Files in output/multi_target_tracking/data/ (float64, little-endian, row-major):
    truth.bin       rows [scan, target_id, x, vx, y, vy]
    detections.bin  rows [scan, target_id (-1 = clutter), zx, zy], shuffled within each scan
    meta.json       the parameters below plus counts
"""
import json
import os
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

SEED = int(os.environ.get("MTT_SEED", 1984))   # override to test other scenarios
N_TARGETS = 1000
NUM_SCANS = 30
WARMUP_SCANS = 10      # scans excluded from steady-state timing (track start-up)
DT = 1.0

# Ground truth
Q_CV = 0.005
DEATH_PROBABILITY = 0.02
BIRTH_RATE = DEATH_PROBABILITY * N_TARGETS
BIRTH_VEL_VAR = 0.25
SIDE = 120.0 * np.sqrt(N_TARGETS / 33)

# Sensor
R = 0.25               # measurement noise variance per axis
PD = 0.9
CLUTTER_RATE = 20.0 * N_TARGETS / 33
CLUTTER_DENSITY = CLUTTER_RATE / SIDE**2

# Tracker
GATE = 3.0             # Mahalanobis distance gate (GNN missed distance)
INIT_VEL_VAR = 1.0     # tentative-track prior velocity variance (position from detection)
MIN_POINTS = 3
DELETE_COVAR_TRACE = 2.0

OSPA_C, OSPA_P = 10.0, 1

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output" / "multi_target_tracking"
DATA = OUT / "data"
RESULTS = OUT / "results"


def cv_matrices(dt=DT, q=Q_CV):
    """4x4 transition F and process noise Q for state [x, vx, y, vy]."""
    f = np.array([[1.0, dt], [0.0, 1.0]])
    qb = q * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
    z = np.zeros((2, 2))
    return np.block([[f, z], [z, f]]), np.block([[qb, z], [z, qb]])


def params():
    return {k: (float(v) if isinstance(v, (float, np.floating)) else v)
            for k, v in globals().items() if k.isupper() and isinstance(v, (int, float))}


def load_scenario():
    """Return truth (n, 6), detections (m, 4) and meta dict."""
    truth = np.fromfile(DATA / "truth.bin", dtype="<f8").reshape(-1, 6)
    dets = np.fromfile(DATA / "detections.bin", dtype="<f8").reshape(-1, 4)
    return truth, dets, json.loads((DATA / "meta.json").read_text())


def ospa(X, Y, c=OSPA_C, p=OSPA_P):
    """OSPA distance between two sets of 2D positions (rows)."""
    m, n = len(X), len(Y)
    if m == 0 and n == 0:
        return 0.0
    if m == 0 or n == 0:
        return c
    D = np.minimum(np.linalg.norm(X[:, None, :] - Y[None, :, :], axis=2), c) ** p
    r, k = linear_sum_assignment(D)
    return float(((D[r, k].sum() + c**p * abs(m - n)) / max(m, n)) ** (1 / p))


TRACK_COLS = 22   # scan, track_id, mean (4), covariance (16, row-major)
# Per-scan stage times (seconds), exclusive of each other; "other" = time_s minus their sum.
#   scoring     prediction, candidate search (k-d tree / grid) and Mahalanobis distances
#   assignment  GNN assignment, given the scored candidates
#   update      Kalman updates
#   delete      covariance deletion test
STAGES = ("scoring", "assignment", "update", "delete")
SCAN_COLS = ("scan", "time_s", "n_detections", "n_confirmed", "n_tentative") + tuple(f"{s}_s" for s in STAGES)


def save(name, scans, tracks):
    """Write results/<name>_scans.csv (per-scan time and counts) and results/<name>_tracks.bin.

    scans:  list of dicts with keys SCAN_COLS (stage times summed over the main tracker and the
            initiator)
    tracks: (k, TRACK_COLS) float64 rows [scan, track_id, x, vx, y, vy, P (16)] of the
            confirmed tracks after each scan, written as raw little-endian float64
    Every implementation writes these two files; compare.py scores and checks them.
    """
    RESULTS.mkdir(parents=True, exist_ok=True)
    np.savetxt(RESULTS / f"{name}_scans.csv", np.array([[s[c] for c in SCAN_COLS] for s in scans]),
               delimiter=",", header=",".join(SCAN_COLS), comments="", fmt="%.9g")
    np.asarray(tracks, dtype="<f8").reshape(-1, TRACK_COLS).tofile(RESULTS / f"{name}_tracks.bin")
    t = np.array([s["time_s"] for s in scans[WARMUP_SCANS:]])
    if len(t) == 0:
        return
    print(f"{name}: steady-state (scans {WARMUP_SCANS}-{len(scans) - 1}) median {np.median(t):.4g} s/scan "
          f"(IQR {np.percentile(t, 25):.4g}-{np.percentile(t, 75):.4g}), "
          f"total {sum(s['time_s'] for s in scans):.4g} s")
