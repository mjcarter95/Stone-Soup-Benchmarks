"""Stone Soup GNN multi-target tracker on the shared scenario (stock components only).

    KalmanPredictor / KalmanUpdater on CombinedLinearGaussianTransitionModel(2 x ConstantVelocity)
    and LinearGaussian position measurement;
    MultiMeasurementInitiator (min_points MIN_POINTS) with its own GNN;
    CovarianceBasedDeleter; MultiTargetTracker.

Experiments (--experiment; see README.md, "Experiments"):
    all_pairs  (a) DistanceHypothesiser (Mahalanobis, missed_distance GATE) + GNNWith2DAssignment.
                   Every track is scored against every detection: O(tracks x detections).
    kdtree     (b) DetectionKDTreeGNN2D: a k-d tree on the detections passes each track only the
                   detections within radius k * max(diag(S)) of its predicted measurement.
                   k = GATE * sqrt(2 / R) makes this contain every detection inside the
                   Mahalanobis gate (lambda_max(S) <= trace(S) <= 2 max(diag S), and
                   max(diag S) >= R), so the associations are the same as all_pairs.
The chosen associator is used for both the main tracker and the initiator.

Each scan is timed from detections in (Detection objects already built) to tracks out.
Writes results/stonesoup_<experiment>_scans.csv and _tracks.bin (see common.save).
"""
import argparse
import time
from datetime import datetime, timedelta

import numpy as np
from stonesoup.dataassociator.neighbour import GNNWith2DAssignment
from stonesoup.dataassociator.tree import DetectionKDTreeGNN2D
from stonesoup.deleter.error import CovarianceBasedDeleter
from stonesoup.hypothesiser.distance import DistanceHypothesiser
from stonesoup.initiator.simple import MultiMeasurementInitiator
from stonesoup.measures import Mahalanobis
from stonesoup.models.measurement.linear import LinearGaussian
from stonesoup.models.transition.linear import (CombinedLinearGaussianTransitionModel,
                                                ConstantVelocity)
from stonesoup.predictor.kalman import KalmanPredictor
from stonesoup.tracker.simple import MultiTargetTracker
from stonesoup.types.detection import Detection
from stonesoup.types.state import GaussianState
from stonesoup.updater.kalman import KalmanUpdater

from common import (DELETE_COVAR_TRACE, DT, GATE, INIT_VEL_VAR, MIN_POINTS, Q_CV, R, TRACK_COLS,
                    load_scenario, save)

EXPERIMENTS = ("all_pairs", "kdtree")
START = datetime(2026, 1, 1)


def build(experiment):
    transition = CombinedLinearGaussianTransitionModel([ConstantVelocity(Q_CV), ConstantVelocity(Q_CV)])
    measurement = LinearGaussian(ndim_state=4, mapping=(0, 2), noise_covar=np.diag([R, R]))
    predictor = KalmanPredictor(transition)
    updater = KalmanUpdater(measurement)

    def associator():
        hyp = DistanceHypothesiser(predictor, updater, measure=Mahalanobis(), missed_distance=GATE)
        if experiment == "all_pairs":
            return GNNWith2DAssignment(hyp)
        return DetectionKDTreeGNN2D(hypothesiser=hyp, predictor=predictor, updater=updater,
                                    max_distance_covariance_multiplier=GATE * np.sqrt(2 / R))

    deleter = CovarianceBasedDeleter(covar_trace_thresh=DELETE_COVAR_TRACE)
    initiator = MultiMeasurementInitiator(
        prior_state=GaussianState(np.zeros(4), np.diag([0.0, INIT_VEL_VAR, 0.0, INIT_VEL_VAR])),
        measurement_model=measurement, deleter=deleter, data_associator=associator(),
        updater=updater, min_points=MIN_POINTS)
    tracker = MultiTargetTracker(initiator=initiator, deleter=deleter, detector=None,
                                 data_associator=associator(), updater=updater)
    return tracker, measurement


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", choices=EXPERIMENTS, default="kdtree")
    ap.add_argument("--scans", type=int, default=None, help="only the first SCANS scans (testing)")
    args = ap.parse_args(argv)

    _, dets, meta = load_scenario()
    num_scans = meta["NUM_SCANS"] if args.scans is None else min(args.scans, meta["NUM_SCANS"])
    name = f"stonesoup_{args.experiment}"
    tracker, measurement = build(args.experiment)

    # Build every Detection up front so object construction is not timed.
    scans = []
    for k in range(num_scans):
        t = START + timedelta(seconds=k * DT)
        rows = dets[dets[:, 0] == k]
        scans.append((t, {Detection(np.array([[zx], [zy]]), timestamp=t, measurement_model=measurement)
                          for zx, zy in rows[:, 2:4]}))
    tracker.detector_iter = iter(scans)

    track_ids, rows_out, scan_stats = {}, [], []
    for k in range(num_scans):
        t0 = time.perf_counter()
        _, tracks = next(tracker)
        dt = time.perf_counter() - t0

        for tr in tracks:
            rows_out.append([k, track_ids.setdefault(tr.id, len(track_ids)),
                             *np.ravel(tr.state_vector), *np.ravel(tr.covar)])
        scan_stats.append({"scan": k, "time_s": dt, "n_detections": len(scans[k][1]),
                           "n_confirmed": len(tracks),
                           "n_tentative": len(tracker.initiator.holding_tracks)})
        s = scan_stats[-1]
        print(f"  {name} scan {k:3d}: {dt:8.3f} s  dets {s['n_detections']:5d}  "
              f"confirmed {s['n_confirmed']:5d}  tentative {s['n_tentative']:5d}", flush=True)
    save(name, scan_stats, np.array(rows_out, dtype=float).reshape(-1, TRACK_COLS))


if __name__ == "__main__":
    main()
