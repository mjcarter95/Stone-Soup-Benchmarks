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

Each scan is timed from detections in (Detection objects already built) to tracks out, and split
into the stages of common.STAGES by wrapping associate, generate_hypotheses, update and
delete_tracks.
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

from common import (DELETE_COVAR_TRACE, DT, GATE, INIT_VEL_VAR, MIN_POINTS, Q_CV, R, STAGES, TRACK_COLS,
                    load_scenario, save)

EXPERIMENTS = ("all_pairs", "kdtree")
START = datetime(2026, 1, 1)


class StageTimer:
    """Exclusive wall time per stage: a stage's time excludes the timed stages it calls."""

    def __init__(self):
        self.total = dict.fromkeys(STAGES, 0.0)
        self.stack = []   # [stage, start, time in nested timed stages]

    def wrap(self, obj, method, stage):
        fn = getattr(obj, method)

        def timed(*args, **kwargs):
            self.stack.append([stage, time.perf_counter(), 0.0])
            try:
                return fn(*args, **kwargs)
            finally:
                _, t0, nested = self.stack.pop()
                dt = time.perf_counter() - t0
                self.total[stage] += dt - nested
                if self.stack:
                    self.stack[-1][2] += dt
        object.__setattr__(obj, method, timed)

    def take(self):
        out, self.total = self.total, dict.fromkeys(STAGES, 0.0)
        return out


def build(experiment, timer=None):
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
    if timer is not None:
        # A few calls per scan, plus one per Kalman update: negligible overhead.
        for assoc in (tracker.data_associator, initiator.data_associator):
            timer.wrap(assoc, "associate", "assignment")
            timer.wrap(assoc, "generate_hypotheses", "scoring")
        timer.wrap(updater, "update", "update")
        timer.wrap(deleter, "delete_tracks", "delete")
    return tracker, measurement


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", choices=EXPERIMENTS, default="kdtree")
    ap.add_argument("--scans", type=int, default=None, help="only the first SCANS scans (testing)")
    ap.add_argument("--label", default=None,
                    help="suffix for the result name, e.g. a Stone Soup version: stonesoup_<experiment>_<label>")
    args = ap.parse_args(argv)

    _, dets, meta = load_scenario()
    num_scans = meta["NUM_SCANS"] if args.scans is None else min(args.scans, meta["NUM_SCANS"])
    name = f"stonesoup_{args.experiment}" + (f"_{args.label}" if args.label else "")
    timer = StageTimer()
    tracker, measurement = build(args.experiment, timer)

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
        stages = timer.take()

        for tr in tracks:
            rows_out.append([k, track_ids.setdefault(tr.id, len(track_ids)),
                             *np.ravel(tr.state_vector), *np.ravel(tr.covar)])
        scan_stats.append({"scan": k, "time_s": dt, "n_detections": len(scans[k][1]),
                           "n_confirmed": len(tracks),
                           "n_tentative": len(tracker.initiator.holding_tracks),
                           **{f"{st}_s": v for st, v in stages.items()}})
        s = scan_stats[-1]
        print(f"  {name} scan {k:3d}: {dt:8.3f} s  dets {s['n_detections']:5d}  "
              f"confirmed {s['n_confirmed']:5d}  tentative {s['n_tentative']:5d}", flush=True)
    save(name, scan_stats, np.array(rows_out, dtype=float).reshape(-1, TRACK_COLS))


if __name__ == "__main__":
    main()
