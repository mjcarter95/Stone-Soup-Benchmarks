"""Profile the Stone Soup tracker of mtt_stonesoup.py over the steady-state scans (10 onwards).

Three modes, run separately because each distorts the others:
  plain       no instrumentation: scan time and the number of Kalman predictions computed.
  components  exclusive wall time and call count per Stone Soup component (predictor, measurement
              prediction, hypothesiser, associator loop, assignment, SciPy solver, k-d tree build,
              updater, deleter; other = scan time minus those). Mean per scan.
  cprofile    Python's cProfile; the top functions by own time and by cumulative time, as shares
              of the profiled time and calls per scan.

--cache-fix applies, at run time, the fix for the prediction-cache misses of the k-d tree
associator (keyword timestamp + larger caches), counts the predictions actually computed, and
checks the tracks bit for bit against results/rust_<experiment>_tracks.bin if it exists.

Writes output/multi_target_tracking/profile/stonesoup_<experiment>[_cachefix]_<mode>.txt.
Run from this directory with the benchmark env, e.g.
    ../../env/bin/python profile_stonesoup.py --experiment kdtree --mode components
"""
import argparse
import cProfile
import functools
import io
import pstats
import sys
import time
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from datetime import timedelta

import numpy as np
import stonesoup.dataassociator.neighbour as ss_neighbour
import stonesoup.dataassociator.tree as ss_tree
from stonesoup.functions.caching import instance_lru_cache
from stonesoup.predictor._utils import predict_lru_cache
from stonesoup.predictor.kalman import KalmanPredictor
from stonesoup.types.detection import Detection
from stonesoup.updater.kalman import KalmanUpdater

from common import OUT, RESULTS, TRACK_COLS, WARMUP_SCANS, load_scenario
from mtt_stonesoup import EXPERIMENTS, START, build

CACHE_SIZE = 4096
COUNTS = Counter()   # predictions actually computed (cache misses)


def apply_cache_fix():
    """Keyword timestamp in every predict call and caches larger than the number of tracks."""
    predict = predict_lru_cache(maxsize=CACHE_SIZE)(KalmanPredictor.predict.__wrapped__)

    @functools.wraps(predict)
    def keyword_predict(self, prior, *args, **kwargs):
        if args:
            kwargs["timestamp"], args = args[0], args[1:]
        return predict(self, prior, *args, **kwargs)

    KalmanPredictor.predict = keyword_predict
    KalmanUpdater.predict_measurement = instance_lru_cache(maxsize=CACHE_SIZE)(
        KalmanUpdater.predict_measurement.__wrapped__)


def count_predictions():
    computed = KalmanPredictor._predicted_covariance

    def counted(self, *args, **kwargs):
        COUNTS["predictions"] += 1
        return computed(self, *args, **kwargs)

    KalmanPredictor._predicted_covariance = counted


class ComponentTimer:
    """Exclusive time and calls per component: a component's time excludes nested components."""

    def __init__(self):
        self.time, self.calls, self.stack = defaultdict(float), Counter(), []

    def wrap(self, obj, method, label, setter=object.__setattr__):
        fn = getattr(obj, method)

        def timed(*args, **kwargs):
            now = time.perf_counter()
            if self.stack:
                self.time[self.stack[-1][0]] += now - self.stack[-1][1]
            self.stack.append([label, now])
            self.calls[label] += 1
            try:
                return fn(*args, **kwargs)
            finally:
                end = time.perf_counter()
                lab, start = self.stack.pop()
                self.time[lab] += end - start
                if self.stack:
                    self.stack[-1][1] = end

        setter(obj, method, timed)

    def reset(self):
        self.time.clear()
        self.calls.clear()


def wrap_components(tracker, timer):
    for assoc in (tracker.data_associator, tracker.initiator.data_associator):
        hyp = assoc.hypothesiser
        timer.wrap(assoc, "generate_hypotheses", "Associator loop (and k-d tree queries)")
        timer.wrap(assoc, "associate", "Assignment (building the matrix)")
        timer.wrap(hyp, "hypothesise", "Hypothesiser: loop, distances and hypotheses")
    predictor = tracker.data_associator.hypothesiser.predictor
    updater = tracker.updater
    timer.wrap(predictor, "predict", "Kalman prediction")
    timer.wrap(updater, "predict_measurement", "Measurement prediction")
    timer.wrap(updater, "update", "Kalman updates")
    timer.wrap(tracker.deleter, "delete_tracks", "Deletion")
    timer.wrap(ss_neighbour, "linear_sum_assignment", "Assignment: SciPy solver", setattr)
    timer.wrap(ss_tree, "KDTree", "Building the k-d trees", setattr)


def scans_for(measurement, num_scans):
    _, dets, _ = load_scenario()
    scans = []
    for k in range(num_scans):
        t = START + timedelta(seconds=k)
        rows = dets[dets[:, 0] == k]
        scans.append((t, {Detection(np.array([[zx], [zy]]), timestamp=t, measurement_model=measurement)
                          for zx, zy in rows[:, 2:4]}))
    return scans


def check_tracks(experiment, rows):
    ref_file = RESULTS / f"rust_{experiment}_tracks.bin"
    if not ref_file.exists():
        return f"no {ref_file.name} to check against"
    ours = np.array(rows, dtype=float)
    ref = np.delete(np.fromfile(ref_file).reshape(-1, TRACK_COLS), 1, axis=1)
    ours, ref = (a[np.lexsort(a.T[::-1])] for a in (ours, ref))
    same = ours.shape == ref.shape and bool((ours.view(np.int64) == ref.view(np.int64)).all())
    return f"tracks bitwise identical to {ref_file.stem}: {same}"


def run(experiment, mode, last_scan, cache_fix):
    tracker, measurement = build(experiment)
    timer = ComponentTimer()
    if mode == "components":
        wrap_components(tracker, timer)
    scans = scans_for(measurement, last_scan)
    tracker.detector_iter = iter(scans)
    profiler = cProfile.Profile()
    rows, total, times = [], 0.0, []
    for k in range(last_scan):
        if k == WARMUP_SCANS:
            timer.reset()
            COUNTS.clear()
            if mode == "cprofile":
                profiler.enable()
        t0 = time.perf_counter()
        _, tracks = next(tracker)
        if k >= WARMUP_SCANS:
            times.append(time.perf_counter() - t0)
            total += times[-1]
        rows += [[k, *np.ravel(tr.state_vector), *np.ravel(tr.covar)] for tr in tracks]
    profiler.disable()
    n = last_scan - WARMUP_SCANS

    print(f"Stone Soup ({experiment}{', cache fix' if cache_fix else ''}), scans "
          f"{WARMUP_SCANS}-{last_scan - 1}, {mode}: median {np.median(times):.4f} s, "
          f"mean {total / n:.4f} s per scan")
    print(f"Kalman predictions computed per scan (cache misses): {COUNTS['predictions'] / n:.0f}")
    if cache_fix:
        print(check_tracks(experiment, rows) if last_scan == len(scans) and mode != "cprofile"
              else "tracks not checked (needs all scans, without cprofile)")
    if mode == "components":
        print(f"\n{'Component':48s} {'ms/scan':>10s} {'calls/scan':>11s}")
        for label, t in sorted(timer.time.items(), key=lambda kv: -kv[1]):
            print(f"{label:48s} {t / n * 1e3:10.1f} {timer.calls[label] / n:11.0f}")
        print(f"{'Other':48s} {(total - sum(timer.time.values())) / n * 1e3:10.1f}")
        print(f"{'Total (with timers)':48s} {total / n * 1e3:10.1f}")
    elif mode == "cprofile":
        print_profile(profiler, n)


def print_profile(profiler, n, top=25):
    stats = pstats.Stats(profiler).stats
    profiled = sum(tt for _, _, tt, _, _ in stats.values())

    def name(key):
        path, line, func = key
        path = path.split("site-packages/")[-1]
        return f"{path}:{line}({func})" if line else func

    for title, idx in (("own time", 2), ("cumulative time", 3)):
        print(f"\nTop {top} by {title} (share of profiled time {profiled:.2f} s, calls per scan)")
        for key, row in sorted(stats.items(), key=lambda kv: -kv[1][idx])[:top]:
            print(f"  {row[2] / profiled:6.1%} own  {row[3] / profiled:6.1%} cum  "
                  f"{row[1] / n:>12,.0f}  {name(key)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", choices=EXPERIMENTS, default="kdtree")
    ap.add_argument("--mode", choices=("plain", "components", "cprofile"), default="components")
    ap.add_argument("--scans", type=int, default=None,
                    help="profile scans 10 to SCANS-1 (default: all 30; cProfile of all_pairs: 12)")
    ap.add_argument("--cache-fix", action="store_true", help="apply the prediction-cache fix")
    args = ap.parse_args(argv)

    _, _, meta = load_scenario()
    default = 12 if (args.experiment, args.mode) == ("all_pairs", "cprofile") else meta["NUM_SCANS"]
    last_scan = min(args.scans or default, meta["NUM_SCANS"])
    assert last_scan > WARMUP_SCANS, f"--scans must exceed {WARMUP_SCANS}"
    if args.cache_fix:
        apply_cache_fix()
    count_predictions()

    out = io.StringIO()
    with redirect_stdout(out):
        run(args.experiment, args.mode, last_scan, args.cache_fix)
    sys.stdout.write(out.getvalue())
    path = OUT / "profile" / f"stonesoup_{args.experiment}{'_cachefix' if args.cache_fix else ''}_{args.mode}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(out.getvalue())
    print(f"\nwritten to {path}")


if __name__ == "__main__":
    main()
