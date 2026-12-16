"""Profile the Stone Soup particle filter of pf_stonesoup.py.

Two modes, run separately because each distorts the other:
  components  exclusive wall time per Stone Soup component (process noise, transition function,
              likelihood, logsumexp, resampler, rest of prediction and update; other = run time
              minus those). Mean per filter run.
  cprofile    Python's cProfile; the top functions by own time and by cumulative time, as shares
              of the profiled time and calls per run.

Writes output/pf_bearing_range/profile/stonesoup_N<N>_<mode>.txt.
Run from this directory with the benchmark env, e.g.
    ../../env/bin/python profile_stonesoup.py --n 10000 --mode components
"""
import argparse
import cProfile
import io
import pstats
import sys
import time
from collections import Counter, defaultdict
from contextlib import redirect_stdout

import numpy as np
import stonesoup.predictor.particle as ss_predictor
import stonesoup.updater.particle as ss_updater
from stonesoup.models.base import GaussianModel
from stonesoup.models.measurement.nonlinear import _AngleNonLinearGaussianMeasurement
from stonesoup.models.transition.nonlinear import ConstantTurn
from stonesoup.resampler.particle import SystematicResampler

import pf_stonesoup as pfs
from common import OUT, load_shared

WARMUP = 2


class ComponentTimer:
    """Exclusive time and calls per component: a component's time excludes nested components."""

    def __init__(self):
        self.time, self.calls, self.stack = defaultdict(float), Counter(), []

    def wrap(self, owner, method, label):
        fn = getattr(owner, method)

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

        setattr(owner, method, timed)

    def reset(self):
        self.time.clear()
        self.calls.clear()


def wrap_components(timer):
    # Class-level wrappers, so they also catch calls made through model and resampler instances.
    timer.wrap(GaussianModel, "rvs", "Process noise (rvs)")
    timer.wrap(ConstantTurn, "function", "Transition function")
    timer.wrap(_AngleNonLinearGaussianMeasurement, "logpdf", "Likelihood (logpdf)")
    timer.wrap(ss_updater, "logsumexp", "Normalisation (logsumexp)")
    timer.wrap(SystematicResampler, "resample", "Resampling")
    timer.wrap(ss_predictor.ParticlePredictor, "predict", "Rest of prediction")
    timer.wrap(ss_updater.ParticleUpdater, "update", "Rest of update")


def run(n, mode, runs):
    timer = ComponentTimer()
    if mode == "components":
        wrap_components(timer)
    z, e0, _, _ = load_shared(n)
    measurement, predictor, updater = pfs.build()
    dets = pfs.detections(z, measurement)
    np.random.seed(pfs.SEED + n)
    profiler = cProfile.Profile()
    total = 0.0
    for r in range(WARMUP + runs):
        if r == WARMUP:
            timer.reset()
            if mode == "cprofile":
                profiler.enable()
        measurement._record = []
        t0 = time.perf_counter()
        pfs.pf(dets, e0, predictor, updater)
        if r >= WARMUP:
            total += time.perf_counter() - t0
    profiler.disable()

    print(f"Stone Soup, N={n}, {runs} runs of {len(z)} steps: mean {total / runs * 1e3:.2f} ms "
          f"per run with {mode} on")
    if mode == "components":
        print(f"\n{'Component':32s} {'ms/run':>9s} {'calls/run':>10s}")
        for label, t in sorted(timer.time.items(), key=lambda kv: -kv[1]):
            print(f"{label:32s} {t / runs * 1e3:9.2f} {timer.calls[label] / runs:10.0f}")
        print(f"{'Other (loop, hypotheses, track)':32s} {(total - sum(timer.time.values())) / runs * 1e3:9.2f}")
        print(f"{'Total (with timers)':32s} {total / runs * 1e3:9.2f}")
    else:
        print_profile(profiler, runs)


def print_profile(profiler, runs, top=25):
    stats = pstats.Stats(profiler).stats
    profiled = sum(tt for _, _, tt, _, _ in stats.values())

    def name(key):
        path, line, func = key
        path = path.split("site-packages/")[-1].split("pf_bearing_range/")[-1]
        return f"{path}:{line}({func})" if line else func

    for title, idx in (("own time", 2), ("cumulative time", 3)):
        print(f"\nTop {top} by {title} (share of profiled time {profiled:.2f} s, calls per run)")
        for key, row in sorted(stats.items(), key=lambda kv: -kv[1][idx])[:top]:
            print(f"  {row[2] / profiled:6.1%} own  {row[3] / profiled:6.1%} cum  "
                  f"{row[1] / runs:>9,.0f}  {name(key)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=10_000, help="number of particles")
    ap.add_argument("--mode", choices=("components", "cprofile"), default="components")
    ap.add_argument("--runs", type=int, default=10)
    args = ap.parse_args(argv)

    out = io.StringIO()
    with redirect_stdout(out):
        run(args.n, args.mode, args.runs)
    sys.stdout.write(out.getvalue())
    path = OUT / "profile" / f"stonesoup_N{args.n}_{args.mode}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(out.getvalue())
    print(f"\nwritten to {path}")


if __name__ == "__main__":
    main()
