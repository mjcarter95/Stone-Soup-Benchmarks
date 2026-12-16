"""Stone Soup bootstrap particle filter for the bearing-range scenario (stock components).

    ConstantTurn + ParticlePredictor (DynamicsProposal), CartesianToBearingRange,
    ParticleUpdater with SystematicResampler, SingleHypothesis, Track.

Timing (default): Stone Soup draws its own process noise and resampling offsets (seeded once per
N); only the initial particles come from data/. Writes results/stonesoup_N<N>.csv.

--check: one run per N with the shared random numbers given to Stone Soup at run time (the
transition model's rvs returns L eps[t], the resampler's uniform draw returns u[t] / N), so its
log Z can be compared with rust_matched on the same input. Writes stonesoup_shared_N<N>.csv.

Stone Soup does not report log Z. The measurement model below keeps a reference to each step's
log-likelihood array; log Z = sum_t [logsumexp(loglik_t) - log N] is computed after the clock
stops (prior weights are uniform because every step resamples).
"""
import argparse
import datetime
import math
import time

import numpy as np
from scipy.special import logsumexp
from stonesoup.models.measurement.nonlinear import CartesianToBearingRange
from stonesoup.models.transition.nonlinear import ConstantTurn
from stonesoup.predictor.particle import ParticlePredictor
from stonesoup.resampler.particle import SystematicResampler
from stonesoup.types.array import StateVector, StateVectors
from stonesoup.types.detection import Detection
from stonesoup.types.hypothesis import SingleHypothesis
from stonesoup.types.state import ParticleState
from stonesoup.types.track import Track
from stonesoup.updater.particle import ParticleUpdater

from common import (DT, NS, Q_LIN, Q_TURN, REPS, SQRT_P0, SX, SY, WARMUP, X0, load_consts,
                    load_shared, noise_covar, save)

SEED = 2026
START = datetime.datetime(2026, 1, 1)


class RecordingBearingRange(CartesianToBearingRange):
    """CartesianToBearingRange that keeps a reference to each log-likelihood array it returns."""

    def logpdf(self, state1, state2, **kwargs):
        ll = super().logpdf(state1, state2, **kwargs)
        self._record.append(ll)
        return ll


def build():
    transition = ConstantTurn(linear_noise_coeffs=np.array([Q_LIN, Q_LIN]), turn_noise_coeff=Q_TURN)
    measurement = RecordingBearingRange(ndim_state=5, mapping=(0, 2), noise_covar=noise_covar(),
                                        translation_offset=StateVector([SX, SY]))
    measurement._record = []
    resampler = SystematicResampler()
    return measurement, ParticlePredictor(transition), ParticleUpdater(measurement, resampler=resampler)


def detections(z, measurement):
    return [Detection(StateVector([zb, zr]), timestamp=START + datetime.timedelta(seconds=DT * (t + 1)),
                      measurement_model=measurement) for t, (zb, zr) in enumerate(z)]


def prior(e0):
    n = e0.shape[0]
    sv = StateVectors(X0[:, None] + SQRT_P0[:, None] * e0.T)
    return ParticleState(sv, log_weight=np.full(n, np.log(1 / n)), timestamp=START)


def pf(dets, e0, predictor, updater):
    track = Track([prior(e0)])
    for det in dets:
        prediction = predictor.predict(track[-1], timestamp=det.timestamp)
        track.append(updater.update(SingleHypothesis(prediction, det)))
    return track


def log_z(record, n):
    return sum(float(logsumexp(ll)) - math.log(n) for ll in record)


def bench(n, z, e0):
    measurement, predictor, updater = build()
    dets = detections(z, measurement)
    np.random.seed(SEED + n)
    times, logzs = [], []
    for rep in range(WARMUP + REPS[n]):
        measurement._record = []
        t0 = time.perf_counter()
        pf(dets, e0, predictor, updater)
        dt = time.perf_counter() - t0
        if rep >= WARMUP:
            times.append(dt)
            logzs.append(log_z(measurement._record, n))
    save("stonesoup", n, times, logzs)


class SharedNoise:
    """Feeds Stone Soup the shared random numbers: process noise L eps[t] and offset u[t] / N."""

    def __init__(self, eps, u, k):
        self.eps, self.u, self.k, self.t_noise, self.t_unif = eps, u, k, 0, 0

    def rvs(self, num_samples=1, **kwargs):
        e, k = self.eps[self.t_noise], self.k
        self.t_noise += 1
        assert e.shape[0] == num_samples
        return StateVectors(np.array([k["L00"] * e[:, 0], k["L10"] * e[:, 0] + k["L11"] * e[:, 1],
                                      k["L00"] * e[:, 2], k["L10"] * e[:, 2] + k["L11"] * e[:, 3],
                                      k["LW"] * e[:, 4]]))

    def uniform(self, low, high):
        v = low + (high - low) * self.u[self.t_unif]
        self.t_unif += 1
        return v


def check(n, z, e0, eps, u, k):
    measurement, predictor, updater = build()
    shared = SharedNoise(eps, u, k)
    object.__setattr__(predictor.transition_model, "rvs", shared.rvs)
    object.__setattr__(updater.resampler, "_get_random_state", lambda *a, **kw: shared)
    pf(detections(z, measurement), e0, predictor, updater)
    lz = log_z(measurement._record, n)
    save("stonesoup_shared", n, [np.nan], [lz])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="shared-noise check run instead of timing")
    ap.add_argument("--n", type=int, nargs="*", default=list(NS))
    args = ap.parse_args(argv)
    k = load_consts()
    for n in args.n:
        z, e0, eps, u = load_shared(n)
        if args.check:
            check(n, z, e0, eps, u, k)
        else:
            bench(n, z, e0)


if __name__ == "__main__":
    main()
