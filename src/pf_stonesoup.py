"""(d) Stone Soup: the bootstrap PF built from stock Stone Soup components, used the way a
Stone Soup user would (one predict / update / Track.append per detection).

  LinearGaussianTimeInvariantTransitionModel (x_t = A x_{t-1} + v_t) + ParticlePredictor
  (DynamicsProposal), LinearGaussian measurement model, ParticleUpdater with
  SystematicResampler (resamples every step), SingleHypothesis, Track.

Differences from the other implementations, all inherent to Stone Soup:
  * Always float64 (StateVectors); PF_DTYPE only decides which results/ folder is written.
  * Process noise and the resampling offset come from Stone Soup's own draws (scipy
    multivariate_normal.rvs and np.random.uniform, seeded per run), not data/eps.bin and
    data/u.bin; the prior does use data/e0.bin. So log Z is a different random realisation.
  * SystematicResampler sorts the weights and searches a log-CDF.
Stone Soup does not report log Z. The measurement model below only keeps a reference to each
step's log-likelihood array; log Z = sum_t [logsumexp(loglik_t) - log N] (prior weights are
uniform because every step resamples) is computed after the clock stops.

Variants:
  stonesoup        Stone Soup as installed.
  stonesoup_numpy  The same, with the three SciPy calls on the hot path swapped for NumPy
                   equivalents (see use_numpy_backend): scipy.special.logsumexp in the
                   updater, and scipy.stats.multivariate_normal.rvs / .logpdf in
                   GaussianModel.rvs / .logpdf. Stone Soup itself is not modified.
"""
import datetime
import math
import time

import numpy as np
import stonesoup.updater.particle as ss_updater
from scipy.special import logsumexp
from stonesoup.models.base import GaussianModel
from stonesoup.models.measurement.linear import LinearGaussian
from stonesoup.models.transition.linear import LinearGaussianTimeInvariantTransitionModel
from stonesoup.predictor.particle import ParticlePredictor
from stonesoup.resampler.particle import SystematicResampler
from stonesoup.types.array import StateVector, StateVectors
from stonesoup.types.detection import Detection
from stonesoup.types.hypothesis import SingleHypothesis
from stonesoup.types.state import ParticleState
from stonesoup.types.track import Track
from stonesoup.updater.particle import ParticleUpdater

from common import A, N, P0, Q, R, REPS, WARMUP, load_shared, save

LOG_N = math.log(N)
SEED = 2026


class RecordingLinearGaussian(LinearGaussian):
    """LinearGaussian that keeps a reference to each log-likelihood array it returns."""

    def logpdf(self, state1, state2, **kwargs):
        ll = super().logpdf(state1, state2, **kwargs)
        self._record.append(ll)
        return ll


def _np_logsumexp(a):
    a = np.asarray(a)
    m = a.max()
    return m + np.log(np.exp(a - m).sum())


def _np_rvs(self, num_samples=1, random_state=None, **kwargs):
    """GaussianModel.rvs with a Cholesky factor and standard normals instead of
    scipy.stats.multivariate_normal.rvs (which eigendecomposes the covariance each call)."""
    covar = np.asarray(self.covar(**kwargs), float)
    rng = random_state if random_state is not None else self.random_state
    rng = np.random.mtrand._rand if rng is None else rng
    noise = np.linalg.cholesky(covar) @ rng.standard_normal((self.ndim, num_samples))
    return noise.view(StateVector) if num_samples == 1 else noise.view(StateVectors)


def _np_logpdf(self, state1, state2, **kwargs):
    """GaussianModel.logpdf via a Cholesky solve instead of scipy.stats.multivariate_normal."""
    covar = np.asarray(self.covar(**kwargs), float)
    diff = np.asarray(state1.state_vector - self.function(state2, **kwargs), float)
    L = np.linalg.cholesky(covar)
    z = np.linalg.solve(L, diff)
    ll = (-0.5 * np.einsum("ij,ij->j", z, z) - np.log(np.diag(L)).sum()
          - 0.5 * covar.shape[0] * math.log(2 * math.pi))
    return ll[0] if ll.shape[0] == 1 else ll


def use_numpy_backend():
    ss_updater.logsumexp = _np_logsumexp
    GaussianModel.rvs = _np_rvs
    GaussianModel.logpdf = _np_logpdf


def build():
    transition = LinearGaussianTimeInvariantTransitionModel(
        transition_matrix=np.array([[A]]), covariance_matrix=np.array([[Q]]))
    measurement = RecordingLinearGaussian(ndim_state=1, mapping=(0,), noise_covar=np.array([[R]]))
    measurement._record = []
    predictor = ParticlePredictor(transition)
    updater = ParticleUpdater(measurement, resampler=SystematicResampler())
    return measurement, predictor, updater


def pf(detections, e0, start, measurement, predictor, updater):
    prior = ParticleState(StateVectors(math.sqrt(P0) * e0[None, :]),
                          log_weight=np.full(N, -LOG_N), timestamp=start)
    track = Track([prior])
    for det in detections:
        prediction = predictor.predict(track[-1], timestamp=det.timestamp)
        track.append(updater.update(SingleHypothesis(prediction, det)))
    return track


def bench(name, y, e0):
    start = datetime.datetime(2026, 1, 1)
    measurement, predictor, updater = build()
    detections = [Detection(np.array([[yt]]), timestamp=start + datetime.timedelta(seconds=t + 1),
                            measurement_model=measurement) for t, yt in enumerate(y)]
    np.random.seed(SEED)
    times, logzs = [], []
    for rep in range(WARMUP + REPS):
        measurement._record = []
        t0 = time.perf_counter()
        pf(detections, e0, start, measurement, predictor, updater)
        dt = time.perf_counter() - t0
        assert len(measurement._record) == len(y)
        lz = sum(float(logsumexp(ll)) - LOG_N for ll in measurement._record)
        if rep >= WARMUP:
            times.append(dt)
            logzs.append(lz)
    save(name, times, logzs)
    lz = np.array(logzs)
    print(f"  log Z over {REPS} runs (fresh noise each run): mean {lz.mean():.4f}, s.d. {lz.std():.4f}")



def check_numpy_backend(y, e0):
    """NumPy replacements agree with SciPy on the model's own inputs."""
    measurement, predictor, _ = build()
    rng = np.random.default_rng(0)
    a = rng.normal(size=N) * 30
    det = Detection(np.array([[y[0]]]), measurement_model=measurement)
    state = ParticleState(StateVectors(e0[None, :]), log_weight=np.full(N, -LOG_N))
    ref = (logsumexp(a), measurement.logpdf(det, state))
    use_numpy_backend()
    new = (ss_updater.logsumexp(a), measurement.logpdf(det, state))
    assert all(np.allclose(r, n, rtol=1e-12, atol=1e-12) for r, n in zip(ref, new))
    noise = predictor.transition_model.rvs(num_samples=200_000)
    assert noise.shape == (1, 200_000) and abs(noise.var() - Q) < 0.02


def main():
    y, e0, _, _ = load_shared()
    y, e0 = np.asarray(y, np.float64), np.asarray(e0, np.float64)
    bench("stonesoup", y, e0)
    check_numpy_backend(y, e0)
    bench("stonesoup_numpy", y, e0)


if __name__ == "__main__":
    main()
