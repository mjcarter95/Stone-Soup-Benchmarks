# Particle filter: bearing-range comparison

Wall-time comparison of a bootstrap particle filter on a manoeuvring target observed by a
bearing-range sensor: stock Stone Soup against two Rust implementations, for N = 10³, 10⁴, 10⁵
particles.

## Scenario

- Target: 2D constant-turn motion (Stone Soup's `ConstantTurn`), state `[x, vx, y, vy, w]`.
  Acceleration noise q = 1 m²s⁻³ per axis, turn-rate noise q_w = 2·10⁻⁴ rad²s⁻³, Δt = 1 s, 100 steps.
  Simulated from the filter's own model: the heading turns through about 300°, speed 9–25 m/s.
- Sensor at the origin (`CartesianToBearingRange`): bearing sd 0.02 rad (1.15°), range sd 20 m;
  the target is 1.7–2.6 km away. One measurement per step, no clutter or missed detections.
- Prior: normal about the true initial state, sd `[20, 2, 20, 2, 0.03]`.
- Filter: bootstrap particle filter, systematic resampling at every step, returns log Z.
  Everything is float64.

`generate.py` writes the truth, the measurements, the constants and the shared random numbers
(initial particles, process noise and resampling offsets for up to 10⁵ particles) to `data/`.

## Implementations

| Name | What it is |
|---|---|
| `stonesoup` | stock components: `ParticlePredictor` (`ConstantTurn`), `ParticleUpdater` (`CartesianToBearingRange`, `SystematicResampler`), `SingleHypothesis`, `Track`; draws its own random numbers |
| `rust_matched` | Stone Soup's algorithm step for step, on the shared random numbers: the same turn formula and operation order, SciPy's whitened Gaussian log-density, weights normalised by logsumexp, and Stone Soup's resampler (stable sort of the log weights, log-CDF, `searchsorted`) |
| `rust_optimised` | the same model written for speed on one core: prediction and likelihood fused in one loop that LLVM vectorises (AVX2), with polynomial sin/cos/atan2/exp (Cephes/Taylor, ≤ 5·10⁻¹⁶ error; library sin/cos fallback if any \|ω Δt\| > 0.75), 1/ω once, and the bearing residual as one atan2 (no wrap); resampling without the sort, on the unnormalised linear-scale CDF in particle order |

Both Rust modes are one file, `pf_br.rs` (plain `rustc`, no crates, `-C opt-level=3 -C target-cpu=native`).

## Checks

- **Shared noise.** `pf_stonesoup.py --check` gives Stone Soup the shared random numbers at run
  time (the transition model's `rvs` returns the shared process noise, the resampler's uniform
  draw the shared offset). Its log Z then agrees with `rust_matched` to about 10⁻¹³: they follow
  the same particles.
- **Statistical.** `rust_optimised` picks different particles at resampling (no sort), and timed
  Stone Soup runs use their own random numbers, so these are compared by the distribution of log Z
  over runs with independent random numbers (`pf_br ... fresh`).

## Running

```
src/run_pf_bearing_range        # everything (a few minutes)
```

Under `output/pf_bearing_range/`: `data/`, `build/pf_br`, and `results/`:

| File | Contents |
|---|---|
| `<impl>_N<N>.csv` | timed runs: `time_s, logZ` |
| `rust_<mode>_fresh_N<N>.csv` | log Z over runs with independent random numbers |
| `stonesoup_shared_N<N>.csv` | Stone Soup on the shared random numbers (one run) |

`summary.py` prints the run-time table and both checks.

## Profiling

```
../../env/bin/python profile_stonesoup.py --n 10000 --mode components   # time per component
../../env/bin/python profile_stonesoup.py --n 10000 --mode cprofile     # top functions (cProfile)
```

Output also goes to `output/pf_bearing_range/profile/stonesoup_N<N>_<mode>.txt`.

## Results

Stone Soup main (dstl `b91d00e`), i7-12700KF, single thread. Median wall time per run (100 steps):

| Particles | Stone Soup | Rust matched | Rust optimised | SS / matched | SS / optimised |
|---:|---:|---:|---:|---:|---:|
| 1,000   | 81.5 ms | 6.6 ms  | 1.41 ms | 12 | 58 |
| 10,000  | 315 ms  | 68.1 ms | 14.2 ms | 5  | 22 |
| 100,000 | 3.10 s  | 750 ms  | 152 ms  | 4  | 20 |

- Shared-noise check: Stone Soup and Rust matched agree on log Z to within 2e-13.
- Independent runs: all three log Z distributions agree within about one standard error.
- Stone Soup's time includes drawing its own process noise (about 12 ns per normal, 677 ms per
  run at 100,000 particles); Rust's does not. Excluding it, the ratios at 100,000 particles are
  3.2 (matched) and 16 (optimised).
- Rust per particle and step (100,000 particles): matched 25 ns prediction + likelihood, 50 ns
  resampling; optimised 6.4 ns and 8.5 ns.
- Stone Soup at 100,000 particles: resampling 41% (stable sort 19%), likelihood 23%, noise draw
  22%, transition function 10%.
