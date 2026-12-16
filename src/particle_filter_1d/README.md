# Particle filter (1D) comparison

Wall-time comparison of the same bootstrap particle filter written in several ways:
NumPy, SciPy, Numba, JAX, C++ and Rust at different optimisation levels, and Stone Soup.

## Model and filter

1D linear Gaussian state space model (the Kalman filter gives the exact log-likelihood):

```
x_0 ~ N(0, P0)
x_t = A x_{t-1} + v_t,   v_t ~ N(0, Q)
y_t = x_t + w_t,         w_t ~ N(0, R)
```

A = 0.9, Q = 1, R = 0.5, P0 = 1, T = 100 steps, N = 1024 particles.
The bootstrap PF uses systematic resampling at every step and returns the log-likelihood estimate log Z.
Each implementation is timed over 200 runs, after 10 warm-up runs.

`generate.py` draws all random numbers (initial particles, process noise, resampling offsets) once and saves them in `data/`.
Every implementation reads that same noise, so their particle paths agree up to floating-point rounding.
Agreement of log Z between implementations is the correctness check.

## Implementations

| File | Variants |
|---|---|
| `pf_numpy.py` | NumPy, vectorised over particles |
| `pf_scipy.py` | `scipy.stats.norm.logpdf` + `scipy.special.logsumexp`; also with a frozen `norm` |
| `pf_numba.py` | `@njit` loops; default and `fastmath=True` |
| `pf_jax.py` | JAX on CPU; eager and `jit` + `lax.scan` |
| `pf.cpp` | single-threaded C++; `-O0` to `-O3`, `-O3 -march=native`, `-O3 -march=native -ffast-math` |
| `pf.rs` | single-threaded Rust, a direct port of `pf.cpp` (plain `rustc`, no crates); `opt-level` 0 to 3, `opt-level=3` + `target-cpu=native`, and native + `algebraic_*` float ops (Rust's closest stable analogue of `-ffast-math`) |
| `pf_stonesoup.py` | stock Stone Soup components: `ParticlePredictor`, `ParticleUpdater` with `SystematicResampler`, `Track`; also with its three hot-path SciPy calls (`logsumexp`, `multivariate_normal.rvs` / `.logpdf`) swapped for NumPy at runtime |

## Precision

`PF_DTYPE=float32` (the default) or `PF_DTYPE=float64` sets the working precision of every implementation.
For C++, the run script passes `-DREAL=float` or `-DREAL=double` to match; for Rust, `--cfg f64` selects float64.
The saved noise is float32 and is converted up on load, so both precisions use the same random numbers.

In float64, every implementation except Stone Soup gives the same log Z.
In float32 they differ slightly, because rounding changes some resampling decisions.

In float32, `-march=native` changes the C++ log Z because GCC fuses multiply-adds into FMAs by default.
Rust never does this unless asked, so Rust `target-cpu=native` gives the same log Z as plain `opt-level=3`.
Only the `algebraic_*` variant allows FMA contraction, and it then matches C++ `-march=native`.

Exceptions:

- SciPy's `norm.logpdf` always computes the weights in float64, even in float32 mode.
- Stone Soup always runs in float64.
- Stone Soup draws its own process noise and resampling offsets; only the initial particles come from `data/`.
  Its log Z is therefore a different random realisation.
  It is checked against the Kalman value over many runs instead.

## Profiling

`profile_stonesoup.py` profiles the Stone Soup filter over 50 runs (run from this directory):

```
../../env/bin/python profile_stonesoup.py --variant stonesoup --mode components   # time per component
../../env/bin/python profile_stonesoup.py --variant numpy --mode cprofile         # top functions (cProfile)
```

- `--variant numpy` swaps the three SciPy calls for NumPy, as `stonesoup_numpy` does.
- Output also goes to `output/particle_filter_1d/profile/<variant>_<mode>.txt`.

## Running

```
src/run_particle_filter_1d                    # both precisions
DTYPES=float64 src/run_particle_filter_1d     # one precision only
PY=/path/to/python src/run_particle_filter_1d # use a different Python
```

This writes, under `output/particle_filter_1d/`:

| Path | Contents |
|---|---|
| `data/` | ground truth, shared noise, Kalman log-likelihood |
| `build/` | C++ and Rust binaries |
| `results/`, `results_f64/` | per-run time and log Z, one CSV per implementation |
| `figures/` | `pf_runtime_absolute[_f64].png` (absolute times), `pf_runtime_spread[_f64].png` (run-to-run spread) |

`plot.py` also prints each implementation's median time and how far its log Z is from the Kalman value.
