# Multi-target tracking comparison

Wall time per scan of a global nearest neighbour (GNN) multi-target tracker on a scenario with about 1,000 targets.
Three experiments differ only in how each track finds its candidate detections and how the assignment is solved.
Stone Soup and Rust implement them on the same scenario files, and every implementation gives the same tracks, bit for bit.

## Scenario

Generated once by `generate.py` with plain NumPy (parameters in `common.py`):

- 2D nearly-constant-velocity targets, state `[x, vx, y, vy]`, time step 1, diffusion q = 0.005.
- 1,000 targets at scan 0. Each then dies with probability 0.02 per scan and Poisson(20) are born per scan,
  so 1,000–1,035 are alive at any time.
- Births: position normal about the centre (standard deviation 110 per axis), velocity normal (standard deviation 0.5).
- Detection probability 0.9, position measurement noise variance 0.25 per axis.
- Clutter: Poisson(606) points per scan, uniform over the 661 × 661 region centred on the origin.
- 30 scans; about 1,520 detections per scan, 40% of them clutter.
- `MTT_SEED=<int>` (default 1984) simulates a different realisation.

The area of the region and the clutter rate both grow in proportion to the number of targets (`N_TARGETS` in `common.py`),
so targets and clutter are equally dense whatever the number of targets.
Each track then has about the same number of detections near it, and only the number of tracks grows.

Files in `output/multi_target_tracking/data/` (float64, little-endian, row-major, so C++/Rust can read them directly):

| File | Rows |
|---|---|
| `truth.bin` | `[scan, target_id, x, vx, y, vy]` |
| `detections.bin` | `[scan, target_id (-1 = clutter), zx, zy]`, shuffled within each scan |
| `meta.json` | parameters and row counts |

## Experiments

| | (a) all pairs | (b) k-d tree filter | (c) optimised |
|---|---|---|---|
| Candidate detections per track | every available detection | detections within Euclidean radius k·max(diag S) of the predicted measurement, found with a k-d tree built on the detections at each association | detections in the grid cells (4 × 4) overlapping the gate ellipse's bounding box, ±3·√S₀₀ in x and ±3·√S₁₁ in y |
| Assignment | one global solve on Stone Soup's `GNNWith2DAssignment` matrix: rows = tracks with a gated detection; columns = every available detection, then one missed-detection column per row | same as (a) | per connected component of the gated track–detection graph; a single-track component takes its nearest detection, larger ones are solved as in (a) |
| Implementations | `stonesoup_all_pairs`, `rust_all_pairs` | `stonesoup_kdtree`, `rust_kdtree` | `rust_optimised` |

k = 3·√(2/R) (R = 0.25), so (b) is Stone Soup's `DetectionKDTreeGNN2D` with `max_distance_covariance_multiplier = k`.
Because λmax(S) ≤ trace(S) ≤ 2·max(diag S) and max(diag S) ≥ R, the radius contains the whole gate.
For (c), any point within Mahalanobis distance 3 lies within ±3·√Sᵢᵢ on each axis, so the box contains the whole gate too.
So all three score every in-gate detection and pose the same assignment problem.
(c) splits that problem into independent parts, which gives the same optimum unless two assignments tie exactly.

### Shared by every experiment and implementation

- Scenario files (above) and the timing scope: one scan = detections in → confirmed tracks out.
  Stone Soup's Detection objects and Rust's arrays are built before timing.
- Tracker model:
  - Kalman filter on the CV model (q = 0.005), linear position measurement (R = 0.25).
  - Mahalanobis gate 3 (a detection is a candidate only if d < 3); missed-detection cost 3.
  - GNN: the assignment that minimises total distance.
  - Initiator: each detection left over after the main tracker and the tentative tracks starts a tentative track,
    with state `[zx, 0, zy, 0]` and covariance `diag(R, 1, R, 1)`.
    Tentative tracks are associated by their own GNN of the same experiment, and confirmed once they have 3 updates.
  - Deletion: a track (confirmed or tentative) is deleted when the trace of its covariance exceeds 2.
- Order within a scan (`MultiTargetTracker` with `MultiMeasurementInitiator`):
  1. Predict confirmed tracks, associate, update (or keep the prediction), delete.
  2. On the unused detections: predict tentative tracks, associate, update, confirm, delete the rest.
  3. Start new tentative tracks.
- Output: confirmed-track means and covariances after every scan.

### Shared by the Rust implementations

- One source file `mtt.rs`, run as `mtt_rust <data> <results> all_pairs|kdtree|optimised`.
- Single-threaded; built with `rustc -C opt-level=3 -C target-cpu=native`, no crates.
- Same Kalman, distance and assignment code (the bitwise recipes below; assignment solver = the shortest augmenting path method of SciPy's `linear_sum_assignment`).
- Optimised only in how the work is done: flat arrays, no objects or allocation per pair.
  Rust (a) and (b) solve the same full assignment matrix as Stone Soup.

### What differs between implementations of the same experiment

- Stone Soup: Python objects for every state, hypothesis and track; NumPy/SciPy/OpenBLAS for each small matrix operation; SciPy's `KDTree` and `linear_sum_assignment`.
- Rust: plain `f64` arrays; its own k-d tree (median splits, leaves of 8) and assignment solver.

## Bitwise reproduction in Rust

`mtt.rs` gives the same track means and covariances as Stone Soup, bit for bit, for the same scenario files, in every experiment.
Each floating-point step copies what NumPy and OpenBLAS (scipy-openblas 0.3.34, FMA kernels) do inside Stone Soup.
Each recipe was found by checking candidate operation orders against NumPy, with FMA emulated exactly:

| Step | Stone Soup | Rust |
|---|---|---|
| Predict | `F @ x`, `F @ P @ F.T + Q`, plus a zero control term | with dt = 1 every product is by 0 or 1, so each entry is one rounded sum; then `+ Q`, then `+ 0.0` |
| `S⁻¹` (gain) | `np.linalg.pinv` (SVD) | LU with partial pivoting: `l = c·(1/a)`, `u = d − l·b` (no FMA), back substitution multiplying by the diagonal's reciprocals; equal to `pinv` for diagonal S |
| Gain, posterior covariance | `@` of matrices (`dgemm`, inner dimension 2) | `fma(a1, b1, a0·b0)` |
| Posterior mean | `K @ innovation` (`dgemv`) | `fma(a0, b0, a1·b1)` |
| Mahalanobis distance | `pinv(S)` (SVD) and `einsum` | with diagonal S: `sqrt((dx·(1/S00))·dx + (dy·(1/S11))·dy)` |
| Deletion test | `np.sum(np.diag(P))` | sequential sum |
| Initiation | `pinv(H) @ z`, `pinv(H) @ R @ pinv(H).T + prior` | `pinv(H)` is exactly `Hᵀ`: state `[zx, 0, zy, 0]`, covariance `diag(R, 1, R, 1)` |

Limits:
- S is always diagonal here, because the x and y blocks of the CV model never couple.
  For a non-diagonal S, `mtt.rs` uses the LU inverse for the gain and distance, which may differ from `pinv` in the last bit.
- The predict recipe assumes dt = 1; `mtt.rs` refuses other values.
- The recipes depend on the BLAS kernels. A different NumPy/OpenBLAS build or CPU family may round differently; rerun `compare.py` to check.
- Exact distances give exactly the same assignment problem; see Experiments for (c).

Checked: identical tracks for every scan, for all five implementations with seed 1984 (default), and for `rust_optimised` vs `stonesoup_kdtree` and all Rust experiments vs each other with seeds 1–5.

## Timing

Each scan is timed from detections in (Stone Soup: Detection objects already built; Rust: arrays already loaded) to tracks out.
Steady-state figures use scans 10–29; earlier scans are track start-up.

## Results

Stone Soup `main` (dstl/Stone-Soup commit `b91d00e8518c27ee8daf6fc7607864e2b6d44e3a`, 2026-12-14, `1.9.2.dev244`)
and Rust 1.100.1, single process, i7-12700KF, 2026-12-16.
Every implementation: mean OSPA 1.293, 1,054 confirmed tracks (truth ≈ 1,015), tracks bitwise identical to `stonesoup_all_pairs`.

| Experiment | Implementation | Median per scan (scans 10–29) | IQR | Whole run (30 scans) |
|---|---|---|---|---|
| (a) all pairs | `stonesoup_all_pairs` | 18.5 s | 18.3–19.0 s | 536 s |
| (a) all pairs | `rust_all_pairs` | 8.3 ms | 8.0–8.4 ms | 0.25 s |
| (b) k-d tree filter | `stonesoup_kdtree` | 0.56 s | 0.55–0.60 s | 16.2 s |
| (b) k-d tree filter | `rust_kdtree` | 4.3 ms | 4.2–4.4 ms | 0.13 s |
| (c) optimised | `rust_optimised` | 0.26 ms | 0.26–0.26 ms | 8.0 ms |

- Same experiment, Rust vs Stone Soup: about 2,200× for (a), 130× for (b).
- Stone Soup (b) vs (a): 33×. Rust (c) vs Stone Soup (b): about 2,100×.

Mean time per scan by stage, scans 10–29 (columns of `<name>_scans.csv`; `compare.py` prints this table):

| Implementation | Scoring | Assignment | Updates | Deletion | Other | Total |
|---|---|---|---|---|---|---|
| `stonesoup_all_pairs` | 18.52 s | 12 ms | 38 ms | 6.6 ms | 53 ms | 18.63 s |
| `stonesoup_kdtree` | 0.46 s | 12 ms | 44 ms | 6.9 ms | 53 ms | 0.57 s |
| `rust_all_pairs` | 4.25 ms | 3.95 ms | 0.017 ms | 0.003 ms | 0.020 ms | 8.25 ms |
| `rust_kdtree` | 0.27 ms | 4.00 ms | 0.018 ms | 0.003 ms | 0.020 ms | 4.31 ms |
| `rust_optimised` | 0.19 ms | 0.036 ms | 0.015 ms | 0.003 ms | 0.019 ms | 0.26 ms |

- Scoring = Kalman prediction, candidate search and Mahalanobis distances; other = scan time minus the stages (starting tentative tracks, bookkeeping).
- Stone Soup (b), finer timers in a separate run: Kalman prediction 0.24 s (≈ 0.14 ms per track, ~1,700 tracks), measurement prediction 0.10 s, hypotheses 0.08 s, updates 45 ms (≈ 49 µs each), assignment 11 ms (SciPy solver 6 ms).
- Stone Soup (b) predicts every track twice per scan: `DetectionKDTreeGNN2D` calls `predict(track, timestamp)` positionally, the hypothesiser by keyword, and the 128-entry prediction cache is evicted in between. A keyword call plus a larger cache (`profile_stonesoup.py --cache-fix`) gives 0.53 → 0.36 s/scan, tracks bitwise identical.
- Rust (a)/(b): the full assignment matrix dominates once candidates are filtered; (c)'s per-component assignment removes it.

## Profiling

`profile_stonesoup.py` profiles the Stone Soup tracker over scans 10–29 (run from this directory):

```
../../env/bin/python profile_stonesoup.py --experiment kdtree --mode components   # time and calls per component
../../env/bin/python profile_stonesoup.py --experiment kdtree --mode cprofile     # top functions (cProfile)
../../env/bin/python profile_stonesoup.py --experiment kdtree --mode plain --cache-fix
```

- `--mode`: `plain` (no instrumentation), `components` (exclusive timers per component) or `cprofile`. Each slows the code differently, so run them separately.
- `--cache-fix`: applies the prediction-cache fix at run time and checks the tracks against `rust_<experiment>`.
- Every mode prints the Kalman predictions actually computed per scan (3,423 stock, 1,712 with the fix, for (b)).
- cProfile of `all_pairs` defaults to scans 10–11 (about 50 s per scan profiled).
- Output also goes to `output/multi_target_tracking/profile/stonesoup_<experiment>[_cachefix]_<mode>.txt`.

## Running

```
src/run_multi_target_tracking                       # every implementation
STONESOUP=kdtree src/run_multi_target_tracking      # skip stonesoup_all_pairs (~10 min)
# another Stone Soup version: run mtt_stonesoup.py with its env (or PYTHONPATH) and a label, e.g.
PYTHONPATH=<Stone-Soup checkout> <env>/bin/python mtt_stonesoup.py --experiment kdtree --label mybranch
MTT_SEED=7 src/run_multi_target_tracking            # another scenario
```

This writes, under `output/multi_target_tracking/`:

| Path | Contents |
|---|---|
| `data/` | scenario files (see above) |
| `build/mtt_rust` | Rust binary |
| `results/<name>_scans.csv` | per scan: time, detections, confirmed and tentative tracks, time by stage |
| `results/<name>_tracks.bin` | confirmed tracks after each scan, float64 rows `[scan, track_id, mean (4), covariance (16)]` |

`compare.py` computes OSPA (c = 10, p = 1) against the truth and checks each implementation's tracks bit for bit against `stonesoup_all_pairs`.
Track ids are dropped and the rows sorted, since ids and set order differ between implementations.
