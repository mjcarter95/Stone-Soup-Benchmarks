# Stone Soup benchmarks

Wall-time comparisons of tracking algorithms written in several ways, with Stone Soup as one of them.
Each comparison has its own sources in `src/<comparison>/`, a run script `src/run_<comparison>`,
and writes everything it produces to `output/<comparison>/` (gitignored).

| Comparison | Sources | Run | What is compared |
|---|---|---|---|
| Kalman filter: multi-target tracking | [`src/kf_mtt/`](src/kf_mtt/README.md) | `src/run_kf_mtt` | GNN tracker on a ~1,000-target scenario; experiments (a) all pairs, (b) k-d tree filter (Stone Soup and Rust each), (c) optimised (Rust); all bitwise identical |
| Particle filter: 1D linear Gaussian | [`src/pf_1d/`](src/pf_1d/README.md) | `src/run_pf_1d` | one bootstrap PF on a 1D linear Gaussian model: NumPy, SciPy, Numba, JAX, C++, Rust, Stone Soup |
| Particle filter: bearing-range | [`src/pf_bearing_range/`](src/pf_bearing_range/README.md) | `src/run_pf_bearing_range` | bootstrap PF on a manoeuvring target with a bearing-range sensor, N = 10³–10⁵: Stone Soup vs Rust (matched to Stone Soup, and optimised) |

The comparisons throughout this repository are written with the help of Claude.

## Setup

The conda env lives in `./env` (Python 3.12):

```
conda create -p ./env python=3.12
env/bin/python -m pip install numpy scipy numba jax matplotlib
env/bin/python -m pip install "stonesoup @ git+https://github.com/dstl/Stone-Soup.git@b91d00e8518c27ee8daf6fc7607864e2b6d44e3a"
```

JAX is the CPU-only build.
Stone Soup is the development version, `main` at commit `b91d00e` (2026-12-14, `1.9.2.dev244`); the results were produced with it.
The particle filter's C++ variants also need a system `g++`.
Its Rust variants need a recent stable `rustc` with the `algebraic_*` float ops (tested with 1.100.1), installed with rustup:

```
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --no-modify-path
```

`src/run_pf_1d` uses `rustc` from `PATH`, otherwise `~/.cargo/bin/rustc`; set `RUSTC=...` to override.
