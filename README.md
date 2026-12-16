# Stone Soup benchmarks

Wall-time comparisons of tracking algorithms written in several ways, with Stone Soup as one of them.
Each comparison has its own sources in `src/<comparison>/`, a run script `src/run_<comparison>`,
and writes everything it produces to `output/<comparison>/` (gitignored).

| Comparison | Sources | Run | What is compared |
|---|---|---|---|
| Particle filter (fresh) | [`src/particle_filter_fresh/`](src/particle_filter_fresh/README.md) | `src/run_particle_filter_fresh` | one bootstrap PF on a 1D linear Gaussian model: NumPy, SciPy, Numba, JAX, C++, Rust, Stone Soup |
| Multi-target tracking | [`src/multi_target_tracking/`](src/multi_target_tracking/README.md) | `src/run_multi_target_tracking` | GNN tracker on a ~1,000-target scenario; experiments (a) all pairs, (b) k-d tree filter (Stone Soup and Rust each), (c) optimised (Rust); all bitwise identical |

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

`src/run_particle_filter_fresh` uses `rustc` from `PATH`, otherwise `~/.cargo/bin/rustc`; set `RUSTC=...` to override.
