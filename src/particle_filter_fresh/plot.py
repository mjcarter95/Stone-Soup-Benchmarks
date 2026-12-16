"""Violin plots of per-run wall time for each implementation.

figures/pf_runtime_absolute[_f64].png: absolute time (log scale), between-implementation comparison.
figures/pf_runtime_spread[_f64].png:   time relative to each implementation's own median (run-to-run spread).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from common import DTYPE_NAME, FIGURES, N, REPS, RESULTS, SUFFIX, T, truth

# (file stem, x label, family)
RUNS = [
    ("numpy", "NumPy", "Python"),
    ("scipy", "SciPy", "Python"),
    ("scipy_frozen", "SciPy\nfrozen", "Python"),
    ("numba", "Numba", "Python"),
    ("numba_fastmath", "Numba\nfastmath", "Python"),
    ("stonesoup", "Stone\nSoup", "Stone Soup"),
    ("stonesoup_numpy", "Stone Soup\nNumPy", "Stone Soup"),
    ("jax_nojit", "JAX\nno jit", "JAX"),
    ("jax_jit", "JAX\njit", "JAX"),
    ("cpp_O0", "C++\n-O0", "C++"),
    ("cpp_O1", "C++\n-O1", "C++"),
    ("cpp_O2", "C++\n-O2", "C++"),
    ("cpp_O3", "C++\n-O3", "C++"),
    ("cpp_O3_native", "C++\n-O3\nnative", "C++"),
    ("cpp_O3_native_fastmath", "C++\n-O3 native\nfast-math", "C++"),
    ("rust_O0", "Rust\nopt 0", "Rust"),
    ("rust_O1", "Rust\nopt 1", "Rust"),
    ("rust_O2", "Rust\nopt 2", "Rust"),
    ("rust_O3", "Rust\nopt 3", "Rust"),
    ("rust_O3_native", "Rust\nopt 3\nnative", "Rust"),
    ("rust_O3_native_fast", "Rust\nopt 3 native\nalgebraic", "Rust"),
]
COLORS = {"Python": "#2a78d6", "Stone Soup": "#8a5cc2", "JAX": "#eb6834", "C++": "#1baf7a", "Rust": "#c2447a"}
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"

runs = [r for r in RUNS if (RESULTS / f"{r[0]}.csv").exists()]
data = [np.loadtxt(RESULTS / f"{s}.csv", delimiter=",", skiprows=1) for s, _, _ in runs]
times_ms = [d[:, 0] * 1e3 for d in data]
pos = np.arange(len(runs))


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)
    ax.set_xticks(pos, [l for _, l, _ in runs], color=INK)


def violins(ax, series):
    parts = ax.violinplot(series, positions=pos, widths=0.8, showextrema=False)
    for body, (_, _, fam) in zip(parts["bodies"], runs):
        body.set_facecolor(COLORS[fam]); body.set_edgecolor(COLORS[fam]); body.set_alpha(0.8)


SUBTITLE = (f"Bootstrap PF on CPU: 1D linear Gaussian SSM, N={N} particles, T={T} steps, "
            f"{REPS} timed runs, shared random numbers, {DTYPE_NAME}")
fams = list(dict.fromkeys(f for _, _, f in runs))
handles = [Patch(color=COLORS[f], label=f) for f in fams]


def finish(fig, ax, title, path):
    ax.set_title(title, color=INK, loc="left", fontsize=12, pad=22)
    ax.text(0, 1.02, SUBTITLE, transform=ax.transAxes, color=INK2, fontsize=9)
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / path, dpi=150, facecolor=SURFACE)


fig1, ax1 = plt.subplots(figsize=(17, 5), facecolor=SURFACE)

# Absolute, log10 scale
style(ax1)
violins(ax1, [np.log10(t) for t in times_ms])
for p, t in zip(pos, times_ms):
    med = np.median(t)
    ax1.hlines(np.log10(med), p - 0.3, p + 0.3, color=INK, lw=1.5)
    ax1.text(p, np.log10(np.percentile(t, 99)) + 0.07, f"{med:.3g} ms", ha="center", va="bottom", color=INK2, fontsize=9)
ticks = np.log10([0.5, 1, 2, 5, 10, 20, 50, 100])
ax1.set_yticks(ticks, [f"{10**k:g}" for k in ticks], color=INK)
ax1.set_ylim(np.log10(0.5), np.log10(120))
ax1.set_ylabel("Wall time per filter run (ms, log scale)", color=INK2)
ax1.legend(handles=handles, frameon=False, loc="upper right", labelcolor=INK)
finish(fig1, ax1, "Particle filter runtime (median labelled)", f"pf_runtime_absolute{SUFFIX}.png")

# Relative to own median
fig2, ax2 = plt.subplots(figsize=(17, 5), facecolor=SURFACE)
style(ax2)
rel = [100 * (t / np.median(t) - 1) for t in times_ms]
violins(ax2, rel)
ax2.axhline(0, color=INK2, lw=0.8)
lim = np.ceil(max(np.percentile(np.abs(r), 99) for r in rel) + 1)
ax2.set_ylim(-lim, lim)
ax2.set_ylabel("Deviation from own median (%)", color=INK2)
ax2.legend(handles=handles, frameon=False, loc="lower right", labelcolor=INK)
finish(fig2, ax2, "Run-to-run spread (axis clipped at the 99th percentile)", f"pf_runtime_spread{SUFFIX}.png")

kl = truth()["kalman_loglik"]
print(f"Kalman logL = {kl:.5f}")
for (s, _, _), d in zip(runs, data):
    print(f"{s:>10s}  median {np.median(d[:, 0]) * 1e3:9.3f} ms   logZ {d[-1, 1]:.5f}  (PF - Kalman = {d[-1, 1] - kl:+.4f})")
