"""Summarise the bearing-range comparison: run times, the shared-noise check and the statistical
check (log Z over runs with independent random numbers)."""
import numpy as np

from common import NS, RESULTS

IMPLS = ("stonesoup", "rust_matched", "rust_optimised")


def load(name, n):
    f = RESULTS / f"{name}_N{n}.csv"
    return np.loadtxt(f, delimiter=",", skiprows=1, ndmin=2) if f.exists() else None


def main():
    print("Median wall time per filter run (IQR)")
    print(f"{'N':>8s} " + " ".join(f"{i:>28s}" for i in IMPLS) + f" {'SS/matched':>11s} {'SS/optimised':>13s}")
    for n in NS:
        med = {}
        cells = []
        for impl in IMPLS:
            d = load(impl, n)
            if d is None:
                cells.append(f"{'-':>28s}")
                continue
            t = d[:, 0] * 1e3
            med[impl] = np.median(t)
            cells.append(f"{np.median(t):10.3f} ({np.percentile(t, 25):.3f}-{np.percentile(t, 75):.3f}) ms")
        r = [med["stonesoup"] / med[i] if {"stonesoup", i} <= med.keys() else np.nan
             for i in ("rust_matched", "rust_optimised")]
        print(f"{n:8d} " + " ".join(cells) + f" {r[0]:11.0f} {r[1]:13.0f}")

    print("\nShared-noise check: log Z of Stone Soup given the shared random numbers vs rust_matched")
    for n in NS:
        s, r = load("stonesoup_shared", n), load("rust_matched", n)
        if s is not None and r is not None:
            print(f"{n:8d}  stonesoup {s[-1, 1]:.12f}  rust_matched {r[-1, 1]:.12f}  "
                  f"difference {s[-1, 1] - r[-1, 1]:.1e}")

    print("\nStatistical check: log Z over runs with independent random numbers, mean (s.d., runs)")
    for n in NS:
        cells = []
        for name in ("stonesoup", "rust_matched_fresh", "rust_optimised_fresh"):
            d = load(name, n)
            cells.append(f"{name} {d[:, 1].mean():9.3f} ({d[:, 1].std(ddof=1):.3f}, {len(d)})"
                         if d is not None else f"{name} -")
        print(f"{n:8d}  " + "   ".join(cells))


if __name__ == "__main__":
    main()
