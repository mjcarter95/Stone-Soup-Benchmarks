"""Summarise every implementation's results and check its tracks against a reference.

For each results/<name>_scans.csv + <name>_tracks.bin:
  * steady-state time per scan (scans WARMUP_SCANS onwards);
  * OSPA (c = OSPA_C, p = OSPA_P) of confirmed-track positions against the truth, mean over
    the steady-state scans, and the mean number of confirmed tracks;
  * mean time per scan by stage (common.STAGES, plus "other" = the rest);
  * the tracks against --reference: per scan, the confirmed-track rows (mean and covariance,
    track id dropped since ids differ between implementations) are sorted and compared bit for
    bit. If they are not identical, the largest absolute difference is shown instead.
Usage: python compare.py [--reference stonesoup_all_pairs]
"""
import argparse

import numpy as np

from common import RESULTS, SCAN_COLS, STAGES, TRACK_COLS, WARMUP_SCANS, load_scenario, ospa


def load(name):
    s = np.loadtxt(RESULTS / f"{name}_scans.csv", delimiter=",", skiprows=1, ndmin=2)
    t = np.fromfile(RESULTS / f"{name}_tracks.bin", dtype="<f8").reshape(-1, TRACK_COLS)
    return s, t


def canonical(tracks, k):
    """Scan k's track rows without the id column, in a fixed (lexicographic) order."""
    x = tracks[tracks[:, 0] == k][:, 2:]
    return x[np.lexsort(x.T[::-1])]


def check(ref, other, num_scans):
    """'bitwise identical', or a description of the first difference."""
    worst = 0.0
    for k in range(num_scans):
        a, b = canonical(ref, k), canonical(other, k)
        if a.shape != b.shape:
            return f"scan {k}: {len(a)} vs {len(b)} tracks"
        if not np.array_equal(a.view(np.int64), b.view(np.int64)):
            worst = max(worst, float(np.abs(a - b).max(initial=0.0)))
    return "bitwise identical" if worst == 0.0 else f"max |diff| {worst:.2e}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default="stonesoup_all_pairs")
    args = ap.parse_args(argv)
    truth, _, meta = load_scenario()
    num_scans = meta["NUM_SCANS"]
    names = sorted(p.name.removesuffix("_scans.csv") for p in RESULTS.glob("*_scans.csv"))
    data = {n: load(n) for n in names}
    ref = data.get(args.reference)
    print(f"{'implementation':>20s} {'median s/scan':>14s} {'IQR':>19s} {'OSPA':>6s} {'confirmed':>9s}"
          f"   tracks vs {args.reference}")
    for n, (s, t) in data.items():
        st = s[WARMUP_SCANS:]
        q1, med, q3 = np.percentile(st[:, 1], [25, 50, 75])
        o = [ospa(truth[truth[:, 0] == k][:, [2, 4]], t[t[:, 0] == k][:, [2, 4]])
             for k in range(WARMUP_SCANS, num_scans)]
        c = "-" if ref is None or n == args.reference else check(ref[1], t, num_scans)
        print(f"{n:>20s} {med:14.4g} {q1:9.4g}-{q3:<9.4g} {np.mean(o):6.3f} {st[:, 3].mean():9.0f}   {c}")

    # Stage split: mean seconds per scan over the steady-state scans; other = total - stages.
    cols = [SCAN_COLS.index(f"{st}_s") for st in STAGES]
    print(f"\nmean time per scan by stage (scans {WARMUP_SCANS}-{num_scans - 1}), seconds")
    print(f"{'implementation':>20s}" + "".join(f"{h:>12s}" for h in (*STAGES, "other", "total")))
    for n, (s, _) in data.items():
        st = s[WARMUP_SCANS:]
        parts = st[:, cols].mean(axis=0)
        total = st[:, 1].mean()
        print(f"{n:>20s}" + "".join(f"{v:12.4g}" for v in (*parts, total - parts.sum(), total)))


if __name__ == "__main__":
    main()
