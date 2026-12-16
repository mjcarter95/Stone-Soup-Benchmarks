// GNN multi-target tracker, the same algorithm as mtt_stonesoup.py, written to reproduce
// Stone Soup main (dstl b91d00e; NumPy + OpenBLAS) bit for bit.
// Plain rustc, no crates:  rustc --edition 2021 -C opt-level=3 -C target-cpu=native mtt.rs
// Usage: mtt <data_dir> <results_dir> all_pairs|kdtree|optimised   -> results/rust_<experiment>_*
//
// Experiments (see README.md, "Experiments"):
//   all_pairs  (a) every track scored against every detection; one global assignment on Stone
//                  Soup's GNNWith2DAssignment cost matrix.
//   kdtree     (b) a k-d tree on the detections gives each track the detections within
//                  k * max(diag S) (k = gate * sqrt(2 / R)), as DetectionKDTreeGNN2D; same global
//                  assignment as (a).
//   optimised  (c) uniform grid: each track scores the detections in the bounding box of its gate
//                  ellipse (gate * sqrt(S_ii) per axis); assignment per connected component of the
//                  gated graph, nearest detection for single-track components.
// All three find every in-gate detection, so they give the same tracks.
//
// Bitwise reproduction (see README.md):
//   * Predict: with dt = 1 every product in F P F^T and F x is by 0 or 1, so each entry is one
//     correctly rounded sum; then + Q, then + 0.0 (Stone Soup adds a zero control term).
//   * S^-1 (Stone Soup: pinv) follows OpenBLAS dgesv (getf2 + getrs), equal to pinv for diagonal S: pivot if |S10| > |S00|,
//     l = S10 * (1/S00), u = S11 - l*S01, back substitution by reciprocals of the diagonal.
//   * Matrix @ matrix (dgemm, inner dimension 2): fma(a1, b1, a0*b0).
//     Matrix @ vector (dgemv): fma(a0, b0, a1*b1).
//   * Deleter trace: sequential sum of the diagonal.
//   * Mahalanobis distance with diagonal S (always the case here: x and y stay uncorrelated):
//     sqrt((dx*(1/S00))*dx + (dy*(1/S11))*dy) equals Stone Soup's pinv + einsum. A non-diagonal
//     S falls back to the LU inverse, which may differ from pinv in the last bit.
//   * Assignment: distances are exact, so the assignment problem is the same; the solver is the
//     shortest augmenting path method of SciPy's linear_sum_assignment.

use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::time::Instant;

#[derive(Clone)]
struct Params {
    r: f64,
    q: f64,
    dt: f64,
    gate: f64,
    init_vel_var: f64,
    min_points: u32,
    delete_trace: f64,
    num_scans: usize,
}

fn meta_value(meta: &str, key: &str) -> f64 {
    let pat = format!("\"{}\":", key);
    let i = meta.find(&pat).unwrap_or_else(|| panic!("{} missing from meta.json", key)) + pat.len();
    let rest = meta[i..].trim_start();
    let end = rest.find(|c: char| c == ',' || c == '\n' || c == '}').unwrap();
    rest[..end].trim().parse().unwrap()
}

fn read_f64(path: &str) -> Vec<f64> {
    let b = fs::read(path).unwrap_or_else(|e| panic!("{}: {}", path, e));
    b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()
}

/// Per-scan stage times in seconds (as common.STAGES in Python): scoring = prediction, candidate
/// search and distances; assignment; Kalman updates; deletion test.
#[derive(Default)]
struct Stages {
    scoring: f64,
    assignment: f64,
    update: f64,
    delete: f64,
}

#[derive(Clone)]
struct Track {
    id: u32,
    x: [f64; 4],
    p: [f64; 16], // row-major
    n_updates: u32,
}

/// Predicted state (Kalman predictor, CV model, dt = 1).
#[inline]
fn predict(t: &Track, qm: &[f64; 16]) -> ([f64; 4], [f64; 16]) {
    let x = &t.x;
    let xp = [(x[0] + x[1]) + 0.0, x[1] + 0.0, (x[2] + x[3]) + 0.0, x[3] + 0.0];
    let p = &t.p;
    let mut a = [0.0; 16]; // F P
    for r in [0usize, 2] {
        for j in 0..4 {
            a[r * 4 + j] = p[r * 4 + j] + p[(r + 1) * 4 + j];
            a[(r + 1) * 4 + j] = p[(r + 1) * 4 + j];
        }
    }
    let mut pp = [0.0; 16]; // (F P) F^T + Q + 0
    for i in 0..4 {
        for c in [0usize, 2] {
            pp[i * 4 + c] = (a[i * 4 + c] + a[i * 4 + c + 1] + qm[i * 4 + c]) + 0.0;
            pp[i * 4 + c + 1] = (a[i * 4 + c + 1] + qm[i * 4 + c + 1]) + 0.0;
        }
    }
    (xp, pp)
}

/// Innovation covariance S = H P H^T + R (H selects x and y).
#[inline]
fn innov_cov(pp: &[f64; 16], r: f64) -> [f64; 4] {
    [pp[0] + r, pp[2] + 0.0, pp[8] + 0.0, pp[10] + r]
}

/// 2x2 inverse exactly as OpenBLAS dgesv(S, I).
#[inline]
fn inv2(s: &[f64; 4]) -> [f64; 4] {
    let (mut a, mut b, mut c, mut d) = (s[0], s[1], s[2], s[3]);
    let swap = c.abs() > a.abs();
    if swap {
        std::mem::swap(&mut a, &mut c);
        std::mem::swap(&mut b, &mut d);
    }
    let ra = 1.0 / a;
    let l = c * ra;
    let u = d - l * b;
    let ru = 1.0 / u;
    let mut out = [0.0; 4];
    for col in 0..2 {
        let (mut e0, mut e1) = if col == 0 { (1.0, 0.0) } else { (0.0, 1.0) };
        if swap {
            std::mem::swap(&mut e0, &mut e1);
        }
        let y2 = e1 - l * e0;
        let x2 = y2 * ru;
        let x1 = (e0 - b * x2) * ra;
        out[col] = x1;
        out[2 + col] = x2;
    }
    out
}

/// Mahalanobis distance between the predicted measurement and z.
#[inline]
fn mahalanobis(zp: [f64; 2], s: &[f64; 4], z: [f64; 2]) -> f64 {
    let dx = zp[0] - z[0];
    let dy = zp[1] - z[1];
    if s[1] == 0.0 && s[2] == 0.0 {
        ((dx * (1.0 / s[0])) * dx + (dy * (1.0 / s[3])) * dy).sqrt()
    } else {
        let v = inv2(s);
        (dx * (v[0] * dx + v[1] * dy) + dy * (v[2] * dx + v[3] * dy)).sqrt()
    }
}

/// Kalman update of the prediction (xp, pp) with measurement z.
#[inline]
fn kalman_update(xp: &[f64; 4], pp: &[f64; 16], s: &[f64; 4], z: [f64; 2]) -> ([f64; 4], [f64; 16]) {
    let si = inv2(s);
    let c = |i: usize, j: usize| pp[i * 4 + 2 * j]; // P H^T
    let mut k = [[0.0; 2]; 4];
    let mut ks = [[0.0; 2]; 4];
    for i in 0..4 {
        for j in 0..2 {
            k[i][j] = c(i, 1).mul_add(si[2 + j], c(i, 0) * si[j]);
        }
        for j in 0..2 {
            ks[i][j] = k[i][1].mul_add(s[2 + j], k[i][0] * s[j]);
        }
    }
    let mut p = [0.0; 16];
    for i in 0..4 {
        for j in 0..4 {
            p[i * 4 + j] = pp[i * 4 + j] - ks[i][1].mul_add(k[j][1], ks[i][0] * k[j][0]);
        }
    }
    let innov = [z[0] - xp[0], z[1] - xp[2]];
    let mut x = [0.0; 4];
    for i in 0..4 {
        x[i] = xp[i] + k[i][0].mul_add(innov[0], k[i][1] * innov[1]);
    }
    (x, p)
}

#[inline]
fn trace(p: &[f64; 16]) -> f64 {
    ((p[0] + p[5]) + p[10]) + p[15]
}

/// Uniform grid over a subset of the detections.
struct Grid {
    x0: f64,
    y0: f64,
    inv_cell: f64,
    nx: usize,
    ny: usize,
    start: Vec<u32>, // CSR offsets, nx*ny + 1
    items: Vec<u32>, // detection indices
}

impl Grid {
    fn new(dets: &[[f64; 2]], idx: &[u32], cell: f64) -> Grid {
        let (mut x0, mut y0, mut x1, mut y1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for &i in idx {
            let d = dets[i as usize];
            x0 = x0.min(d[0]);
            y0 = y0.min(d[1]);
            x1 = x1.max(d[0]);
            y1 = y1.max(d[1]);
        }
        if idx.is_empty() {
            x0 = 0.0; y0 = 0.0; x1 = 0.0; y1 = 0.0;
        }
        let inv_cell = 1.0 / cell;
        let nx = ((x1 - x0) * inv_cell) as usize + 1;
        let ny = ((y1 - y0) * inv_cell) as usize + 1;
        let cell_of = |d: [f64; 2]| {
            let cx = (((d[0] - x0) * inv_cell) as usize).min(nx - 1);
            let cy = (((d[1] - y0) * inv_cell) as usize).min(ny - 1);
            cy * nx + cx
        };
        let mut start = vec![0u32; nx * ny + 1];
        for &i in idx {
            start[cell_of(dets[i as usize]) + 1] += 1;
        }
        for c in 0..nx * ny {
            start[c + 1] += start[c];
        }
        let mut fill = start.clone();
        let mut items = vec![0u32; idx.len()];
        for &i in idx {
            let c = cell_of(dets[i as usize]);
            items[fill[c] as usize] = i;
            fill[c] += 1;
        }
        Grid { x0, y0, inv_cell, nx, ny, start, items }
    }

    /// Calls f(det) for every detection in cells overlapping [lo, hi].
    #[inline]
    fn query<F: FnMut(u32)>(&self, lo: [f64; 2], hi: [f64; 2], mut f: F) {
        let cl = |v: f64, n: usize| -> usize {
            if v <= 0.0 { 0 } else { (v as usize).min(n - 1) }
        };
        if hi[0] < self.x0 || hi[1] < self.y0 {
            return;
        }
        let cx0 = cl((lo[0] - self.x0) * self.inv_cell, self.nx);
        let cx1 = cl((hi[0] - self.x0) * self.inv_cell, self.nx);
        let cy0 = cl((lo[1] - self.y0) * self.inv_cell, self.ny);
        let cy1 = cl((hi[1] - self.y0) * self.inv_cell, self.ny);
        for cy in cy0..=cy1 {
            let row = cy * self.nx;
            let (a, b) = (self.start[row + cx0] as usize, self.start[row + cx1 + 1] as usize);
            for &d in &self.items[a..b] {
                f(d);
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    AllPairs,
    KdTree,
    Optimised,
}

/// Static 2-D k-d tree over a subset of the detections (median splits, implicit layout).
struct KdTree<'a> {
    pts: &'a [[f64; 2]],
    idx: Vec<u32>,
}

impl<'a> KdTree<'a> {
    const LEAF: usize = 8;

    fn new(pts: &'a [[f64; 2]], subset: &[u32]) -> KdTree<'a> {
        let mut t = KdTree { pts, idx: subset.to_vec() };
        let n = t.idx.len();
        t.build(0, n, 0);
        t
    }

    fn build(&mut self, lo: usize, hi: usize, axis: usize) {
        if hi - lo <= Self::LEAF {
            return;
        }
        let mid = (lo + hi) / 2;
        let pts = self.pts;
        self.idx[lo..hi].select_nth_unstable_by(mid - lo, |&a, &b| {
            pts[a as usize][axis].total_cmp(&pts[b as usize][axis])
        });
        self.build(lo, mid, 1 - axis);
        self.build(mid + 1, hi, 1 - axis);
    }

    /// Calls f(det) for every detection within Euclidean distance r of q.
    fn query_ball<F: FnMut(u32)>(&self, q: [f64; 2], r: f64, f: &mut F) {
        self.query_node(0, self.idx.len(), 0, q, r, r * r, f);
    }

    fn query_node<F: FnMut(u32)>(&self, lo: usize, hi: usize, axis: usize, q: [f64; 2], r: f64, r2: f64, f: &mut F) {
        let within = |d: u32| {
            let p = self.pts[d as usize];
            let (dx, dy) = (p[0] - q[0], p[1] - q[1]);
            dx * dx + dy * dy <= r2
        };
        if hi - lo <= Self::LEAF {
            for &d in &self.idx[lo..hi] {
                if within(d) {
                    f(d);
                }
            }
            return;
        }
        let mid = (lo + hi) / 2;
        let d = self.idx[mid];
        let split = self.pts[d as usize][axis];
        if q[axis] - r <= split {
            self.query_node(lo, mid, 1 - axis, q, r, r2, f);
        }
        if within(d) {
            f(d);
        }
        if q[axis] + r >= split {
            self.query_node(mid + 1, hi, 1 - axis, q, r, r2, f);
        }
    }
}

/// Rectangular linear sum assignment (minimise), nr <= nc, cost row-major with +inf = forbidden.
/// Shortest augmenting path (Crouse 2016), as in SciPy's linear_sum_assignment.
/// Returns the column of each row.
fn lsap(nr: usize, nc: usize, cost: &[f64]) -> Vec<usize> {
    const NONE: usize = usize::MAX;
    let mut u = vec![0.0; nr];
    let mut v = vec![0.0; nc];
    let mut shortest = vec![0.0; nc];
    let mut path = vec![NONE; nc];
    let mut col4row = vec![NONE; nr];
    let mut row4col = vec![NONE; nc];
    let mut sr = vec![false; nr];
    let mut sc = vec![false; nc];
    let mut remaining = vec![0usize; nc];
    for cur_row in 0..nr {
        // augmenting path
        let mut min_val = 0.0;
        let mut num_remaining = nc;
        for (it, r) in remaining.iter_mut().enumerate() {
            *r = nc - it - 1;
        }
        sr.iter_mut().for_each(|x| *x = false);
        sc.iter_mut().for_each(|x| *x = false);
        shortest.iter_mut().for_each(|x| *x = f64::INFINITY);
        let mut sink = NONE;
        let mut i = cur_row;
        while sink == NONE {
            let mut index = NONE;
            let mut lowest = f64::INFINITY;
            sr[i] = true;
            for it in 0..num_remaining {
                let j = remaining[it];
                let r = min_val + cost[i * nc + j] - u[i] - v[j];
                if r < shortest[j] {
                    path[j] = i;
                    shortest[j] = r;
                }
                if shortest[j] < lowest || (shortest[j] == lowest && row4col[j] == NONE) {
                    lowest = shortest[j];
                    index = it;
                }
            }
            min_val = lowest;
            assert!(min_val.is_finite(), "assignment infeasible");
            let j = remaining[index];
            if row4col[j] == NONE {
                sink = j;
            } else {
                i = row4col[j];
            }
            sc[j] = true;
            num_remaining -= 1;
            remaining[index] = remaining[num_remaining];
        }
        // dual update
        u[cur_row] += min_val;
        for i in 0..nr {
            if sr[i] && i != cur_row {
                u[i] += min_val - shortest[col4row[i]];
            }
        }
        for j in 0..nc {
            if sc[j] {
                v[j] -= min_val - shortest[j];
            }
        }
        // augment
        let mut j = sink;
        loop {
            let i = path[j];
            row4col[j] = i;
            std::mem::swap(&mut col4row[i], &mut j);
            if i == cur_row {
                break;
            }
        }
    }
    col4row
}

fn find(parent: &mut [u32], mut a: u32) -> u32 {
    while parent[a as usize] != a {
        parent[a as usize] = parent[parent[a as usize] as usize];
        a = parent[a as usize];
    }
    a
}

/// Experiment (c): GNN assignment solved per connected component of the gated graph; a
/// single-track component takes its nearest detection. Same optimum as one global solve.
fn assign_components(nt: usize, nd: usize, pair_start: &[usize], pair_det: &[u32], pair_dist: &[f64],
                     gate: f64) -> Vec<u32> {
    const MISSED: u32 = u32::MAX;
    // Connected components of the gated graph: nodes 0..nt tracks, nt + d detections.
    let mut assoc = vec![MISSED; nt];
    let mut parent: Vec<u32> = (0..(nt + nd) as u32).collect();
    for t in 0..nt {
        for p in pair_start[t]..pair_start[t + 1] {
            let (a, b) = (find(&mut parent, t as u32), find(&mut parent, (nt + pair_det[p] as usize) as u32));
            if a != b {
                parent[a.max(b) as usize] = a.min(b);
            }
        }
    }
    let mut comp: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut track_count_of_det = vec![0u8; nd];
    for t in 0..nt {
        for p in pair_start[t]..pair_start[t + 1] {
            let d = pair_det[p] as usize;
            track_count_of_det[d] = track_count_of_det[d].saturating_add(1);
        }
    }
    for t in 0..nt {
        let (a, b) = (pair_start[t], pair_start[t + 1]);
        if a == b {
            continue;
        }
        // Fast path: every gated detection of this track is gated to it alone -> a component
        // with one track: take the nearest detection (all gated distances are < gate = missed).
        if (a..b).all(|p| track_count_of_det[pair_det[p] as usize] == 1) {
            let mut best = a;
            for p in a + 1..b {
                if pair_dist[p] < pair_dist[best] {
                    best = p;
                }
            }
            assoc[t] = pair_det[best];
        } else {
            let root = find(&mut parent, t as u32);
            comp.entry(root).or_default().push(t as u32);
        }
    }
    let mut col_of_det = vec![u32::MAX; nd];
    let mut comps: Vec<Vec<u32>> = comp.into_values().collect();
    comps.sort_unstable_by_key(|c| c[0]);
    for rows in comps {
        let mut cols: Vec<u32> = Vec::new();
        for &t in &rows {
            for p in pair_start[t as usize]..pair_start[t as usize + 1] {
                let d = pair_det[p] as usize;
                if col_of_det[d] == u32::MAX {
                    col_of_det[d] = cols.len() as u32;
                    cols.push(d as u32);
                }
            }
        }
        let (nr, ndc) = (rows.len(), cols.len());
        let nc = ndc + nr;
        let mut cost = vec![f64::INFINITY; nr * nc];
        for (i, &t) in rows.iter().enumerate() {
            for p in pair_start[t as usize]..pair_start[t as usize + 1] {
                cost[i * nc + col_of_det[pair_det[p] as usize] as usize] = pair_dist[p];
            }
            cost[i * nc + ndc + i] = gate; // missed detection
        }
        let c4r = lsap(nr, nc, &cost);
        for (i, &t) in rows.iter().enumerate() {
            if c4r[i] < ndc {
                assoc[t as usize] = cols[c4r[i]];
            }
        }
        for &d in &cols {
            col_of_det[d as usize] = u32::MAX;
        }
    }

    assoc
}

/// Experiments (a), (b): one global assignment on Stone Soup's GNNWith2DAssignment matrix:
/// rows = tracks with at least one gated detection, columns = every available detection, then
/// one missed-detection column per row (cost = gate on its own row, +inf elsewhere).
fn assign_global(nt: usize, nd: usize, avail: &[u32], pair_start: &[usize], pair_det: &[u32],
                 pair_dist: &[f64], gate: f64) -> Vec<u32> {
    const MISSED: u32 = u32::MAX;
    let mut assoc = vec![MISSED; nt];
    let rows: Vec<usize> = (0..nt).filter(|&t| pair_start[t + 1] > pair_start[t]).collect();
    if rows.is_empty() {
        return assoc;
    }
    let mut col_of_det = vec![u32::MAX; nd];
    for (c, &d) in avail.iter().enumerate() {
        col_of_det[d as usize] = c as u32;
    }
    let (nr, nda) = (rows.len(), avail.len());
    let nc = nda + nr;
    let mut cost = vec![f64::INFINITY; nr * nc];
    for (i, &t) in rows.iter().enumerate() {
        for p in pair_start[t]..pair_start[t + 1] {
            cost[i * nc + col_of_det[pair_det[p] as usize] as usize] = pair_dist[p];
        }
        cost[i * nc + nda + i] = gate;
    }
    let c4r = lsap(nr, nc, &cost);
    for (i, &t) in rows.iter().enumerate() {
        if c4r[i] < nda {
            assoc[t] = avail[c4r[i]];
        }
    }
    assoc
}

/// Predict every track, gate, assign by GNN and update. Detections usable: `avail` (indices).
/// Returns, per track, the detection it was updated with (u32::MAX = missed).
fn associate_update(tracks: &mut [Track], dets: &[[f64; 2]], avail: &[u32], prm: &Params, qm: &[f64; 16],
                    mode: Mode, st: &mut Stages) -> Vec<u32> {
    let t_scoring = Instant::now();
    const MISSED: u32 = u32::MAX;
    let nt = tracks.len();
    let grid = if mode == Mode::Optimised { Some(Grid::new(dets, avail, 4.0)) } else { None };
    let tree = if mode == Mode::KdTree { Some(KdTree::new(dets, avail)) } else { None };
    let kd_mult = prm.gate * (2.0 / prm.r).sqrt();
    let mut preds = Vec::with_capacity(nt);
    // gated pairs, grouped by track: pair_start[t]..pair_start[t+1]
    let mut pair_det: Vec<u32> = Vec::new();
    let mut pair_dist: Vec<f64> = Vec::new();
    let mut pair_start = Vec::with_capacity(nt + 1);
    pair_start.push(0usize);
    for t in tracks.iter() {
        let (xp, pp) = predict(t, qm);
        let s = innov_cov(&pp, prm.r);
        let zp = [xp[0], xp[2]];
        let mut score = |d: u32| {
            let dist = mahalanobis(zp, &s, dets[d as usize]);
            if dist < prm.gate {
                pair_det.push(d);
                pair_dist.push(dist);
            }
        };
        match mode {
            // (a) every available detection
            Mode::AllPairs => avail.iter().for_each(|&d| score(d)),
            // (b) Euclidean ball of radius k * max(diag S), as DetectionKDTreeGNN2D
            Mode::KdTree => tree.as_ref().unwrap().query_ball(zp, s[0].max(s[3]) * kd_mult, &mut score),
            // (c) grid cells overlapping the gate ellipse's bounding box, gate * sqrt(S_ii) per axis
            Mode::Optimised => {
                let hx = prm.gate * s[0].sqrt() * (1.0 + 1e-9);
                let hy = prm.gate * s[3].sqrt() * (1.0 + 1e-9);
                grid.as_ref().unwrap().query([zp[0] - hx, zp[1] - hy], [zp[0] + hx, zp[1] + hy], |d| {
                    let z = dets[d as usize];
                    if (z[0] - zp[0]).abs() <= hx && (z[1] - zp[1]).abs() <= hy {
                        score(d);
                    }
                });
            }
        }
        pair_start.push(pair_det.len());
        preds.push((xp, pp, s));
    }

    st.scoring += t_scoring.elapsed().as_secs_f64();
    let t_assign = Instant::now();
    let assoc = match mode {
        Mode::Optimised => assign_components(nt, dets.len(), &pair_start, &pair_det, &pair_dist, prm.gate),
        _ => assign_global(nt, dets.len(), avail, &pair_start, &pair_det, &pair_dist, prm.gate),
    };
    st.assignment += t_assign.elapsed().as_secs_f64();
    let t_update = Instant::now();
    for (t, tr) in tracks.iter_mut().enumerate() {
        let (xp, pp, s) = &preds[t];
        if assoc[t] == MISSED {
            tr.x = *xp;
            tr.p = *pp;
        } else {
            let (x, p) = kalman_update(xp, pp, s, dets[assoc[t] as usize]);
            tr.x = x;
            tr.p = p;
            tr.n_updates += 1;
        }
    }
    st.update += t_update.elapsed().as_secs_f64();
    assoc
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let usage = || -> ! {
        eprintln!("usage: {} data_dir results_dir all_pairs|kdtree|optimised", args[0]);
        std::process::exit(1)
    };
    if args.len() < 4 {
        usage();
    }
    let (data, out) = (&args[1], &args[2]);
    let mode = match args[3].as_str() {
        "all_pairs" => Mode::AllPairs,
        "kdtree" => Mode::KdTree,
        "optimised" => Mode::Optimised,
        _ => usage(),
    };
    let name = format!("rust_{}", args[3]);
    let meta = fs::read_to_string(format!("{}/meta.json", data)).unwrap();
    let prm = Params {
        r: meta_value(&meta, "R"),
        q: meta_value(&meta, "Q_CV"),
        dt: meta_value(&meta, "DT"),
        gate: meta_value(&meta, "GATE"),
        init_vel_var: meta_value(&meta, "INIT_VEL_VAR"),
        min_points: meta_value(&meta, "MIN_POINTS") as u32,
        delete_trace: meta_value(&meta, "DELETE_COVAR_TRACE"),
        num_scans: meta_value(&meta, "NUM_SCANS") as usize,
    };
    assert!(prm.dt == 1.0, "bitwise predict assumes dt = 1");
    // Q: ConstantVelocity covar [[dt^3/3, dt^2/2], [dt^2/2, dt]] * q, block diagonal.
    let (q00, q01, q11) = ((prm.dt.powi(3) / 3.0) * prm.q, (prm.dt.powi(2) / 2.0) * prm.q, prm.dt * prm.q);
    let mut qm = [0.0; 16];
    for b in [0usize, 2] {
        qm[b * 4 + b] = q00;
        qm[b * 4 + b + 1] = q01;
        qm[(b + 1) * 4 + b] = q01;
        qm[(b + 1) * 4 + b + 1] = q11;
    }

    // Detections per scan.
    let raw = read_f64(&format!("{}/detections.bin", data));
    let mut scans: Vec<Vec<[f64; 2]>> = vec![Vec::new(); prm.num_scans];
    for row in raw.chunks_exact(4) {
        scans[row[0] as usize].push([row[2], row[3]]);
    }

    let mut confirmed: Vec<Track> = Vec::new();
    let mut holding: Vec<Track> = Vec::new();
    let mut next_id = 0u32;
    let mut scan_rows = Vec::new();
    let mut track_rows: Vec<f64> = Vec::new();
    for (k, dets) in scans.iter().enumerate() {
        let mut st = Stages::default();
        let t0 = Instant::now();
        let all: Vec<u32> = (0..dets.len() as u32).collect();
        // Main tracker
        let mut used = vec![false; dets.len()];
        if !confirmed.is_empty() {
            for d in associate_update(&mut confirmed, dets, &all, &prm, &qm, mode, &mut st) {
                if d != u32::MAX {
                    used[d as usize] = true;
                }
            }
        }
        let t_delete = Instant::now();
        confirmed.retain(|t| !(trace(&t.p) > prm.delete_trace));
        st.delete += t_delete.elapsed().as_secs_f64();
        // Initiator
        let rest: Vec<u32> = all.iter().copied().filter(|&d| !used[d as usize]).collect();
        let mut used2 = vec![false; dets.len()];
        if !holding.is_empty() {
            for d in associate_update(&mut holding, dets, &rest, &prm, &qm, mode, &mut st) {
                if d != u32::MAX {
                    used2[d as usize] = true;
                }
            }
            let mut keep = Vec::with_capacity(holding.len());
            for t in holding.drain(..) {
                if t.n_updates >= prm.min_points {
                    confirmed.push(t);
                } else {
                    keep.push(t);
                }
            }
            holding = keep;
            let t_delete = Instant::now();
            holding.retain(|t| !(trace(&t.p) > prm.delete_trace));
            st.delete += t_delete.elapsed().as_secs_f64();
        }
        for &d in &rest {
            if !used2[d as usize] {
                let z = dets[d as usize];
                let mut p = [0.0; 16];
                p[0] = prm.r;
                p[5] = prm.init_vel_var;
                p[10] = prm.r;
                p[15] = prm.init_vel_var;
                holding.push(Track { id: next_id, x: [z[0], 0.0, z[1], 0.0], p, n_updates: 1 });
                next_id += 1;
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        scan_rows.push(format!("{},{:.9e},{},{},{},{:.9e},{:.9e},{:.9e},{:.9e}", k, dt, dets.len(), confirmed.len(),
                               holding.len(), st.scoring, st.assignment, st.update, st.delete));
        for t in &confirmed {
            track_rows.push(k as f64);
            track_rows.push(t.id as f64);
            track_rows.extend_from_slice(&t.x);
            track_rows.extend_from_slice(&t.p);
        }
        eprintln!("  {} scan {:3}: {:9.3} ms  dets {:5}  confirmed {:5}  tentative {:5}",
                  name, k, dt * 1e3, dets.len(), confirmed.len(), holding.len());
    }
    fs::create_dir_all(out).unwrap();
    let mut f = fs::File::create(format!("{}/{}_scans.csv", out, name)).unwrap();
    writeln!(f, "scan,time_s,n_detections,n_confirmed,n_tentative,scoring_s,assignment_s,update_s,delete_s").unwrap();
    for r in &scan_rows {
        writeln!(f, "{}", r).unwrap();
    }
    let bytes: Vec<u8> = track_rows.iter().flat_map(|v| v.to_le_bytes()).collect();
    fs::write(format!("{}/{}_tracks.bin", out, name), bytes).unwrap();
}
